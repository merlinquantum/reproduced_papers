"""Datasets of the benchmark (paper Sec. 3.2 and Appendix D).

Five families, each indexed by one ``variable`` that controls its complexity:

=====================  ==============  =========================  ===========
family                 task            variable                   features d
=====================  ==============  =========================  ===========
``two_curves_diff``    classification  Fourier degree D (2..20)   4
``hidden_manifold_diff``  classification  manifold dimension m (2..20)  4
``friedman``           regression      number of features (5..15)  variable
``qfmnist``            regression      PCA components (2..15)     variable
``nh3_pes``            regression      none (pass 6)              6
=====================  ==============  =========================  ===========

Files are read from ``<data_root>/quantum_kernel_benchmark/`` where
``<data_root>`` is ``cfg["data_root"]`` (set by the shared runtime from
``--data-root``, the ``DATA_DIR`` environment variable or ``<repo>/data``).
Only ``qfmnist`` and ``nh3_pes`` need files; the other families are generated.

The paper does not state the generation seeds, the QFMNIST preprocessing
details or the NH3 internal coordinates; the choices made here are listed as
assumptions in ``README.md`` (Data and Limitations).
"""

from __future__ import annotations

import gzip
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from sklearn.datasets import make_friedman1
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from runtime_lib.data_paths import resolve_data_root

from .statevector import compile_circuit, pauli_expectations, simulate

logger = logging.getLogger(__name__)

PAPER_DATA_DIRNAME = "quantum_kernel_benchmark"
FAMILY_TASKS = {
    "two_curves_diff": "classification",
    "hidden_manifold_diff": "classification",
    "friedman": "regression",
    "qfmnist": "regression",
    "nh3_pes": "regression",
}
# Paper Sec. 3.2: M = 240 training and M' = 60 test points, i.e. 300 samples
# with the authors' ``train_test_split(test_size=0.2)``.
NUM_SAMPLES = 300
TEST_FRACTION = 0.2
# Paper Sec. 3.2: both classification families keep d = 4 features.
CLASSIFICATION_NUM_FEATURES = 4
# Paper Sec. 3.2: Gaussian noise of the two-curves embedding.
TWO_CURVES_NOISE = 0.01
# Paper Appendix D: Friedman #1 label noise.
FRIEDMAN_NOISE = 0.01
# Paper Sec. 3.2: NH3 uses 155 training and 38 test samples (193 in total).
NH3_NUM_TEST = 38
NH3_FILES = {
    "g32n-1M": "ammonia-DZ-F12-STATIC-g32n-1M_PES-DZERO.xyz",
    "g32n2-1M": "ammonia-DZ-F12-STATIC-g32n2-1M_PES-DZERO.xyz",
}
FASHION_MNIST_TRAIN_IMAGES = Path(
    "fashion_mnist/FashionMNIST/raw/train-images-idx3-ubyte.gz"
)
# Number of repetitions of the Havlicek et al. (2019) encoding used to label
# QFMNIST; their circuit is U_Phi(x) H U_Phi(x) H, i.e. two repetitions.
QFMNIST_ENCODING_REPETITIONS = 2


@dataclass(frozen=True)
class Dataset:
    """One dataset split into training and test parts.

    Attributes
    ----------
    name : str
        Identifier such as ``friedman_d5``.
    family : str
        Key of ``FAMILY_TASKS``.
    variable : int
        Complexity variable of the family (see the module docstring).
    task : str
        "classification" (labels in {-1, +1}) or "regression".
    x_train, x_test : numpy.ndarray
        Unscaled features, shape ``(n, num_features)``.
    y_train, y_test : numpy.ndarray
        Targets, shape ``(n,)``.
    metadata : dict
        Provenance: generator, seeds, source file, assumptions.
    """

    name: str
    family: str
    variable: int
    task: str
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_features(self) -> int:
        """Number of features of the dataset."""
        return self.x_train.shape[1]


def paper_data_dir(data_root: str | Path | None) -> Path:
    """Return ``<data_root>/quantum_kernel_benchmark``.

    Parameters
    ----------
    data_root : str, pathlib.Path or None
        Shared data root. If None, the shared-runtime resolution applies
        (``DATA_DIR`` environment variable, then ``<repo>/data``).

    Returns
    -------
    pathlib.Path
        Directory holding this paper's data files.
    """
    return resolve_data_root(data_root) / PAPER_DATA_DIRNAME


def _fourier_series(t, coefficients, degree, noise, rng):
    """Evaluate one noisy Fourier series (Bowles et al. 2024, two curves)."""
    scaling = 0.5 * 2 * np.pi
    result = coefficients[0, 0] + coefficients[0, 1]
    for frequency in range(1, degree + 1):
        result += coefficients[frequency, 0] * np.cos(
            frequency * scaling * t
        ) + coefficients[frequency, 1] * np.sin(frequency * scaling * t)
    return result + rng.normal(loc=0, scale=noise)


def generate_two_curves_diff(
    degree: int, num_samples: int, num_features: int, noise: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the "two curves diff" dataset.

    Port of ``generate_two_curves`` from XanaduAI/qml-benchmarks (Apache-2.0,
    commit 95e5a07), the procedure the paper cites. Two 1-d curves are embedded
    in ``num_features`` dimensions through the same random Fourier series of
    the given degree; the second curve is shifted by ``offset = 1 / (2 D)``
    (paper Sec. 3.2). The legacy ``RandomState`` draws happen in the same order
    as the reference code's global ``np.random`` calls.

    Parameters
    ----------
    degree : int
        Fourier degree D, the complexity variable.
    num_samples : int
        Total number of samples (half per curve).
    num_features : int
        Embedding dimension.
    noise : float
        Standard deviation of the Gaussian noise added to each coordinate.
    seed : int
        Seed of the generator.

    Returns
    -------
    tuple of numpy.ndarray
        Standardized features ``(num_samples, num_features)`` and labels in
        {-1, +1}.
    """
    rng = np.random.RandomState(seed)
    offset = 1.0 / (2 * degree)
    coefficients = rng.uniform(size=(num_features, degree + 1, 2))
    coefficients = coefficients / np.linalg.norm(coefficients)
    half = num_samples // 2
    curves = []
    for _ in range(2):
        points = np.zeros((half, num_features))
        for sample in range(half):
            t = rng.rand()
            for feature in range(num_features):
                points[sample, feature] = _fourier_series(
                    t, coefficients[feature], degree, noise, rng
                )
        curves.append(points)
    features = np.r_[curves[0], curves[1] + offset]
    labels = np.array([-1] * half + [1] * half)
    return StandardScaler().fit_transform(features), labels


def generate_hidden_manifold_diff(
    manifold_dimension: int, num_samples: int, num_features: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the "hidden manifold diff" dataset.

    Port of ``generate_hidden_manifold_model`` from XanaduAI/qml-benchmarks
    (Apache-2.0, commit 95e5a07), the procedure the paper cites: Gaussian
    inputs on an m-dimensional manifold are embedded non-linearly in
    ``num_features`` dimensions and labeled by a random one-layer network.

    Parameters
    ----------
    manifold_dimension : int
        Manifold dimension m, the complexity variable.
    num_samples : int
        Number of samples.
    num_features : int
        Embedding dimension.
    seed : int
        Seed of the generator.

    Returns
    -------
    tuple of numpy.ndarray
        Features ``(num_samples, num_features)`` and balanced labels in
        {-1, +1}.

    Raises
    ------
    ValueError
        If the median split does not give balanced classes.
    """
    rng = np.random.RandomState(seed)
    embedding = rng.normal(size=(manifold_dimension, num_features))
    latent = rng.normal(size=(num_samples, manifold_dimension), loc=0, scale=1)
    biases = 2 * rng.uniform(size=(num_features,)) - 1
    features = np.tanh(latent @ embedding / np.sqrt(manifold_dimension) - biases)
    hidden_weights = rng.normal(size=(manifold_dimension, manifold_dimension))
    output_weights = rng.normal(size=(manifold_dimension,))
    scores = np.array(
        [
            np.dot(
                output_weights,
                np.tanh(hidden_weights @ point) / np.sqrt(manifold_dimension),
            )
            for point in latent
        ]
    )
    scores = scores - np.median(scores)
    labels = np.where(scores < 0, -1, 1)
    if np.sum(labels == 1) != num_samples // 2:
        raise ValueError("Hidden manifold labels are not balanced.")
    return features, labels


def _read_idx_images(path: Path) -> np.ndarray:
    """Read an IDX3 image file (gzip) into an array ``(n, rows * cols)``."""
    with gzip.open(path, "rb") as handle:
        raw = handle.read()
    magic, count, rows, cols = np.frombuffer(raw[:16], dtype=">i4")
    if magic != 2051:
        raise ValueError(f"{path} is not an IDX3 image file (magic {magic}).")
    pixels = np.frombuffer(raw, dtype=np.uint8, offset=16)
    return pixels.reshape(count, rows * cols)


def havlicek_encoding_circuit(num_qubits: int) -> QuantumCircuit:
    """Build the IQP-type encoding of Havlicek et al. used to label QFMNIST.

    Follows ``generate_encoding`` of the code of Jerbi et al. 2023
    (sjerbi/QML-beyond-kernel, GPL-3.0; re-implemented, not copied): two
    repetitions of a Hadamard layer, ``Z**x_i`` on every qubit and
    ``ZZ**(x_i x_j)`` on every pair ``i < j``. Up to global phases these are
    ``RZ(pi x_i)`` and ``RZZ(pi x_i x_j)``.

    Parameters
    ----------
    num_qubits : int
        Number of qubits, equal to the number of features.

    Returns
    -------
    qiskit.QuantumCircuit
        Circuit with feature symbols ``x[i]``.
    """
    features = ParameterVector("x", num_qubits)
    circuit = QuantumCircuit(num_qubits)
    for _ in range(QFMNIST_ENCODING_REPETITIONS):
        for qubit in range(num_qubits):
            circuit.h(qubit)
        for qubit in range(num_qubits):
            circuit.rz(math.pi * features[qubit], qubit)
        for first in range(num_qubits):
            for second in range(first + 1, num_qubits):
                circuit.rzz(math.pi * features[first] * features[second], first, second)
    return circuit


def generate_qfmnist(
    num_components: int, num_samples: int, data_dir: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the QFMNIST regression dataset.

    Paper Sec. 3.2: Fashion-MNIST is reduced by PCA to ``d`` components, the
    ``d`` features are encoded with the ``d``-qubit circuit of Havlicek et al.
    following Jerbi et al. 2023, without the subsequent variational rotations,
    and the label is the expectation value of Pauli-Z on the first qubit.

    Taken from the code of Jerbi et al. (``generate_fMNIST``): pixels scaled
    to [0, 1], PCA fitted on the 60,000 training images, every component
    standardized to zero mean and unit variance over the training images, and
    the *first* ``num_samples`` training images kept (no random sampling, so
    this family has no generation seed).

    Not fixed by any source: the sign of each principal component (scikit-
    learn's deterministic sign convention is used; Jerbi et al. take the
    eigenvectors of ``numpy``'s ``eigh``). It does not change the labels: for
    two repetitions ``<Z_0> = cos(pi x_0) prod_{j>0} cos(pi x_0 x_j)``, which
    is even in every feature.

    Parameters
    ----------
    num_components : int
        Number of PCA components d (also the number of qubits).
    num_samples : int
        Number of leading training images to keep.
    data_dir : pathlib.Path
        This paper's data directory (contains ``fashion_mnist/``).

    Returns
    -------
    tuple of numpy.ndarray
        Features ``(num_samples, d)`` and labels ``<Z_0>`` in [-1, 1].
    """
    images_path = data_dir / FASHION_MNIST_TRAIN_IMAGES
    if not images_path.exists():
        raise FileNotFoundError(
            f"Fashion-MNIST not found at {images_path}. See the Data section of "
            "README.md for the download command."
        )
    images = _read_idx_images(images_path).astype(np.float64) / 255.0
    components = PCA(n_components=num_components, svd_solver="full").fit_transform(
        images
    )
    components = StandardScaler().fit_transform(components)
    features = components[:num_samples]

    compiled = compile_circuit(
        havlicek_encoding_circuit(num_components), num_components, 0
    )
    states = simulate(compiled, features, np.zeros(0))
    # Column 0 of the one-body Z block is <Z> on qubit 0, the first qubit.
    labels = pauli_expectations(states, one_body="Z", two_body="")[:, 0].numpy()
    return features, labels


def _angle(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    """Return the angle between two vectors in radians."""
    cosine = np.dot(vector_a, vector_b) / (
        np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    )
    return math.acos(float(np.clip(cosine, -1.0, 1.0)))


def load_nh3_pes(data_dir: Path, variant: str) -> tuple[np.ndarray, np.ndarray]:
    """Load the ammonia potential energy surface (Schmitz 2019, CC0).

    Each xyz frame (N, H, H, H in Angstrom, energy in Hartree) is converted to
    the six internal coordinates assumed here: the three N-H bond lengths and
    the three H-N-H angles (paper Sec. 3.2: "bond lengths and angles").

    Parameters
    ----------
    data_dir : pathlib.Path
        This paper's data directory (contains ``nh3_pes/``).
    variant : str
        Key of ``NH3_FILES``. The paper's label "STATIC-g32n1-1M" matches no
        file exactly; "g32n-1M" is the primary choice (user decision,
        2026-11-18) and "g32n2-1M" the sensitivity check.

    Returns
    -------
    tuple of numpy.ndarray
        Features ``(193, 6)`` and energies ``(193,)`` in Hartree.
    """
    if variant not in NH3_FILES:
        raise ValueError(f"Unknown NH3 variant '{variant}'.")
    path = data_dir / "nh3_pes" / NH3_FILES[variant]
    if not path.exists():
        raise FileNotFoundError(
            f"NH3-PES file not found at {path}. See the Data section of README.md."
        )
    lines = path.read_text(encoding="utf-8").splitlines()
    features, energies = [], []
    frame_length = 6  # atom count, energy line, four atoms
    for start in range(0, len(lines), frame_length):
        frame = lines[start : start + frame_length]
        if len(frame) < frame_length or not frame[0].strip():
            break
        if int(frame[0]) != 4 or not frame[1].startswith("Energy"):
            raise ValueError(f"Unexpected xyz frame at line {start + 1} of {path}.")
        energies.append(float(frame[1].split("=")[1].split()[0]))
        symbols = [line.split()[0] for line in frame[2:]]
        if symbols != ["N", "H", "H", "H"]:
            raise ValueError(f"Unexpected atom order {symbols} in {path}.")
        positions = np.array(
            [[float(v) for v in line.split()[1:4]] for line in frame[2:]]
        )
        bonds = positions[1:] - positions[0]
        lengths = [float(np.linalg.norm(bond)) for bond in bonds]
        angles = [_angle(bonds[i], bonds[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
        features.append(lengths + angles)
    return np.array(features), np.array(energies)


def load_dataset(
    dataset_cfg: dict[str, Any], data_root: str | Path | None, split_seed: int
) -> Dataset:
    """Build one dataset and split it into training and test parts.

    Parameters
    ----------
    dataset_cfg : dict
        Required keys: ``family`` (key of ``FAMILY_TASKS``), ``variable``
        (int) and ``generation_seed`` (int). ``nh3_pes`` additionally needs
        ``nh3_variant``.
    data_root : str, pathlib.Path or None
        Shared data root (see :func:`paper_data_dir`).
    split_seed : int
        ``random_state`` of the train/test split.

    Returns
    -------
    Dataset
        Unscaled data; feature and target scaling happen inside the
        cross-validation pipeline.

    Raises
    ------
    KeyError
        If a required key is missing.
    ValueError
        If the family is unknown.
    """
    family = dataset_cfg["family"]
    variable = int(dataset_cfg["variable"])
    generation_seed = int(dataset_cfg["generation_seed"])
    if family not in FAMILY_TASKS:
        raise ValueError(f"Unknown dataset family '{family}'.")
    data_dir = paper_data_dir(data_root)
    metadata: dict[str, Any] = {
        "generation_seed": generation_seed,
        "split_seed": split_seed,
    }
    test_size: float | int = TEST_FRACTION
    if family == "two_curves_diff":
        features, targets = generate_two_curves_diff(
            variable,
            NUM_SAMPLES,
            CLASSIFICATION_NUM_FEATURES,
            TWO_CURVES_NOISE,
            generation_seed,
        )
        name = f"two_curves_diff_D{variable}"
        metadata["source"] = "generated, Bowles et al. 2024 procedure"
    elif family == "hidden_manifold_diff":
        features, targets = generate_hidden_manifold_diff(
            variable, NUM_SAMPLES, CLASSIFICATION_NUM_FEATURES, generation_seed
        )
        name = f"hidden_manifold_diff_m{variable}"
        metadata["source"] = "generated, Bowles et al. 2024 procedure"
    elif family == "friedman":
        features, targets = make_friedman1(
            n_samples=NUM_SAMPLES,
            n_features=variable,
            noise=FRIEDMAN_NOISE,
            random_state=generation_seed,
        )
        name = f"friedman_d{variable}"
        metadata["source"] = "generated, sklearn.datasets.make_friedman1"
    elif family == "qfmnist":
        features, targets = generate_qfmnist(variable, NUM_SAMPLES, data_dir)
        name = f"qfmnist_d{variable}"
        metadata["source"] = str(FASHION_MNIST_TRAIN_IMAGES.as_posix())
    else:
        variant = dataset_cfg["nh3_variant"]
        features, targets = load_nh3_pes(data_dir, variant)
        if variable != features.shape[1]:
            raise ValueError("nh3_pes has 6 features; set variable to 6.")
        name = f"nh3_pes_{variant}"
        metadata["source"] = f"nh3_pes/{NH3_FILES[variant]}"
        test_size = NH3_NUM_TEST

    x_train, x_test, y_train, y_test = train_test_split(
        features, targets, test_size=test_size, random_state=split_seed
    )
    metadata["num_train"], metadata["num_test"] = len(y_train), len(y_test)
    logger.debug(
        "Built dataset %s: train %s, test %s", name, x_train.shape, x_test.shape
    )
    return Dataset(
        name=name,
        family=family,
        variable=variable,
        task=FAMILY_TASKS[family],
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        metadata=metadata,
    )


def expand_dataset_configs(dataset_cfgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand ``variables`` lists into one configuration per dataset.

    Parameters
    ----------
    dataset_cfgs : list of dict
        Entries of ``cfg["datasets"]``. Each entry has ``family``,
        ``generation_seed`` and ``variables`` (list of int); ``nh3_pes``
        entries also have ``nh3_variant``.

    Returns
    -------
    list of dict
        One entry per dataset, with ``variable`` instead of ``variables``.
    """
    expanded = []
    for entry in dataset_cfgs:
        for variable in entry["variables"]:
            single = {k: v for k, v in entry.items() if k != "variables"}
            single["variable"] = int(variable)
            expanded.append(single)
    return expanded


def build_dataloader(cfg: dict[str, Any], split: str) -> torch.utils.data.DataLoader:
    """Return a loader over one split of the first configured dataset.

    Kernel methods use the whole split at once, so the loader yields a single
    batch ``(features, targets)``. The experiment code itself calls
    :func:`load_dataset`; this function exists for inspection and for the
    one-batch data check.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with ``datasets`` (list), ``seeds`` and
        ``data_root``.
    split : str
        "train" or "test".

    Returns
    -------
    torch.utils.data.DataLoader
        Loader with one batch of float64 tensors.
    """
    if split not in ("train", "test"):
        raise ValueError(f"Unknown split '{split}'.")
    seeds = cfg["seeds"]
    dataset = load_dataset(
        expand_dataset_configs(cfg["datasets"])[0],
        cfg["data_root"],
        int(seeds["split"]) + int(seeds["offset"]),
    )
    features = dataset.x_train if split == "train" else dataset.x_test
    targets = dataset.y_train if split == "train" else dataset.y_test
    tensors = torch.utils.data.TensorDataset(
        torch.as_tensor(features, dtype=torch.float64),
        torch.as_tensor(targets, dtype=torch.float64),
    )
    return torch.utils.data.DataLoader(tensors, batch_size=len(tensors), shuffle=False)
