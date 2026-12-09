"""QM9 sparse molecular dataset handling for the MOLGAN-QRL reproduction.

Faithful port of the dataset class shipped with the paper's official code
(https://github.com/Ihebhergli22/MolGAN-QRL, data/sparse_molecular_dataset.py,
itself from nicola-decao/MolGAN). The training/evaluation semantics of the
paper depend on this class, so the batch order, split handling and molecule
conversion must stay identical.
"""

from __future__ import annotations

import logging
import os
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class SparseMolecularDataset:
    """Sparse molecular dataset with the paper's exact batching semantics."""

    def load(self, filename, subset=1):
        with open(filename, "rb") as f:
            self.__dict__.update(pickle.load(f))

        self.train_idx = np.random.choice(
            self.train_idx, int(len(self.train_idx) * subset), replace=False
        )
        self.validation_idx = np.random.choice(
            self.validation_idx, int(len(self.validation_idx) * subset), replace=False
        )
        self.test_idx = np.random.choice(
            self.test_idx, int(len(self.test_idx) * subset), replace=False
        )

        self.train_count = len(self.train_idx)
        self.validation_count = len(self.validation_idx)
        self.test_count = len(self.test_idx)

        self.__len = self.train_count + self.validation_count + self.test_count

    def save(self, filename):
        with open(filename, "wb") as f:
            pickle.dump(self.__dict__, f)

    def generate(
        self,
        filename,
        add_h=False,
        filters=lambda x: True,
        size=None,
        validation=0.1,
        test=0.1,
    ):
        from rdkit import Chem

        self.log(f"Extracting {filename}..")

        if filename.endswith(".sdf"):
            self.data = list(
                filter(lambda x: x is not None, Chem.SDMolSupplier(filename))
            )
        elif filename.endswith(".smi"):
            self.data = [
                Chem.MolFromSmiles(line) for line in open(filename).readlines()
            ]

        self.data = list(map(Chem.AddHs, self.data)) if add_h else self.data
        self.data = list(filter(filters, self.data))
        self.data = self.data[:size]

        n_source = len(self.data)
        self._generate_encoders_decoders()
        self._generate_AX()

        self.data = np.array(self.data)
        self.smiles = np.array(self.smiles)
        self.data_S = np.stack(self.data_S)
        self.data_A = np.stack(self.data_A)
        self.data_X = np.stack(self.data_X)
        self.data_D = np.stack(self.data_D)
        self.data_F = np.stack(self.data_F)
        self.data_Le = np.stack(self.data_Le)
        self.data_Lv = np.stack(self.data_Lv)

        self.vertexes = self.data_F.shape[-2]
        self.features = self.data_F.shape[-1]

        self._generate_train_validation_test(validation, test)
        logger.info(
            "DATASET_GENERATED | file=%s | molecules=%d | vertexes=%d | atom_types=%d | bond_types=%d",
            filename,
            len(self.data),
            self.vertexes,
            self.atom_num_types,
            self.bond_num_types,
        )
        return n_source

    def _generate_encoders_decoders(self):
        from rdkit import Chem

        self.log("Creating atoms encoder and decoder..")
        atom_labels = sorted(
            {atom.GetAtomicNum() for mol in self.data for atom in mol.GetAtoms()} | {0}
        )
        self.atom_encoder_m = {label: i for i, label in enumerate(atom_labels)}
        self.atom_decoder_m = dict(enumerate(atom_labels))
        self.atom_num_types = len(atom_labels)
        self.log(
            f"Created atoms encoder and decoder with {self.atom_num_types} atom types and 1 PAD symbol!"
        )

        self.log("Creating bonds encoder and decoder..")
        bond_labels = [Chem.rdchem.BondType.ZERO] + sorted(
            {bond.GetBondType() for mol in self.data for bond in mol.GetBonds()}
        )

        self.bond_encoder_m = {label: i for i, label in enumerate(bond_labels)}
        self.bond_decoder_m = dict(enumerate(bond_labels))
        self.bond_num_types = len(bond_labels)
        self.log(
            f"Created bonds encoder and decoder with {self.bond_num_types} bond types and 1 PAD symbol!"
        )

        self.log("Creating SMILES encoder and decoder..")
        smiles_labels = ["E", *{c for mol in self.data for c in Chem.MolToSmiles(mol)}]
        self.smiles_encoder_m = {label: i for i, label in enumerate(smiles_labels)}
        self.smiles_decoder_m = dict(enumerate(smiles_labels))
        self.smiles_num_types = len(smiles_labels)
        self.log(
            f"Created SMILES encoder and decoder with {self.smiles_num_types} types and 1 PAD symbol!"
        )

    def _generate_AX(self):
        from rdkit import Chem

        self.log("Creating features and adjacency matrices..")

        data = []
        smiles = []
        data_S = []
        data_A = []
        data_X = []
        data_D = []
        data_F = []
        data_Le = []
        data_Lv = []

        max_length = max(mol.GetNumAtoms() for mol in self.data)
        max_length_s = max(len(Chem.MolToSmiles(mol)) for mol in self.data)

        for mol in self.data:
            A = self._genA(mol, connected=True, max_length=max_length)
            D = np.count_nonzero(A, -1)
            if A is not None:
                data.append(mol)
                smiles.append(Chem.MolToSmiles(mol))
                data_S.append(self._genS(mol, max_length=max_length_s))
                data_A.append(A)
                data_X.append(self._genX(mol, max_length=max_length))
                data_D.append(D)
                data_F.append(self._genF(mol, max_length=max_length))

                L = D - A
                Le, Lv = np.linalg.eigh(L)

                data_Le.append(Le)
                data_Lv.append(Lv)

        self.log(date=False)
        self.log(
            f"Created {len(data)} features and adjacency matrices out of {len(self.data)} molecules!"
        )

        self.data = data
        self.smiles = smiles
        self.data_S = data_S
        self.data_A = data_A
        self.data_X = data_X
        self.data_D = data_D
        self.data_F = data_F
        self.data_Le = data_Le
        self.data_Lv = data_Lv
        self.__len = len(self.data)

    def _genA(self, mol, connected=True, max_length=None):

        max_length = max_length if max_length is not None else mol.GetNumAtoms()

        A = np.zeros(shape=(max_length, max_length), dtype=np.int32)

        begin, end = (
            [b.GetBeginAtomIdx() for b in mol.GetBonds()],
            [b.GetEndAtomIdx() for b in mol.GetBonds()],
        )
        bond_type = [self.bond_encoder_m[b.GetBondType()] for b in mol.GetBonds()]

        A[begin, end] = bond_type
        A[end, begin] = bond_type

        degree = np.sum(A[: mol.GetNumAtoms(), : mol.GetNumAtoms()], axis=-1)

        return A if connected and (degree > 0).all() else None

    def _genX(self, mol, max_length=None):

        max_length = max_length if max_length is not None else mol.GetNumAtoms()

        return np.array(
            [self.atom_encoder_m[atom.GetAtomicNum()] for atom in mol.GetAtoms()]
            + [0] * (max_length - mol.GetNumAtoms()),
            dtype=np.int32,
        )

    def _genS(self, mol, max_length=None):
        from rdkit import Chem

        max_length = (
            max_length if max_length is not None else len(Chem.MolToSmiles(mol))
        )

        return np.array(
            [self.smiles_encoder_m[c] for c in Chem.MolToSmiles(mol)]
            + [self.smiles_encoder_m["E"]] * (max_length - len(Chem.MolToSmiles(mol))),
            dtype=np.int32,
        )

    def _genF(self, mol, max_length=None):

        max_length = max_length if max_length is not None else mol.GetNumAtoms()

        features = np.array(
            [
                [
                    *[a.GetDegree() == i for i in range(5)],
                    *[a.GetExplicitValence() == i for i in range(9)],
                    *[int(a.GetHybridization()) == i for i in range(1, 7)],
                    *[a.GetImplicitValence() == i for i in range(9)],
                    a.GetIsAromatic(),
                    a.GetNoImplicit(),
                    *[a.GetNumExplicitHs() == i for i in range(5)],
                    *[a.GetNumImplicitHs() == i for i in range(5)],
                    *[a.GetNumRadicalElectrons() == i for i in range(5)],
                    a.IsInRing(),
                    *[a.IsInRingSize(i) for i in range(2, 9)],
                ]
                for a in mol.GetAtoms()
            ],
            dtype=np.int32,
        )

        return np.vstack(
            (features, np.zeros((max_length - features.shape[0], features.shape[1])))
        )

    def matrices2mol(self, node_labels, edge_labels, strict=False):
        from rdkit import Chem

        mol = Chem.RWMol()

        for node_label in node_labels:
            mol.AddAtom(Chem.Atom(self.atom_decoder_m[node_label]))

        for start, end in zip(*np.nonzero(edge_labels)):
            if start > end:
                mol.AddBond(
                    int(start), int(end), self.bond_decoder_m[edge_labels[start, end]]
                )

        if strict:
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                mol = None

        return mol

    def seq2mol(self, seq, strict=False):
        from rdkit import Chem

        mol = Chem.MolFromSmiles(
            "".join([self.smiles_decoder_m[e] for e in seq if e != 0])
        )

        if strict:
            try:
                Chem.SanitizeMol(mol)
            except Exception:
                mol = None

        return mol

    def _generate_train_validation_test(self, validation, test):
        self.log("Creating train, validation and test sets..")

        validation = int(validation * len(self))
        test = int(test * len(self))
        train = len(self) - validation - test

        self.all_idx = np.random.permutation(len(self))
        self.train_idx = self.all_idx[0:train]
        self.validation_idx = self.all_idx[train : train + validation]
        self.test_idx = self.all_idx[train + validation :]

        self.train_counter = 0
        self.validation_counter = 0
        self.test_counter = 0

        self.train_count = train
        self.validation_count = validation
        self.test_count = test

        self.log(
            f"Created train ({train} items), validation ({validation} items) and test ({test} items) sets!"
        )

    def _next_batch(self, counter, count, idx, batch_size):
        if batch_size is not None:
            if counter + batch_size >= count:
                counter = 0
                np.random.shuffle(idx)

            output = [
                obj[idx[counter : counter + batch_size]]
                for obj in (
                    self.data,
                    self.smiles,
                    self.data_S,
                    self.data_A,
                    self.data_X,
                    self.data_D,
                    self.data_F,
                    self.data_Le,
                    self.data_Lv,
                )
            ]

            counter += batch_size
        else:
            output = [
                obj[idx]
                for obj in (
                    self.data,
                    self.smiles,
                    self.data_S,
                    self.data_A,
                    self.data_X,
                    self.data_D,
                    self.data_F,
                    self.data_Le,
                    self.data_Lv,
                )
            ]

        return [counter] + output

    def next_train_batch(self, batch_size=None):
        out = self._next_batch(
            counter=self.train_counter,
            count=self.train_count,
            idx=self.train_idx,
            batch_size=batch_size,
        )
        self.train_counter = out[0]

        return out[1:]

    def next_validation_batch(self, batch_size=None):
        out = self._next_batch(
            counter=self.validation_counter,
            count=self.validation_count,
            idx=self.validation_idx,
            batch_size=batch_size,
        )
        self.validation_counter = out[0]

        return out[1:]

    def next_test_batch(self, batch_size=None):
        out = self._next_batch(
            counter=self.test_counter,
            count=self.test_count,
            idx=self.test_idx,
            batch_size=batch_size,
        )
        self.test_counter = out[0]

        return out[1:]

    @staticmethod
    def log(msg="", date=True):
        print(
            str(datetime.now().strftime("%Y-%m-%d %H:%M:%S")) + " " + str(msg)
            if date
            else str(msg)
        )

    def __len__(self):
        return self.__len


# Repository root, so relative data roots resolve no matter which directory
# the shared runtime executes the runner from (repo root or paper folder).
REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_data_root(cfg) -> Path:
    """Resolve the shared data root (``<repo>/data`` by default).

    The shared runtime rewrites ``cfg["data_root"]`` to an absolute path when
    it is configured; without it, the repository data root applies.
    """
    root = cfg.get("data_root") or os.environ.get("DATA_DIR")
    path = Path(root).expanduser() if root else REPO_ROOT / "data"
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def paper_data_dir(cfg) -> Path:
    """The paper's dataset directory: <data root>/MOLGAN-QRL/qm9."""
    return resolve_data_root(cfg) / "MOLGAN-QRL" / "qm9"


def build_dataloader(cfg, split="train"):
    """Load the sparse molecular dataset and return (dataset, raw batch).

    The paper's training loop consumes ``data.next_train_batch`` /
    ``next_validation_batch`` directly, so the "loader" is the dataset
    object itself plus one verified batch.
    """
    filename = paper_data_dir(cfg) / cfg["mol_data"]
    if not filename.exists():
        raise FileNotFoundError(
            f"Sparse dataset not found: {filename}. Generate it with "
            f"utils/preprocess.py or place it there (see README Data section)."
        )
    dataset = SparseMolecularDataset()
    dataset.load(str(filename), subset=float(cfg.get("data_subset", 1.0)))
    logger.info(
        "DATASET_READY | file=%s | split=%s | total=%d | train=%d | validation=%d | test=%d | vertexes=%d | atom_types=%d | bond_types=%d",
        filename,
        split,
        len(dataset),
        dataset.train_count,
        dataset.validation_count,
        dataset.test_count,
        dataset.vertexes,
        dataset.atom_num_types,
        dataset.bond_num_types,
    )
    return dataset
