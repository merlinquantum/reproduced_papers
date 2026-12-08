"""Generate notebook.ipynb (Phase 7).

Usage: python utils/build_notebook.py . ; then ruff check --fix / ruff format the notebook and execute it in a fresh kernel.
"""

import sys
from pathlib import Path

import nbformat as nbf

paper_dir = Path(sys.argv[1])
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# SlimQFL: Does a Trainable Measurement Make Quantum Federated Learning Robust to Bad Channels?

This notebook reproduces **Park, Lee, Son, Jung & Kim, "Quantum federated learning with pole-angle quantum local training and trainable measurement", *Neural Networks* 187 (2025) 107301** ([DOI](https://doi.org/10.1016/j.neunet.2025.107301), preprint arXiv 2207.10221).

It is written as a scientific argument. It states:
1. the claim;
2. what evidence would refute it;
3. the method, with known-answer checks;
4. small live experiments;
5. the stored full results (766 simulated runs, including a post-handoff encoder-layout check);
6. fair baselines and controls;
7. a photonic (MerLin) adaptation;
8. a claim-by-claim verdict.

**What runs live.** Every computation below either runs live on CPU (about 1.5 min in total on a 10-core laptop) or loads durable, generated records from `results/`. Nothing is typed in by hand. Live runs replay stored seeds, so they also check that the stored records are reproducible.

| Section | Content |
|---|---|
| 1 | Problem and claims, with falsification criteria |
| 2 | Data, splits, metric and protocol |
| 3 | The model in equations |
| 4 | Known-answer sanity checks |
| 5 | Model and pipeline walkthrough |
| 6 | Small live experiment |
| 7 | Headline reproduction result (Fig. 6) |
| 8 | Fair baseline comparison |
| 9 | Controls and ablations |
| 10 | Robustness and uncertainty |
| 11 | Photonic (MerLin) assessment |
| 12 | Claim-level conclusion and limitations |
""")

code(r"""
import contextlib
import io
import json
import math
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import Image, display

PAPER_DIR = Path.cwd().resolve()
assert (PAPER_DIR / "lib" / "runner.py").exists(), "Run this notebook from papers/slimqfl_pole_angle"
REPO_ROOT = PAPER_DIR.parents[1]
for path in (str(PAPER_DIR), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from lib.analysis import paired_comparison  # noqa: E402
from lib.channel import UplinkChannel, outage_probability  # noqa: E402
from lib.data import FederatedData  # noqa: E402
from lib.models import build_model, group_sizes  # noqa: E402
from lib.simulator import pole_observables  # noqa: E402
from runtime_lib import run_from_project  # noqa: E402
from runtime_lib.config import load_config  # noqa: E402

torch.set_num_threads(1)
RESULTS = PAPER_DIR / "results"
SWEEPS = RESULTS / "sweeps"
NOTEBOOK_START = time.time()
COLORS = {"slimqfl": "#257de0", "vanilla_qfl": "#f47230", "slimqfl_pole": "#00b894",
          "classical_fl": "#8c6bd6", "classical_slimfl": "#c9477a", "logistic_fl": "#6b6b6b"}
NAMES = {"slimqfl": "SlimQFL", "vanilla_qfl": "Vanilla QFL", "slimqfl_pole": "SlimQFL-Pole",
         "classical_fl": "Classical FL (MLP 16-3-4)", "classical_slimfl": "Classical SlimFL (MLP)",
         "logistic_fl": "Logistic regression FL"}
print(f"Python {platform.python_version()}, torch {torch.__version__}, numpy {np.__version__}")
print(f"Platform: {platform.platform()}, CPU cores: {os.cpu_count()}, CUDA available: {torch.cuda.is_available()}")
print("Execution device for every live run: cpu (1 torch thread)")
""")

md(r"""
## 1. Problem statement and paper claim

In wireless federated learning (FL), each device trains locally and uploads its model. When a device's fading channel is too weak for the whole model, its update is lost.

SlimQFL gives each device a 4-qubit quantum neural network (QSNN) with two parameter groups:
- **angle** parameters: 36 rotation angles in the circuit;
- **pole** parameters: 4 angles that rotate each qubit's *measurement basis*.

On a weak channel, a device can still upload the tiny pole group (4 numbers), so the server receives *something* from more devices.

**Claims tested here** (the paper's wording is paraphrased; the inventory is in `LOG.md`):

| ID | Claim | Paper evidence |
|---|---|---|
| C1 | SlimQFL keeps more accuracy than Vanilla QFL (and Classical FL) as the channel worsens from −40 to −20 dB, because poles still arrive. | Fig. 6 |
| C2 | SlimQFL has the highest accuracy in every channel condition (+11.7 % over Vanilla QFL). | Abstract, Fig. 6 |
| C3 | FL with QNNs beats Classical FL at about the same parameter count. | Fig. 6(a) |
| C4 | Pole training alone (4 parameters) learns, but below the full model. | Fig. 6, Tables 4-6 |
| C5 | Pole-then-angle training adds accuracy over angle-only training. | Sec. 1 |
| C6-C8 | Accuracy rises with the number of devices N and local iterations L; the batch size B has no consistent effect. | Fig. 7 |
| C9 | On Medical MNIST, all methods are high and Pole drops at −20 dB. | Tables 4-6 |

**Falsifiable research question.** Under a documented protocol, does SlimQFL beat Vanilla QFL at −20 dB while tying it at −40 dB? And does that advantage come from the quantum model rather than from the two-message transmission scheme?

**These rules were written before any result** (`LOG.md`, Phase 1). Evidence that would weaken or refute the claims:
- **W1 (C1, C2).** SlimQFL − Vanilla QFL at −20 dB is not > 0 in at least 4 of 5 seeds with paired t-test p < 0.05. A "tie" is a 95 % CI containing 0 and |gap| < 3 pp.
- **W2 (C1, C2).** The sign of the gap depends on the unstated threshold or aggregation rule. This makes C1 *unresolved*.
- **W3 (C1 mechanism).** A **classical** slimmable model sent with the same two thresholds gains a comparable robustness margin. The effect is then not quantum-specific.
- **W4 (C3).** A classical model of similar size, given the same tuning budget, matches or beats the QNNs.
- **W5 (C5).** With every message received, SlimQFL ties Vanilla QFL.
""")

md(r"""
## 2. Data, splits, metric and evaluation protocol

**mini-MNIST** (the main task):
- MNIST digits 0-3, downscaled from 28×28 to 4×4 by an exact 7×7 block mean (inter-area), with pixels in [0, 1].
- Each of N = 10 devices draws 64 training images without replacement (IID), fixed by the seed.
- A further 1,000 training images form a **validation split**. It is used *only* for the learning-rate tuning in Section 8.
- The **test set** is all 4,157 test images of digits 0-3, which matches the paper's Table 3.

**Medical MNIST** (AbdomenCT vs HeadCT, Tables 4-6) is a binary sanity check, reported in Section 9.

**Metric.** Top-1 test accuracy of the global model after every round. The primary endpoint is the **mean over rounds 191-200**, which smooths round-to-round noise; round-200 accuracy is also stored.

**Statistics.**
- 5 seeds (0-4) per setting. A seed fixes the initialisation, the device data, the batch order and the fading draws, so methods are compared **paired**.
- Results are reported as mean ± sample std, with paired differences, a 95 % t-interval, a paired t-test and an exact Wilcoxon test.
- With n = 5, the smallest possible two-sided Wilcoxon p is 0.0625.

**Settings stated by the paper (Table 2):** N 10, L 10, B 32, 200 rounds, SGD with lr 0.01 and decay 0.001, w = 1.6.

**Unstated settings.** These are inferred by us and labelled. The material ones are varied in Section 9:

| Setting | Our primary choice | Varied? |
|---|---|---|
| Rate thresholds | u_whole = 8 bit/s/Hz, u_pole = 0.8 | 6, 9, 9.5, 10 |
| Aggregation | Algorithm 2 as written: update only if both groups arrive | Eq. 18 per-group averaging |
| Encoder scale | angle = π·pixel | standardised pixels |
| Initialisation | angles U(−π, π), poles 0 | no |
| Classical FL | our MLP 16-3-4 (67 parameters); the paper says "56 parameters", no architecture | plus logistic regression (68) and a slimmable MLP |
""")

code(r"""
cfg = load_config(PAPER_DIR / "configs" / "defaults.json")
cfg["data_root"] = str(REPO_ROOT / "data")
data = FederatedData(cfg, seed=0)
print("device features:", tuple(data.device_features.shape), "(devices, samples, pixels)")
print("validation:", tuple(data.validation_features.shape), " test:", tuple(data.test_features.shape))
print("classes:", data.num_classes, " pixel range:", float(data.device_features.min()), "-", float(data.device_features.max()))
counts = torch.bincount(data.test_labels, minlength=4).tolist()
print("test images per class (paper Table 3: 980 / 1135 / 1032 / 1010):", counts)
assert counts == [980, 1135, 1032, 1010]

fig, axes = plt.subplots(1, 8, figsize=(9, 1.5))
for axis, index in zip(axes, range(8)):
    axis.imshow(data.device_features[0, index].reshape(4, 4), cmap="gray", vmin=0, vmax=1)
    axis.set_title(f"label {int(data.device_labels[0, index])}", fontsize=8)
    axis.axis("off")
fig.suptitle("Device 0, first 8 training images at the 4x4 resolution the QNN sees", fontsize=9)
plt.show()
""")

md(r"""
## 3. The model in equations

**Encoder.** Each 4×4 image is encoded row by row: qubit q receives the pixels x of image row q as the rotations RY(πx), RZ(πx), RX(πx), RY(πx). This is the gate sequence of torchquantum's `4x4_ryzxy` encoder (the library the authors used), but torchquantum gives wire q image *column* q, so ours is its transpose. That difference is a candidate cause of the accuracy gap in §7 (README, Limitations).

**PQC (angle group, 36 parameters).** 3 layers of [RX, RY, RZ on every qubit, then CNOTs 0→1→2→3→0].

**Trainable measurement (pole group, 4 parameters).** The paper's Eq. 14 multiplied out gives, for qubit k,

$$M_{\theta_k} = R(\theta_k/2)^\top Z\, R(\theta_k/2) = \cos\theta_k\, Z_k - \sin\theta_k\, X_k ,\qquad \text{logit}_k = w\,\langle M_{\theta_k}\rangle,\ w = 1.6.$$

θ = 0 is the plain Z readout, which is Vanilla QFL.

**Local training (Algorithm 1).** L passes of SGD on the poles only, then L passes on the angles only. Variants:
- SlimQFL-Pole trains the poles only;
- Vanilla QFL trains the angles only, with the poles fixed at 0.

**Uplink.** For device n in round t, the rate is R = log2(1 + g/σ²), with g ~ Exp(1). The probability that a message with threshold u is lost is

$$P_{\text{out}}(u) = 1 - \exp\!\big(-(2^u - 1)\,\sigma^2\big).$$

- SlimQFL sends both groups if R ≥ u_whole, and the poles only if R ≥ u_pole.
- Vanilla QFL and Classical FL send one message if R ≥ u_whole.

**Aggregation.** The server averages each group over the devices it received. Algorithm 2 updates the global model only if both groups arrived from at least one device. Eq. 18 updates each group separately. The paper gives both; we test both.

**Gradients.** Exact state-vector simulation with autograd, as in the paper's Sec. 5.1. No shot noise.
""")

md(r"""
## 4. Known-answer sanity checks

Before trusting any accuracy, we check the building blocks against closed-form answers.
""")

code(r"""
# (a) Pole observable = cos(theta) Z - sin(theta) X  (paper Eq. 14), via lib.simulator.pole_observables
Z = np.array([[1, 0], [0, -1]])
X = np.array([[0, 1], [1, 0]])
for theta in (0.0, 0.7, math.pi / 2, 2.5):
    R = np.array([[math.cos(theta / 2), -math.sin(theta / 2)], [math.sin(theta / 2), math.cos(theta / 2)]])
    assert np.allclose(R.T @ Z @ R, math.cos(theta) * Z - math.sin(theta) * X)
z_vals = torch.tensor([[[0.3, -0.2]]], dtype=torch.float64)
x_vals = torch.tensor([[[0.5, 0.1]]], dtype=torch.float64)
assert torch.allclose(pole_observables(z_vals, x_vals, torch.zeros(1, 2, dtype=torch.float64)), z_vals)
assert torch.allclose(pole_observables(z_vals, x_vals, torch.full((1, 2), math.pi / 2, dtype=torch.float64)), -x_vals)
print("(a) Eq. 14 observable: theta=0 gives Z, theta=pi/2 gives -X  -> OK")

# (b) Parameter counts of Table 2 and of our classical baselines
model_cfg = dict(cfg["model"])
for kind in ("qsnn", "mlp", "logistic"):
    sizes = group_sizes(build_model({**model_cfg, "kind": kind}, 16, 4, torch.float32))
    print(f"(b) {kind:9s} parameter groups {sizes}  total {sum(sizes.values())}")

# (c) Outage probability: closed form vs Monte Carlo of lib.channel.UplinkChannel
print("(c) whole-model outage at u_whole = 8 (closed form vs 50 devices x 4000 rounds of simulated fading):")
for noise_db in (-40.0, -30.0, -20.0):
    channel = UplinkChannel({"kind": "rayleigh", "noise_power_db": noise_db, "u_whole": 8.0,
                             "small_payload_fraction": 0.1}, seed=0, num_devices=50, num_rounds=4000)
    simulated = 1 - np.mean([channel.received(t, "whole").mean() for t in range(4000)])
    analytic = outage_probability(8.0, noise_db)
    print(f"    {noise_db:5.0f} dB: analytic {analytic:6.3f}  simulated {simulated:6.3f}   pole outage {outage_probability(0.8, noise_db):.4f}")
    assert abs(simulated - analytic) < 0.01
""")

md(r"""
**Observation.** The trainable measurement is exactly the paper's Eq. 14 observable. The model sizes are 4 + 36 = 40 for the QSNN, 67 for the MLP and 68 for logistic regression. The fading simulator matches the closed-form outage.

**Inference.** Under our primary thresholds, the whole-model message is lost 2.5 % / 22.5 % / 92.2 % of the time at −40 / −30 / −20 dB. The pole message is lost below 1 % of the time at every noise level. So at −20 dB, Vanilla QFL loses about 92 % of uploads while SlimQFL still delivers poles: this is the condition under which C1 should appear.

**Remaining uncertainty.** The paper does not state its thresholds. Section 9 varies them.

The simulator is also checked against dense Kronecker-product matrices in `tests/test_simulator.py`, one of 25 tests (`pytest -q`).
""")

md(r"""
## 5. Model and pipeline walkthrough

One QSNN forward pass on device data, through `lib.models`. A model holds a *batch of devices*, so every device keeps its own parameters, and each device's gradient depends only on its own data. A unit test checks this independence.
""")

code(r"""
qsnn = build_model(model_cfg, data.num_features, data.num_classes, torch.float32)
params = qsnn.init_parameters(torch.Generator().manual_seed(11), model_cfg)
device_params = {name: value.unsqueeze(0).repeat(data.device_features.shape[0], *[1] * value.dim()) for name, value in params.items()}
logits = qsnn.logits(device_params, data.device_features[:, :5])
print("parameter groups:", {name: tuple(value.shape) for name, value in device_params.items()}, "(devices, ...)")
print("logits shape (devices, batch, classes):", tuple(logits.shape))
print("logits of device 0, first image:", [round(v, 3) for v in logits[0, 0].tolist()], "  (bounded by w = 1.6)")
print("untrained test accuracy of this init:",
      float((qsnn.logits({n: v[:1] for n, v in device_params.items()}, data.test_features.unsqueeze(0))[0].argmax(-1) == data.test_labels).float().mean()))
""")

md(r"""
The federated loop (`lib/federated.py`) runs one round as follows:
1. **Local training.** Each device runs Algorithm 1 (L pole passes, then L angle passes, for SlimQFL).
2. **Upload.** `lib/channel.py` decides which messages arrive.
3. **Aggregation.** The server aggregates with Algorithm 2 or Eq. 18.
4. **Download.** Every device downloads the global model; the downlink is perfect, as the paper states.

`lib/runner.py::train_and_evaluate` wraps this loop. It writes the run artifacts: `config_snapshot.json`, `run.log`, `run_status.json` and `metrics.json`.
""")

md(r"""
## 6. Small live experiment

We run the **full-length** E1 setting live at −20 dB: 200 rounds, N 10, L 10, B 32. Each run takes about 10-15 s on one CPU thread. Three groups of runs:
- SlimQFL and Vanilla QFL at the primary protocol, for seeds 0 and 1;
- the **severe-outage** cell (u_whole = 9) for seed 0: Vanilla QFL, SlimQFL with Algorithm 2, and SlimQFL with per-group (Eq. 18) aggregation;
- the tuned logistic-regression baseline (lr 0.3), for seed 0.

Each run goes through the same shared runtime as the stored sweeps (`implementation.py` → `lib/runner.py`), in a temporary output folder. These are **live replays of stored seeds**, not new evidence. They check that the stored records are reproducible on this machine.
""")

code(r"""
LIVE_OUT = Path(tempfile.mkdtemp(prefix="slimqfl_nb_"))

def live_run(config, seed, *extra):
    cwd = Path.cwd()
    try:
        # The shared runtime logs every config load at INFO: keep that out of the notebook output.
        with contextlib.redirect_stderr(io.StringIO()):
            run_dir = run_from_project(PAPER_DIR, ["--config", config, "--seed", str(seed), "--outdir", str(LIVE_OUT),
                                                   "--log-level", "warning", *extra])
    finally:
        os.chdir(cwd)
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED", status
    return json.loads((run_dir / "metrics.json").read_text())

LIVE_PLAN = {
    ("slimqfl", "primary", 0): ("configs/e1_slimqfl_original.json", 0, "--noise-db", "-20"),
    ("vanilla_qfl", "primary", 0): ("configs/e1_vanilla_qfl_original.json", 0, "--noise-db", "-20"),
    ("slimqfl", "primary", 1): ("configs/e1_slimqfl_original.json", 1, "--noise-db", "-20"),
    ("vanilla_qfl", "primary", 1): ("configs/e1_vanilla_qfl_original.json", 1, "--noise-db", "-20"),
    ("vanilla_qfl", "u9", 0): ("configs/e1_vanilla_qfl_original.json", 0, "--noise-db", "-20", "--u-whole", "9"),
    ("slimqfl", "u9", 0): ("configs/e1_slimqfl_original.json", 0, "--noise-db", "-20", "--u-whole", "9"),
    ("slimqfl", "u9_per_group", 0): ("configs/e1_slimqfl_original.json", 0, "--noise-db", "-20", "--u-whole", "9",
                                     "--aggregation", "per_group"),
    ("logistic_fl", "tuned", 0): ("configs/e1_logistic_fl_classical.json", 0, "--noise-db", "-20", "--lr", "0.3"),
}
live = {}
for key, (config, seed, *extra) in LIVE_PLAN.items():
    started = time.time()
    live[key] = live_run(config, seed, *extra)
    print(f"{str(key):42s} last-10 test acc {live[key]['last10_mean_test_accuracy']:.4f}   "
          f"rounds with a global update {live[key]['fraction_rounds_updated']:.2f}   {time.time() - started:5.1f} s")
""")

code(r"""
def load_summary(sweep_id):
    return json.loads((SWEEPS / f"{sweep_id}_summary.json").read_text())

def per_seed(sweep_id, config_stem, **overrides):
    # Per-seed metric of the unique candidate of a stored sweep matching config and overrides.
    matches = []
    for row in load_summary(sweep_id)["rows"]:
        candidate = row["candidate"]
        if Path(candidate["config"]).stem != config_stem:
            continue
        if any(candidate.get(path) != value for path, value in overrides.items()):
            continue
        extra = set(candidate) - {"config"} - set(overrides)
        if extra:
            continue
        matches.append(row)
    assert len(matches) == 1, (sweep_id, config_stem, overrides, len(matches))
    return dict(zip(matches[0]["seeds"], matches[0]["metric_values"]))

stored = {
    ("slimqfl", "primary"): per_seed("e1_main", "e1_slimqfl_original", **{"channel.noise_power_db": -20.0}),
    ("vanilla_qfl", "primary"): per_seed("e1_main", "e1_vanilla_qfl_original", **{"channel.noise_power_db": -20.0}),
    ("vanilla_qfl", "u9"): per_seed("s2_severe_outage", "e1_vanilla_qfl_original", **{"channel.noise_power_db": -20.0, "channel.u_whole": 9.0}),
    ("slimqfl", "u9"): per_seed("s2_severe_outage", "e1_slimqfl_original", **{"channel.noise_power_db": -20.0, "channel.u_whole": 9.0}),
    ("slimqfl", "u9_per_group"): per_seed("s2_severe_outage", "e1_slimqfl_original", **{"channel.noise_power_db": -20.0, "channel.u_whole": 9.0, "federated.aggregation": "per_group"}),
    ("logistic_fl", "tuned"): per_seed("p5_tuned_e1", "e1_logistic_fl_classical", **{"channel.noise_power_db": -20.0, "training.lr": 0.3}),
}
print(f"{'live run':42s} {'live':>8s} {'stored':>8s}  |diff|")
worst = 0.0
for (method, setting, seed), metrics in live.items():
    stored_value = stored[(method, setting)][seed]
    difference = abs(metrics["last10_mean_test_accuracy"] - stored_value)
    worst = max(worst, difference)
    print(f"{str((method, setting, seed)):42s} {metrics['last10_mean_test_accuracy']:8.4f} {stored_value:8.4f}  {difference:.1e}")
print("largest |live - stored| =", f"{worst:.1e}")
assert worst < 1e-6, "live replays must reproduce the stored records"
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for axis, setting, title in ((axes[0], "primary", "-20 dB, u_whole = 8, Algorithm 2 (primary)"),
                             (axes[1], "u9", "-20 dB, u_whole = 9 (severe outage), seed 0")):
    for (method, run_setting, seed), metrics in live.items():
        label_setting = run_setting
        if run_setting not in (setting, setting + "_per_group") or method == "logistic_fl":
            continue
        curve = metrics["history"]["test_accuracy"]
        style = "--" if run_setting.endswith("per_group") else ("-" if seed == 0 else ":")
        label = f"{NAMES[method]}{' per-group (Eq. 18)' if run_setting.endswith('per_group') else ''}, seed {seed}"
        axis.plot(range(1, len(curve) + 1), curve, style, color=COLORS[method], lw=1.2, label=label)
    axis.axhline(0.25, color="#bbbbbb", ls=":", lw=0.8)
    axis.set_title(title, fontsize=9)
    axis.set_xlabel("communication round")
    axis.grid(True, color="#eeeeee")
    axis.legend(fontsize=7, frameon=False)
axes[0].set_ylabel("test accuracy (global model)")
axes[0].set_ylim(0.2, 0.7)
fig.suptitle("Live full-length runs (simulated; dotted grey line = chance)", fontsize=9)
plt.tight_layout()
plt.show()
""")

md(r"""
**Observation.**
- **Primary protocol.** SlimQFL and Vanilla QFL reach 51-62 % and, for each seed, their curves overlap, even though Vanilla QFL loses about 92 % of its uploads at −20 dB. A global update still happens in 52-60 % of rounds.
- **Severe outage (u_whole = 9).** The angle message is lost 99.4 % of the time, so Vanilla QFL and Algorithm-2 SlimQFL update the global model in only 7 % of rounds and learn slowly (48 % and 51 % for seed 0). Per-group SlimQFL updates the poles in every round and ends highest (53 %).
- **Reproducibility.** The live replays reproduce the stored per-seed records exactly (largest difference printed above).

**Inference.** At −20 dB, the ~8 % of uploads that survive (≈ 0.8 devices per round) are still enough to train a 36-parameter model. The channel therefore costs only about 2 pp. The paper's large Vanilla QFL drop needs a regime where angle messages *essentially never* arrive.

**Remaining uncertainty.** Two seeds are shown here; all 5 are in Section 7.
""")

md(r"""
## 7. Headline reproduction result (Fig. 6)

Full E1 sweep `e1_main`: 6 methods × 3 noise levels × 5 seeds = 90 runs, `COMPLETE SWEEP`. Loaded from `results/sweeps/e1_main_summary.json`, which is generated from each run's `metrics.json`.

Paper values are digitised from Fig. 6 at round 200 (±3 pp). The paper shows one curve per method, with no seeds or error bars.
""")

code(r"""
PAPER_FIG6 = {"slimqfl": (75, 65, 52), "vanilla_qfl": (75, 55, 42), "slimqfl_pole": (42, 39, 35), "classical_fl": (47, 40, 43)}
NOISE = (-40.0, -30.0, -20.0)
CONFIG = {"slimqfl": "e1_slimqfl_original", "vanilla_qfl": "e1_vanilla_qfl_original", "slimqfl_pole": "e1_slimqfl_pole_original",
          "classical_fl": "e1_classical_fl_classical", "classical_slimfl": "e1_classical_slimfl_classical", "logistic_fl": "e1_logistic_fl_classical"}
e1 = {(m, n): per_seed("e1_main", CONFIG[m], **{"channel.noise_power_db": n}) for m in CONFIG for n in NOISE}
summary = load_summary("e1_main")
print(f"e1_main: {summary['verdict']}, {summary['successful_runs']}/{summary['expected_runs']} runs, metric {summary['metric']}\n")
print(f"{'method':28s}" + "".join(f"{int(n):>22d} dB" for n in NOISE))
for m in CONFIG:
    cells = []
    for i, n in enumerate(NOISE):
        values = np.array(list(e1[(m, n)].values())) * 100
        paper = f" ({PAPER_FIG6[m][i]})" if m in PAPER_FIG6 else ""
        cells.append(f"{values.mean():6.1f} +- {values.std(ddof=1):4.1f}{paper:>6s}")
    print(f"{NAMES[m]:28s}" + "".join(f"{c:>25s}" for c in cells))
print("\nValues: ours (paper), last-10-round mean test accuracy in %, mean +- std over seeds 0-4.")
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for m in CONFIG:
    means = [100 * np.mean(list(e1[(m, n)].values())) for n in NOISE]
    stds = [100 * np.std(list(e1[(m, n)].values()), ddof=1) for n in NOISE]
    axes[0].errorbar(NOISE, means, yerr=stds, fmt="-o", color=COLORS[m], capsize=3, label=f"{NAMES[m]} (ours)")
    if m in PAPER_FIG6:
        axes[0].plot(NOISE, PAPER_FIG6[m], "x--", color=COLORS[m], alpha=0.6)
axes[0].set_xticks(NOISE)
axes[0].set_xlabel("noise power sigma^2 (dB)")
axes[0].set_ylabel("test accuracy (%)")
axes[0].set_title("Fig. 6: ours (circles, mean +- std) vs paper (crosses)", fontsize=9)
axes[0].legend(fontsize=7, frameon=False, ncol=2, loc="lower left")
axes[0].grid(True, color="#eeeeee")
axes[0].set_ylim(20, 90)

gaps = [paired_comparison(e1[("slimqfl", n)], e1[("vanilla_qfl", n)]) for n in NOISE]
axes[1].errorbar(NOISE, [100 * g["mean_difference"] for g in gaps],
                 yerr=[[100 * (g["mean_difference"] - g["ci95_low"]) for g in gaps], [100 * (g["ci95_high"] - g["mean_difference"]) for g in gaps]],
                 fmt="o", color=COLORS["slimqfl"], capsize=4, label="ours: SlimQFL - Vanilla QFL (95 % CI)")
for seed in range(5):
    axes[1].plot(NOISE, [100 * (e1[("slimqfl", n)][seed] - e1[("vanilla_qfl", n)][seed]) for n in NOISE], ".", color="#999999")
axes[1].plot(NOISE, [a - b for a, b in zip(PAPER_FIG6["slimqfl"], PAPER_FIG6["vanilla_qfl"])], "x--", color="black", label="paper (digitised)")
axes[1].axhspan(-3, 3, color="#f0f0f0", label="tie band |gap| < 3 pp")
axes[1].axhline(0, color="black", lw=0.6)
axes[1].set_xticks(NOISE)
axes[1].set_xlabel("noise power sigma^2 (dB)")
axes[1].set_ylabel("SlimQFL - Vanilla QFL (pp)")
axes[1].set_title("Paired difference; grey dots = individual seeds", fontsize=9)
axes[1].legend(fontsize=7, frameon=False)
axes[1].grid(True, color="#eeeeee")
plt.tight_layout()
plt.show()
for n, g in zip(NOISE, gaps):
    print(f"SlimQFL - Vanilla QFL @ {int(n)} dB: {100*g['mean_difference']:+.1f} pp [{100*g['ci95_low']:+.1f}, {100*g['ci95_high']:+.1f}], "
          f"t p = {g['t_pvalue']:.3f}, Wilcoxon p = {g['wilcoxon_pvalue']:.3f}, {g['positive_seeds']}/5 seeds > 0")
""")

md(r"""
**Observation.**
- At −40 dB our QSNNs reach about 60 %, against the paper's 75 %. The table and the left panel use the same stored per-seed values.
- The channel costs SlimQFL and Vanilla QFL only about 2 pp each from −40 to −20 dB; the paper reports drops of 23 and 33 pp.
- SlimQFL − Vanilla QFL is a tie at every noise level (−20 dB: +0.3 pp [−2.3, +2.9]).
- SlimQFL-Pole is flat at 33.6 %, between chance (25 %) and the full models.

**Inference.** Under the primary protocol, W1 holds: **C1 and C2 are not reproduced**. C4 holds qualitatively. The QSNN level gap (~15 pp) is a separate issue. Gap diagnosis (`LOG.md`, G1) found train ≈ test accuracy, i.e. underfitting: a centralised ceiling of about 61 %, or about 69 % with standardised pixels.

**Remaining uncertainty.** The thresholds and aggregation rule are unstated, and W2 asks whether the sign depends on them. Section 9 answers this.

**Claim impact.** C1 is weakened, C2 contradicted under this protocol, C4 reproduced qualitatively.
""")

md(r"""
### 7b. Encoder layout check (post-handoff, 2026-12-08)

Our encoder gives qubit q image **row** q. torchquantum's `4x4_ryzxy`, the library the authors used, gives wire q image **column** q (verified in its source and by `tests/test_simulator.py`). Every result above uses the row layout.

The predeclared sweep `e1_column_layout` reruns SlimQFL and Vanilla QFL at −40 dB with the column layout, seeds 0-4, paired with the row-layout runs. The decision rule was fixed before launch (`LOG.md`): the layout "explains" the level gap to the independent reproduction `papers/slim_qfl` if the paired gain is at least 75 % of that gap (0.088 / 0.087) and its CI excludes 0.
""")

code(r"""
layout_sweep = load_summary("e1_column_layout")
print(f"e1_column_layout: {layout_sweep['verdict']}, {layout_sweep['successful_runs']}/{layout_sweep['expected_runs']} runs\n")
SLIM_QFL_UNTUNED = {"slimqfl": 0.691, "vanilla_qfl": 0.684}
for m in ("slimqfl", "vanilla_qfl"):
    column = per_seed("e1_column_layout", CONFIG[m], **{"channel.noise_power_db": -40.0, "model.encoder_layout": "column"})
    row = e1[(m, -40.0)]
    g = paired_comparison(column, row)
    target = SLIM_QFL_UNTUNED[m] - np.mean(list(row.values()))
    print(f"{NAMES[m]:12s} row {100*np.mean(list(row.values())):5.1f} %  column {100*np.mean(list(column.values())):5.1f} +- {100*np.std(list(column.values()), ddof=1):.1f} %  "
          f"gain {100*g['mean_difference']:+.1f} pp [{100*g['ci95_low']:+.1f}, {100*g['ci95_high']:+.1f}] {g['positive_seeds']}/5, "
          f"{g['mean_difference']/target:.2f} of the gap to slim_qfl ({100*SLIM_QFL_UNTUNED[m]:.1f} %); paper ~{PAPER_FIG6[m][0]} %")
""")

md(r"""
**Observation.** With torchquantum's column layout, SlimQFL reaches 71.3 % and Vanilla QFL 69.5 % at −40 dB: gains of +10.9 and +9.8 pp, 5/5 seeds each. That is the level of `papers/slim_qfl` (69.1 / 68.4 %) and within about 4-6 pp of the paper's digitised ~75 %.

**Inference.** By the predeclared rule, the layout **explains** the level gap. The transposed encoder, not underfitting of the circuit as such, caused most of our ~15 pp shortfall at −40 dB. The earlier gap diagnosis (encoder scale, G1) found a smaller, separate effect.

**Remaining uncertainty.** A level shift that lifts both methods equally says nothing about the relative claims, so we reran them below.

**Claim impact.** The paper's absolute accuracy level is largely recovered (level gap explained).

#### Do the claim verdicts change under the column layout?

A second predeclared check (`LOG.md`, "Column-layout verdict check") reran, with the column layout, the channel sweep at −30/−20 dB, SlimQFL-Pole, the per-group and severe-outage cells, the ideal-channel controls, a fresh learning-rate tuning on the validation split, and the tuned comparison: 132 runs in 7 sweeps. The classical models never touch the encoder, so their stored runs are reused. The **same rules** as §§7-9 were applied by `utils/compare_column_layout.py`, which writes `results/column_layout_verdicts.{json,md}`. Its row-layout column reproduces every verdict above, which checks the script.
""")

code(r"""
verdicts = json.loads((RESULTS / "column_layout_verdicts.json").read_text())
def fmt(c):
    return f"{100*c['mean_difference']:+5.1f} pp [{100*c['ci95_low']:+5.1f}, {100*c['ci95_high']:+5.1f}] {c['positive_seeds']}/5 {c['class']}"
rows = [("SlimQFL - Vanilla, -20 dB, lr 0.01", lambda r: r["slimqfl_minus_vanilla_lr001"]["-20.0"])]
rows += [(f"SlimQFL - Vanilla, -20 dB, {cell}", (lambda cell: lambda r: r["threshold_aggregation_cells"][cell])(cell))
         for cell in verdicts["row"]["threshold_aggregation_cells"] if cell != "u8 Algorithm 2"]
rows += [("quantum - classical margin, lr 0.01", lambda r: r["mechanism"]["lr 0.01"]["quantum_minus_classical"]),
         ("tuned SlimQFL - logistic, -40 dB", lambda r: r["c3_tuned"]["slimqfl - logistic_fl @ -40 dB"]),
         ("tuned SlimQFL - MLP, -40 dB", lambda r: r["c3_tuned"]["slimqfl - classical_fl @ -40 dB"]),
         ("ideal: SlimQFL - Vanilla", lambda r: r["c5_ideal"]["vanilla_qfl"])]
print(f"{'comparison':38s} {'row layout':42s} column layout")
for label, get in rows:
    print(f"{label:38s} {fmt(get(verdicts['row'])):42s} {fmt(get(verdicts['column']))}")
print(f"\ntuned lr: row {verdicts['row']['tuned_lr']}, column {verdicts['column']['tuned_lr']}")
print(f"\n{'claim':6s} {'row':12s} {'column':12s} changed")
for claim, outcome in verdicts["row"]["outcomes"].items():
    col = verdicts["column"]["outcomes"][claim]
    print(f"{claim:6s} {outcome:12s} {col:12s} {'yes' if col != outcome else 'no'}")
assert verdicts["changed_claims"] == ["C1"]
""")

md(r"""
**Observation.** Every QSNN gains 10-11 pp, but every SlimQFL − Vanilla QFL cell at u_whole 8 is still a tie. The only positive cell under the row layout (u_whole 9, per-group, +6.8 pp) is +3.1 pp with a CI from −6.3 to +12.5 under the column layout. Tuned, Vanilla QFL (lr 0.1) averages 73.1 % at −40 dB against SlimQFL's 71.9 %. The tuned logistic regression stays 14-16 pp ahead, in 5/5 seeds.

**Inference.** The encoder layout explains the *level* but not the *ranking*. With the layout the authors' library uses, no cell shows SlimQFL ahead, so C1 moves from unresolved to unsupported. C2-C5 keep their outcome classes.

**Remaining uncertainty.** The MerLin runs (§11), the Fig. 7 sweeps and Medical MNIST were not rerun with the column layout. The tuned MLP comparison becomes inconclusive (wide CI, from the MLP's collapsed seed 1); the logistic comparison is decisive.

**Claim impact.** C1 unresolved → **unsupported** (column layout). C2, C3, C5 unsupported and C4 supported under both layouts.
""")

md(r"""
## 8. Fair baseline comparison

The paper's **Classical FL** has "56 parameters" but no stated architecture. Like every method in the paper, it runs at the same **untuned** lr 0.01. A learning rate shared across model families can favour one family. We therefore gave **every family the same tuning budget**:
- SGD lr ∈ {0.003, 0.01, 0.03, 0.1}, extended to 0.3 when 0.1 wins (predeclared);
- ideal channel, seeds 0-2;
- the lr is chosen on the **validation split** (never the test set), by the mean of rounds 191-200, with tie tolerance 0.005.

The selected lr values were then rerun on E1 at −40 and −20 dB with seeds 0-4 (sweep `p5_tuned_e1`). The protocol was frozen in `LOG.md` before any of these runs.

**Fairness, dimension by dimension.** "Matched" is used only where a dimension really is matched.

| Dimension | QSNN (SlimQFL / Vanilla QFL) | MLP 16-3-4 / logistic regression | Status |
|---|---|---|---|
| Information and inputs | same 16 pixels, same 4 classes | same | matched |
| Parameter count | 40 / 36 | 67 / 68 | **not matched**: about 1.7× more for the classical models; no linear model on 16 inputs and 4 classes has fewer than 68 |
| Training data | 10 devices × 64 images, same per seed | same | matched |
| Optimization steps | 200 rounds × L 10 passes × 2 batches (SlimQFL: two phases) | 200 × 10 × 2 | matched per phase; SlimQFL takes 2× the steps (a control in Section 9) |
| Tuning budget | 4-5 lr values × 3 seeds on validation | same | matched |
| Compute and wall time | 18-23 s per run (state-vector simulator) | 4-5 s per run | not matched; reported, not used in claims |
| Evaluation protocol | same test set, metric, checkpoint and channel draws | same | matched |
""")

code(r"""
def tuning_table(sweep_ids):
    rows = []
    for sweep_id in sweep_ids:
        for row in load_summary(sweep_id)["rows"]:
            rows.append((row["candidate"]["training.lr"], row["metric_mean"], row["metric_std"], f"{row['successful_runs']}/{row['expected_runs']}"))
    return sorted(rows)

FAMILIES = {"SlimQFL": ["tune_slimqfl"], "Vanilla QFL": ["tune_vanilla_qfl"],
            "MLP 16-3-4": ["tune_classical_fl", "tune_classical_fl_lr03"], "Logistic": ["tune_logistic_fl", "tune_logistic_fl_lr03"]}
fair = json.loads((RESULTS / "fair_comparison.json").read_text())
print("Validation accuracy (%) by learning rate, mean +- std over seeds 0-2 (ideal channel)")
for family, sweeps in FAMILIES.items():
    print(f"  {family:12s}" + "".join(f"  lr {lr:<5g} {100*m:5.1f} +- {100*s:4.1f}" for lr, m, s, _ in tuning_table(sweeps)))
print("\nSelected (rule: best mean; ties within 0.005 -> lr 0.01, then the smaller lr):", fair["selected_lr"])
""")

code(r"""
TUNED_CONFIG = {"slimqfl": ("e1_slimqfl_original", 0.03), "vanilla_qfl": ("e1_vanilla_qfl_original", 0.03),
                "slimqfl_pole": ("e1_slimqfl_pole_original", 0.03), "classical_fl": ("e1_classical_fl_classical", 0.3),
                "classical_slimfl": ("e1_classical_slimfl_classical", 0.3), "logistic_fl": ("e1_logistic_fl_classical", 0.3)}
tuned = {(m, n): per_seed("p5_tuned_e1", stem, **{"channel.noise_power_db": n, "training.lr": lr})
         for m, (stem, lr) in TUNED_CONFIG.items() for n in (-40.0, -20.0)}
p5 = load_summary("p5_tuned_e1")
print(f"p5_tuned_e1: {p5['verdict']}, {p5['successful_runs']}/{p5['expected_runs']} runs\n")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for axis, n in zip(axes, (-40.0, -20.0)):
    for i, m in enumerate(TUNED_CONFIG):
        tuned_values = 100 * np.array(list(tuned[(m, n)].values()))
        paper_lr_values = 100 * np.array(list(e1[(m, n)].values()))
        axis.scatter(np.full(5, i - 0.15), paper_lr_values, s=18, facecolors="white", edgecolors=COLORS[m])
        axis.scatter(np.full(5, i + 0.15), tuned_values, s=18, color=COLORS[m])
        axis.plot([i - 0.25, -0.05 + i], [paper_lr_values.mean()] * 2, color=COLORS[m])
        axis.plot([i + 0.05, i + 0.25], [tuned_values.mean()] * 2, color=COLORS[m], lw=2)
    axis.set_xticks(range(len(TUNED_CONFIG)), ["SlimQFL", "Vanilla\nQFL", "SlimQFL-\nPole", "MLP\n16-3-4", "Classical\nSlimFL", "Logistic\nregression"], fontsize=7.5)
    axis.set_title(f"{int(n)} dB: open = paper lr 0.01, filled = tuned lr (each dot one seed)", fontsize=8.5)
    axis.axhline(25, color="#bbbbbb", ls=":")
    axis.grid(True, axis="y", color="#eeeeee")
axes[0].set_ylabel("test accuracy (%), last-10-round mean")
plt.tight_layout()
plt.show()

print(f"{'paired comparison (tuned, pp)':42s} {'-40 dB':>34s} {'-20 dB':>34s}")
for a, b in (("slimqfl", "vanilla_qfl"), ("slimqfl", "classical_fl"), ("slimqfl", "logistic_fl"), ("vanilla_qfl", "logistic_fl"), ("slimqfl", "slimqfl_pole")):
    cells = []
    for n in (-40.0, -20.0):
        g = paired_comparison(tuned[(a, n)], tuned[(b, n)])
        cells.append(f"{100*g['mean_difference']:+6.1f} [{100*g['ci95_low']:+6.1f}, {100*g['ci95_high']:+6.1f}] {g['positive_seeds']}/5")
    print(f"{NAMES[a] + ' - ' + NAMES[b]:42s} {cells[0]:>34s} {cells[1]:>34s}")
""")

md(r"""
**Observation.**
- **Tuning effect.** It lifts the QSNNs by 1-2 pp (to about 61 %), the MLP from 59 to 82 % and logistic regression from 82 to 87 %.
- **Selected learning rates.** The classical families picked the largest lr in the grid (0.3), so they may still be slightly under-tuned.
- **Tuned comparisons:**
  - SlimQFL − tuned MLP: −20.2 pp [−35.6, −4.8];
  - SlimQFL − tuned logistic regression: −25.4 pp [−26.6, −24.1], 0/5 seeds in SlimQFL's favour.
- **The MLP is unstable.** Seed 1 trains poorly (dead ReLU units), which inflates its spread.

**Inference.** W4 holds: **C3 is contradicted** under equal tuning. The paper's Classical FL (47 %) is consistent with an untuned classical model: our MLP at lr 0.01 scores 59 %.

**Remaining uncertainty.**
- The parameter counts are not matched (40 vs 67-68).
- The classical tuning stopped at the grid edge, which can only *understate* the classical models.

**Claim impact.** C3 contradicted; C2 contradicted, since SlimQFL is not best in any condition.
""")

md(r"""
## 9. Controls and ablations

The paper's own explanation is that SlimQFL wins because its poles still arrive. Four controls separate that explanation from credible alternatives:

| Control | Alternative explanation it tests | Sweep |
|---|---|---|
| (a) Classical SlimFL: the MLP's output layer sent alone at the small threshold, the hidden layer at u_whole | Is the robustness a property of *two-message transmission*, not of the quantum model? (W3) | `e1_main`, `p5_tuned_e1` |
| (b) Thresholds u_whole ∈ {6, 8, 9, 9.5, 10} and aggregation by Algorithm 2 or Eq. 18 | Does the C1 sign depend on unstated settings? (W2) | `s1_sensitivity`, `s2_severe_outage` |
| (c) Ideal channel: SlimQFL vs Vanilla QFL, Vanilla QFL with 2L passes (same SGD steps) and SlimQFL with joint pole+angle training | Does pole-then-angle training itself add accuracy? (W5, C5) | `a1_ideal` |
| (d) Standardised-pixel encoding | Does the encoder scale explain the level gap, or change any verdict? | `e1_std_encoding` |
""")

code(r"""
def drop(values_by_n, m):
    return {s: values_by_n[(m, -20.0)][s] - values_by_n[(m, -40.0)][s] for s in range(5)}

for label, values in (("paper lr 0.01", e1), ("tuned lr", tuned)):
    quantum = {s: drop(values, "slimqfl")[s] - drop(values, "vanilla_qfl")[s] for s in range(5)}
    classical = {s: drop(values, "classical_slimfl")[s] - drop(values, "classical_fl")[s] for s in range(5)}
    gq, gd = paired_comparison(quantum, dict.fromkeys(range(5), 0.0)), paired_comparison(quantum, classical)
    print(f"(a) {label:13s} robustness margin of quantum slimming (SlimQFL vs Vanilla drop): {100*gq['mean_difference']:+.1f} pp "
          f"[{100*gq['ci95_low']:+.1f}, {100*gq['ci95_high']:+.1f}];  quantum - classical slimming margin: "
          f"{100*gd['mean_difference']:+.1f} pp [{100*gd['ci95_low']:+.1f}, {100*gd['ci95_high']:+.1f}]")

print("\n(b) SlimQFL - Vanilla QFL at -20 dB under different thresholds / aggregation (pp, 95 % CI, seeds > 0):")
vanilla8 = e1[("vanilla_qfl", -20.0)]
rows = [("u_whole 8, Algorithm 2 (primary)", e1[("slimqfl", -20.0)], vanilla8),
        ("u_whole 8, per-group (Eq. 18)", per_seed("s1_sensitivity", "e1_slimqfl_original", **{"channel.noise_power_db": -20.0, "federated.aggregation": "per_group"}), vanilla8)]
for u in (6.0, 10.0):
    rows.append((f"u_whole {u:g}, Algorithm 2", per_seed("s1_sensitivity", "e1_slimqfl_original", **{"channel.noise_power_db": -20.0, "channel.u_whole": u}),
                 per_seed("s1_sensitivity", "e1_vanilla_qfl_original", **{"channel.noise_power_db": -20.0, "channel.u_whole": u})))
for u in (9.0, 9.5, 10.0):
    van = per_seed("s2_severe_outage", "e1_vanilla_qfl_original", **{"channel.noise_power_db": -20.0, "channel.u_whole": u})
    rows.append((f"u_whole {u:g}, Algorithm 2", per_seed("s2_severe_outage", "e1_slimqfl_original", **{"channel.noise_power_db": -20.0, "channel.u_whole": u}), van))
    rows.append((f"u_whole {u:g}, per-group (Eq. 18)", per_seed("s2_severe_outage", "e1_slimqfl_original", **{"channel.noise_power_db": -20.0, "channel.u_whole": u, "federated.aggregation": "per_group"}), van))
for label, slim, van in rows:
    g = paired_comparison(slim, van)
    print(f"    {label:34s} SlimQFL {100*np.mean(list(slim.values())):5.1f}  Vanilla {100*np.mean(list(van.values())):5.1f}  "
          f"gap {100*g['mean_difference']:+5.1f} [{100*g['ci95_low']:+5.1f}, {100*g['ci95_high']:+5.1f}]  {g['positive_seeds']}/5  t p={g['t_pvalue']:.3f}")
print(f"    reference: SlimQFL-Pole at -20 dB {100*np.mean(list(e1[('slimqfl_pole', -20.0)].values())):.1f} %; "
      f"angle-message outage at u 9 / 10: {outage_probability(9, -20):.3f} / {outage_probability(10, -20):.3f}")
""")

code(r"""
a1 = {m: per_seed("a1_ideal", f"a1_{m}_{'classical' if m.startswith(('classical', 'logistic')) else 'original'}")
      for m in ("slimqfl", "vanilla_qfl", "vanilla_qfl_2l", "slimqfl_joint")}
print("(c) ideal channel (every message received):")
for other in ("vanilla_qfl", "vanilla_qfl_2l", "slimqfl_joint"):
    g = paired_comparison(a1["slimqfl"], a1[other])
    print(f"    SlimQFL - {other:15s} {100*g['mean_difference']:+.1f} pp [{100*g['ci95_low']:+.1f}, {100*g['ci95_high']:+.1f}]  {g['positive_seeds']}/5")

print("\n(d) standardised-pixel encoding, -40 dB (mean %) and the SlimQFL - Vanilla QFL gap at -20 dB:")
std = {m: {n: per_seed("e1_std_encoding", CONFIG[m], **{"channel.noise_power_db": n, "dataset.feature_scaling": "mnist_standardise"}) for n in (-40.0, -20.0)}
       for m in ("slimqfl", "vanilla_qfl", "logistic_fl")}
for m in std:
    print(f"    {NAMES[m]:24s} unit {100*np.mean(list(e1[(m, -40.0)].values())):5.1f} -> standardised {100*np.mean(list(std[m][-40.0].values())):5.1f}")
g = paired_comparison(std["slimqfl"][-20.0], std["vanilla_qfl"][-20.0])
print(f"    SlimQFL - Vanilla QFL @ -20 dB (standardised): {100*g['mean_difference']:+.1f} pp [{100*g['ci95_low']:+.1f}, {100*g['ci95_high']:+.1f}]")
""")

md(r"""
**Observation.**
- **(a) Classical slimming.** It gains at least as much robustness as quantum slimming: −4.1 pp [−8.5, +0.2] at lr 0.01 and +0.2 pp [−2.5, +2.8] tuned.
- **(b) Thresholds and aggregation.**
  - Under Algorithm 2, the SlimQFL − Vanilla QFL gap stays within 1.5 pp with a CI containing 0 at every threshold.
  - With per-group aggregation, a positive gap (+7-8 pp, 4-5/5 seeds) appears only once u_whole ≥ 9; its t-test is significant at u 9 only (p = 0.034). There, fewer than about 6 % of rounds receive any angle message, and **SlimQFL's accuracy falls towards the SlimQFL-Pole level** (33.6 %, equal to SlimQFL-Pole, at u 10).
- **(c) Ideal channel.** Pole-then-angle training ties angle-only training, the 2L-step control and joint training.
- **(d) Encoding.** Standardised pixels add about 5.5 pp to both QSNNs and change no verdict.

**Inference.**
- W2 and W3 both hold.
- The paper's C1 pattern can be produced, but only in a regime where SlimQFL *is* SlimQFL-Pole. Even then, the margin belongs to the transmission scheme, since a classical model gains the same.
- W5 holds: C5 is not reproduced.

**Remaining uncertainty.** The severe-outage cell was not re-run with tuned learning rates. We do not know which thresholds the authors used.

**Claim impact.** With our row layout, C1 is **unresolved** by the predeclared rule: the sign depends on settings the paper does not give. With torchquantum's column layout the severe-outage, per-group cell is inconclusive and C1 is **unsupported** (§7b). C5 is not supported under both layouts.
""")

md(r"""
## 10. Robustness and uncertainty

**Scaling trends (Fig. 7)** and **Medical MNIST (Tables 4-6)**, all with 5 seeds. Each dot below is one seed.
""")

code(r"""
FIG7 = {"federated.num_devices": ("e2_slimqfl_original", (2, 5, 10, 20), (52, 63, 72, 82), "devices N"),
        "training.local_iterations": ("e3_slimqfl_original", (2, 5, 10, 20), (47, 42, 55, 72), "local iterations L"),
        "training.batch_size": ("e4_slimqfl_original", (4, 8, 16, 32), (72, 80, 63, 75), "batch size B")}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), sharey=True)
for axis, (path, (stem, values, paper, label)) in zip(axes, FIG7.items()):
    means = []
    for v in values:
        seeds = per_seed("fig7_scaling", stem, **{path: v})
        axis.scatter([v] * 5, [100 * x for x in seeds.values()], s=10, color=COLORS["slimqfl"], alpha=0.5)
        means.append(100 * np.mean(list(seeds.values())))
    axis.plot(values, means, "-o", color=COLORS["slimqfl"], label="ours (mean, dots = seeds)")
    axis.plot(values, paper, "x--", color="black", label="paper (digitised)")
    axis.set_xscale("log", base=2)
    axis.set_xticks(values, [str(v) for v in values])
    axis.set_xlabel(label)
    axis.grid(True, color="#eeeeee")
    axis.set_title(f"SlimQFL at -20 dB vs {label}", fontsize=9)
axes[0].set_ylabel("test accuracy (%)")
axes[0].legend(fontsize=7, frameon=False)
plt.tight_layout()
plt.show()

e5 = json.loads((RESULTS / "results_summary.json").read_text())["e5"]
print("Medical MNIST (AbdomenCT vs HeadCT), mean +- std over 5 seeds, %:   paper Tables 4-6 at -40/-30/-20 dB")
paper_e5 = {"slimqfl": "97.1/97.2/97.1", "vanilla_qfl": "97.1/97.1/97.0", "classical_fl": "99.98/99.97/99.97", "slimqfl_pole": "96.0/96.3/87.0"}
for m in ("slimqfl", "vanilla_qfl", "classical_fl", "slimqfl_pole"):
    print(f"  {NAMES[m]:28s}" + "  ".join(f"{100*e5[m][str(n)]['mean']:6.2f} +- {100*e5[m][str(n)]['std']:4.2f}" for n in NOISE) + f"   paper {paper_e5[m]}")
""")

md(r"""
**Observation.**
- **Accuracy rises with N and L** (47 → 60 % in both). C6 and C7 trends are reproduced: our L curve is monotone, with no dip at L = 5 as in the paper.
- **Batch size moves accuracy by at most 2.4 pp** (slightly lower at B 32). The paper's B curve is non-monotone; neither shows a strong effect (C8).
- **Absolute levels sit up to about 22 pp below the paper's** (N 20: 60 vs 82 %). The paper's Fig. 7 panels also disagree with each other and with Fig. 6 at the shared setting.
- **Medical MNIST.** All methods except Pole reach about 100 %. Pole is lowest and seed-sensitive (91 ± 8.5 %), with no channel effect: pole outage is below 1 %.

**Inference.**
- The trends are robust to our inferred settings; the levels are not.
- The 4×4 Medical MNIST task is separable by mean brightness alone (99.95 % with one threshold, `LOG.md` G4), so it cannot discriminate between methods.

**Uncertainty.**
- Five seeds give wide CIs for the MLP (one collapsing seed).
- The Wilcoxon test cannot go below p = 0.0625, so the t-test p-values are the informative ones.
""")

md(r"""
## 11. Photonic assessment (MerLin adaptation)

**Status: `MERLIN_IMPLEMENTATION`.** This is an adaptation, not the paper's model. Scope: reduced-scope validation, simulated.

**Role to preserve.** A small *measurement-basis* group, trained first and sent alone on weak channels, next to a large processing group.

**Mapping M2** (`lib/models_merlin.py`):
- 8 modes, 4 photons, input |1,0,1,0,1,0,1,0⟩. Mode pair q plays qubit q.
- **Encoder:** pixel phases π·x between 50:50 beam splitters, pair-local.
- **Angle group (36 phases):** two brickwork Mach-Zehnder layers plus 8 output phases.
- **Pole group (4):** one trainable beam splitter `BS.Ry(θ_q)` per pair, just before detection.
- **Logits:** w(⟨n_2q⟩ − ⟨n_2q+1⟩).

**Known answer.** For a single photon in a pair, the beam splitter makes the measured n_0 − n_1 equal to cos θ Z − sin θ X, which is *exactly* Eq. 14. Checked below.
""")

code(r"""
import perceval as pcvl  # noqa: E402
from lib.models_merlin import PhotonicQSNN  # noqa: E402

generator = torch.Generator().manual_seed(3)
for theta in (0.0, 0.4, math.pi / 2, 2.9):
    unitary = torch.tensor(pcvl.BS.Ry(theta=theta).compute_unitary(), dtype=torch.complex128)
    state = torch.randn(2, generator=generator, dtype=torch.complex128)
    state = state / state.norm()
    rotated = unitary @ state
    measured = float(rotated[0].abs() ** 2 - rotated[1].abs() ** 2)
    expected = math.cos(theta) * float(state[0].abs() ** 2 - state[1].abs() ** 2) - math.sin(theta) * float(2 * (state[0].conj() * state[1]).real)
    assert abs(measured - expected) < 1e-12
print("BS.Ry(theta) readout = cos(theta) Z - sin(theta) X for one photon  -> OK")

photonic = PhotonicQSNN(4, 1.6, math.pi, torch.float32)
print("computation space:", photonic.computation_space, "| Fock states:", photonic.pair_difference.shape[0], "| groups:", photonic.group_shapes())
init = photonic.init_parameters(torch.Generator().manual_seed(11), model_cfg)
probe = {name: value.unsqueeze(0) for name, value in init.items()}
amplitudes = photonic.amplitudes(probe, data.test_features[:500].unsqueeze(0))
probabilities = (amplitudes.abs() ** 2)[0]
keys = torch.tensor(photonic.layer.output_keys)
collision_free = probabilities[:, (keys <= 1).all(1)].sum(1).mean()
print(f"normalisation {float(probabilities.sum(1).mean()):.6f}; collision-free probability {float(collision_free):.3f} "
      f"-> threshold detectors would discard ~{100 * (1 - float(collision_free)):.0f} % of events, so photon-number-resolving detection is assumed")

started = time.time()
smoke = live_run("configs/e1_slimqfl_merlin.json", 0, "--noise-db", "-20", "--epochs", "10")
print(f"live MerLin smoke run (SlimQFL, -20 dB, seed 0, 10 rounds only; NOT evidence): "
      f"last-10 acc {smoke['last10_mean_test_accuracy']:.3f}, {time.time() - started:.0f} s")
""")

code(r"""
merlin_stem = {"slimqfl": "e1_slimqfl_merlin", "vanilla_qfl": "e1_vanilla_qfl_merlin", "slimqfl_pole": "e1_slimqfl_pole_merlin"}
merlin = {(m, n): per_seed("merlin_e1", stem, **{"channel.noise_power_db": n}) for m, stem in merlin_stem.items() for n in NOISE}
ms = load_summary("merlin_e1")
print(f"merlin_e1: {ms['verdict']}, {ms['successful_runs']}/{ms['expected_runs']} runs (60 x full 200 rounds, lr 0.01)\n")
print(f"{'method':16s}" + "".join(f"{'gate ' + str(int(n)):>14s}{'MerLin ' + str(int(n)):>16s}" for n in NOISE))
for m in merlin_stem:
    print(f"{NAMES[m]:16s}" + "".join(f"{100*np.mean(list(e1[(m, n)].values())):14.1f}{100*np.mean(list(merlin[(m, n)].values())):16.1f}" for n in NOISE))
values = [per_seed("merlin_e1", "e1_" + method + "_merlin", **{"channel.noise_power_db": -20.0, "channel.u_whole": 9.0, **extra})
          for method, extra in (("vanilla_qfl", {}), ("slimqfl", {}), ("slimqfl", {"federated.aggregation": "per_group"}))]
print()
for label, slim, van, gate in (("SlimQFL - Vanilla QFL @ -20 dB", merlin[("slimqfl", -20.0)], merlin[("vanilla_qfl", -20.0)], (e1[("slimqfl", -20.0)], e1[("vanilla_qfl", -20.0)])),
                               ("SlimQFL - SlimQFL-Pole @ -40 dB", merlin[("slimqfl", -40.0)], merlin[("slimqfl_pole", -40.0)], (e1[("slimqfl", -40.0)], e1[("slimqfl_pole", -40.0)])),
                               ("per-group SlimQFL - Vanilla @ u 9", values[2], values[0], None)):
    g = paired_comparison(slim, van)
    gate_text = ""
    if gate:
        gg = paired_comparison(*gate)
        gate_text = f"   (gate: {100*gg['mean_difference']:+.1f})"
    print(f"MerLin {label:36s} {100*g['mean_difference']:+5.1f} pp [{100*g['ci95_low']:+5.1f}, {100*g['ci95_high']:+5.1f}] {g['positive_seeds']}/5{gate_text}")
verdict = json.loads((RESULTS / "merlin_vs_gate.json").read_text())
print("\nPredeclared criteria: same verdict class on all 7 comparisons:", verdict["same_verdict_classes"],
      "| SlimQFL/Vanilla levels within 0.05 of gate:", verdict["levels_within_tolerance"])
display(Image(filename=str(RESULTS / "fig_merlin_vs_gate.png"), width=620))
""")

md(r"""
**Hardware-aware settings (every `merlin_e1` run).**

| Setting | Value |
|---|---|
| Computation space | FOCK, 330 states |
| Detectors | Ideal, lossless photon-number-resolving |
| Photons / modes | 4 / 8 |
| Postselection | None |
| Simulator | MerLin analytic CPU simulator (`merlinquantum` 0.4.2; the module reports 0.4.1), Perceval 1.3.1 |
| Shots | None: exact probabilities, exact autograd |
| Time | 87 s per run on average |
| Seeds | 0-4, paired with the gate model |

**Observation.**
- The photonic SlimQFL and Vanilla QFL track the gate model within the predeclared tolerance of 0.05 at every noise level; the largest gap is 3.1 pp (Vanilla QFL, −20 dB).
- The collision-free probability printed above (0.47, untrained parameters, test images) differs from the 0.41 recorded in Phase 4 for other parameters; both rule out threshold detection.
- All 7 predeclared comparisons keep their verdict class.
- Pole-only training is *stronger* photonically (44 vs 34 %), so the severe-outage per-group edge grows to +18 pp.

**Inference.**
- The mapping preserves the gate-model behaviour, which is the success criterion of the adaptation.
- The stronger pole group comes from the readout beam splitter acting on multi-photon pair states. That is a property of the readout, **not a photonic advantage**: the classical controls of Section 8 still lead by more than 20 pp.

**Remaining uncertainty.**
- The adaptation is ideal (no loss, perfect PNR detectors) and untuned (lr 0.01). Against the tuned systems of Section 8 it is only partly comparable.
- A1, S1, Fig. 7, Medical MNIST and the standardised encoding were not run photonically.
""")

md(r"""
## 12. Claim-level conclusion

**Five separate questions** (each answered by the cited section):

| Question | Answer | Evidence |
|---|---|---|
| Does the software execute? | Yes: 766 runs completed, and live replays reproduce the stored records exactly. | §4, §6 |
| Does the method solve the task? | Partly: about 60 % on 4-class 4×4 MNIST with our row-layout encoder, 71 % with torchquantum's column layout (chance is 25 %). | §7, §7b |
| Does the paper's metric reproduce? | Partly: at −40 dB, 71 % with the column layout vs the paper's ~75 % (60 % with our row layout). The channel costs 2 pp, against the paper's 23-33 pp. | §7, §7b |
| Does the paper's explanation survive controls? | No: a classical slimmable model gains the same robustness, and the gap appears only where SlimQFL equals SlimQFL-Pole. | §9 |
| Does the method beat a fair baseline? | No: tuned logistic regression wins by about 25 pp (row layout) or 14-16 pp (column layout). | §8, §7b |

**1. What reproduced**
- **C4:** pole-only training learns, above chance and below the full model (§7).
- **C6-C8:** the Fig. 7 trends in N, L and B (§10).
- **C9, qualitatively:** Medical MNIST is high for all methods, with Pole lowest (§10).
- **The mechanics:** the outage model and the Eq. 14 observable (§4).

**2. What did not reproduce**
- **C2**, SlimQFL best everywhere / +11.7 %: SlimQFL ties Vanilla QFL and trails tuned classical models by 20-25 pp with our row layout, and the tuned logistic regression by 14-16 pp with torchquantum's column layout (§7, §7b, §8).
- **C3**, QNN FL beats Classical FL at about equal parameters: contradicted under equal tuning (§8).
- **C5**, pole-then-angle beats angle-only training: a tie on the ideal channel (§9c).
- **The absolute accuracy levels** of Figs. 6-7 with our row-layout encoder (§7, §10). With torchquantum's column layout the −40 dB level comes within about 4-6 pp of the paper (§7b).

**3. What remains unresolved**
- **C1, channel robustness, with our row layout.** The sign depends on the unstated threshold and aggregation rule. The paper's pattern appears only under severe angle outage with Eq. 18 aggregation, where it equals pole-only training and a classical slimmable model gains the same margin (§9a-b). With torchquantum's column layout even that cell is inconclusive, so C1 is **unsupported** there (§7b).

**4. What was not attempted**
- Vanilla QFL and Classical FL in the L sweep.
- Tuned learning rates in the severe-outage cell.
- MerLin runs of A1, S1, Fig. 7, Medical MNIST and the standardised encoding.
- Hardware execution.
- The column-layout encoder in the MerLin runs, Fig. 7 sweeps and Medical MNIST (§7b covers the channel sweep, controls and tuned comparison).
- Any request to the authors for their unstated settings.

**5. Reproduction verdict.** **Partially reproduced, with the central claims not supported.**
- The trends and the pole-only mechanism reproduce.
- The headline robustness and accuracy claims do not survive a documented protocol, controls and a fair baseline.
- Reproducibility confidence: MEDIUM. Implementation confidence: MEDIUM. Failure classes: F3 (underspecification), F6 (baseline unfairness), F8 (divergence, resolved by the encoder-layout check, §7b).

**6. Photonic verdict.** A 4-photon, 8-mode MerLin adaptation, with trainable readout beam splitters as the pole group, **preserves** every gate-model verdict (§11). It shows no photonic or quantum advantage on any axis tested.

### Limitations
- **Inferred settings.** The thresholds, aggregation rule, encoder scale, initialisation, role of w and Classical FL architecture are all inferred. The material ones were varied (§9).
- **Paper values** are digitised by eye (±3 pp), from single curves without seeds.
- **Classical baselines:**
  - parameter counts are not matched (40 vs 67-68);
  - the classical tuning stopped at the grid edge (lr 0.3);
  - the MLP has one unstable seed.
- **Statistics.** Five seeds per setting; the exact Wilcoxon floor is p = 0.0625.
- **Scope.** All results are simulated. The MerLin adaptation is ideal, untuned and reduced in scope. The live MerLin run above is a 10-round smoke test, not evidence.
- **Medical MNIST** at 4×4 does not discriminate between methods.
""")

code(r"""
total_runs = 0
for summary_path in sorted(SWEEPS.glob("*_summary.json")):
    record = json.loads(summary_path.read_text())
    assert record["verdict"] == "COMPLETE SWEEP" and record["successful_runs"] == record["expected_runs"], summary_path.name
    total_runs += record["successful_runs"]
print(f"Evidence base: {len(list(SWEEPS.glob('*_summary.json')))} sweeps, all COMPLETE SWEEP, {total_runs} validated runs.")
print(f"Notebook executed end-to-end in {time.time() - NOTEBOOK_START:.0f} s on CPU; live run outputs in a temporary folder were discarded.")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.write(nb, paper_dir / "notebook.ipynb")
print("cells:", len(cells))
