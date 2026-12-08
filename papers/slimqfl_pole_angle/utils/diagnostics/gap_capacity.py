"""Gap diagnostics (not evidence for the claims; recorded in LOG.md "Gap Diagnosis").

Usage (repository root)::

    .venv/bin/python papers/slimqfl_pole_angle/utils/diagnostics/gap_capacity.py \
        "$PWD/papers/slimqfl_pole_angle" {known|ceiling|ceiling_tq|fit} >> out.jsonl

1. Known-answer: centralised QSNN on MNIST {0, 1}.
2. Capacity ceiling: centralised QSNN on the 4-class task with Adam, 640 samples
   (the federated data volume) and 8000 samples.
3. Under/overfitting: train vs test accuracy of the E1 final global models.
"""

import json
import sys
from pathlib import Path

import torch

PAPER = Path(sys.argv[1]).resolve()
REPO = PAPER.parents[1]
sys.path[:0] = [str(PAPER), str(REPO)]
from lib.data import load_pool  # noqa: E402
from lib.models import build_model  # noqa: E402

torch.set_num_threads(1)
cfg = json.loads((PAPER / "configs/defaults.json").read_text())
cfg["data_root"] = str(REPO / "data")


def accuracy(model, params, x, y):
    with torch.no_grad():
        logits = model.logits(
            {k: v.unsqueeze(0) for k, v in params.items()}, x.unsqueeze(0)
        )[0]
    return float((logits.argmax(-1) == y).float().mean())


def centralised(classes, n_train, epochs, seed, lr=0.01, standardise=False):
    cfg["dataset"]["classes"] = classes
    tx, ty = load_pool(cfg, "train")
    sx, sy = load_pool(cfg, "test")
    if standardise:
        # torchquantum MNIST example: Normalize(0.1307, 0.3081), angle = value;
        # the encoder multiplies by pi, so pass value / pi.
        tx = (tx - 0.1307) / 0.3081 / 3.141592653589793
        sx = (sx - 0.1307) / 0.3081 / 3.141592653589793
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(tx), generator=g)[:n_train]
    x = torch.as_tensor(tx, dtype=torch.float32)[idx]
    y = torch.as_tensor(ty)[idx]
    xs = torch.as_tensor(sx, dtype=torch.float32)
    ys = torch.as_tensor(sy)
    model = build_model(cfg["model"], 16, len(classes), torch.float32)
    params = {
        k: v.clone().requires_grad_(True)
        for k, v in model.init_parameters(g, cfg["model"]).items()
    }
    opt = torch.optim.Adam(params.values(), lr=lr)
    for _epoch in range(epochs):
        perm = torch.randperm(len(x), generator=g)
        for start in range(0, len(x), 32):
            b = perm[start : start + 32]
            logits = model.logits(
                {k: v.unsqueeze(0) for k, v in params.items()}, x[b].unsqueeze(0)
            )[0]
            loss = torch.nn.functional.cross_entropy(logits, y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    p = {k: v.detach() for k, v in params.items()}
    return {
        "classes": classes,
        "n_train": n_train,
        "epochs": epochs,
        "seed": seed,
        "standardise": standardise,
        "train_acc": accuracy(model, p, x, y),
        "test_acc": accuracy(model, p, xs, ys),
    }


task = sys.argv[2]
if task == "known":
    for seed in (0, 1):
        print(json.dumps(centralised([0, 1], 640, 30, seed)), flush=True)
elif task == "ceiling":
    for n, ep in ((640, 100), (8000, 15)):
        for seed in (0, 1):
            print(json.dumps(centralised([0, 1, 2, 3], n, ep, seed)), flush=True)
elif task == "ceiling_tq":
    for seed in (0, 1):
        print(
            json.dumps(centralised([0, 1, 2, 3], 640, 100, seed, standardise=True)),
            flush=True,
        )
    for seed in (0, 1):
        print(
            json.dumps(centralised([0, 1], 640, 30, seed, standardise=True)), flush=True
        )
elif task == "fit":
    from lib.data import FederatedData

    sweep = PAPER / "outdir/sweeps/e1_main"
    status = json.loads((sweep / "sweep_status.json").read_text())
    cfg["dataset"]["classes"] = [0, 1, 2, 3]
    for run in status["runs"]:
        snap = json.loads((sweep / run["run_dir"] / "config_snapshot.json").read_text())
        if (
            snap["channel"]["noise_power_db"] != -40.0
            or snap["model"]["kind"] != "qsnn"
        ):
            continue
        params = torch.load(sweep / run["run_dir"] / "final_parameters.pt")
        data = FederatedData(cfg, run["seed"])
        model = build_model(snap["model"], 16, 4, torch.float32)
        x = data.device_features.reshape(-1, 16)
        y = data.device_labels.reshape(-1)
        print(
            json.dumps(
                {
                    "method": snap["federated"]["method"],
                    "seed": run["seed"],
                    "train_acc": accuracy(model, params, x, y),
                    "test_acc": accuracy(
                        model, params, data.test_features, data.test_labels
                    ),
                }
            ),
            flush=True,
        )
