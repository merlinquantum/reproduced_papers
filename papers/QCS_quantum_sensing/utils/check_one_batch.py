"""Phase 2 one-batch check: build each listed config's train loader and assert batch shapes.

Usage (from the paper folder)::

    python utils/check_one_batch.py [--data-root PATH]
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch  # noqa: E402
from lib.data import build_dataloader, load_task  # noqa: E402

from runtime_lib.config import deep_update  # noqa: E402

# config name -> expected input dimension
EXPECTED_INPUT_DIM = {
    "defaults": 1,
    "fig2_single_qubit_qcs_original": 1,
    "fig3_logspirals_binary_qcs_original": 2,
    "fig3_logspirals_4class_qcs_original": 2,
}


def main() -> None:
    """Run the one-batch check and print one line per config."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    args = parser.parse_args()
    defaults = json.loads((PROJECT_DIR / "configs" / "defaults.json").read_text())
    for name, input_dim in EXPECTED_INPUT_DIM.items():
        cfg = copy.deepcopy(defaults)
        if name != "defaults":
            overlay = json.loads((PROJECT_DIR / "configs" / f"{name}.json").read_text())
            cfg = deep_update(cfg, overlay)
        cfg["data_root"] = args.data_root
        task, cache_path = load_task(cfg)
        inputs, labels = next(iter(build_dataloader(cfg, split="train", task=task)))
        batch_size = cfg["training"]["batch_size"]
        assert inputs.shape == (batch_size, input_dim), inputs.shape
        assert inputs.dtype == torch.float64
        assert labels.shape == (batch_size,) and labels.dtype == torch.long
        print(
            f"{name}: x {tuple(inputs.shape)} {inputs.dtype}, y {tuple(labels.shape)} {labels.dtype}, "
            f"classes={sorted(set(task.y_train.tolist()))}, "
            f"train/val/test={task.y_train.size}/{task.y_val.size}/{task.y_test.size}, cache={cache_path.name}"
        )
    print("ONE_BATCH_CHECK PASS")


if __name__ == "__main__":
    main()
