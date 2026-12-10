"""Accuracy ceiling of the stride-(1,2) model class and preprocessing sensitivity.

Usage (from the paper folder)::

    python utils/diagnose_stride12_ceiling.py

At M = 4, N = 2, s = 1, N' = 2, s' = 2 the pooled map has one entry
(M'' = floor((3 - 2) / 2) + 1 = 1), so the bias-free FC layer decides by the
sign of a single scalar ``r_bar = sum_ij w_ij S_ij(x)``, where ``S_ij`` is
the sum of the pixels seen by kernel tap (i, j) over the pooled window. The
best classifier in that model class is the best bias-free linear separator on
the four features ``S_ij``; a convex logistic fit on the training split
approximates it.

The script also fits logistic regression (with bias) on the 16 pixels under
both bilinear variants: area-weighted (``antialias=True``, the default) and
point-sampled (``antialias=False``, zero images dropped). This measures how
much the unspecified preprocessing moves the achievable accuracy.

Writes ``results/stride12_ceiling.json``.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
for import_root in (REPO_ROOT, PAPER_DIR):
    sys.path.insert(0, str(import_root))

from lib.data import load_split  # noqa: E402

from runtime_lib.dtypes import resolve_config_dtypes  # noqa: E402


def tap_sums(images: torch.Tensor) -> torch.Tensor:
    """``S_ij`` for the 2x2 kernel over the conv positions in the one pool window."""
    side = images.reshape(-1, 4, 4)
    return torch.stack(
        [side[:, i : i + 2, j : j + 2].sum((1, 2)) for i in range(2) for j in range(2)],
        dim=1,
    )


def fit_logistic(
    features: torch.Tensor, labels: torch.Tensor, intercept: bool
) -> torch.nn.Linear:
    """Unregularised binary logistic regression fitted to convergence with LBFGS."""
    model = torch.nn.Linear(features.shape[1], 1, bias=intercept).double()
    optimizer = torch.optim.LBFGS(
        model.parameters(), max_iter=2000, line_search_fn="strong_wolfe"
    )
    targets = labels.double().unsqueeze(1)

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            model(features), targets
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    return model


def accuracy(
    model: torch.nn.Linear, features: torch.Tensor, labels: torch.Tensor
) -> float:
    with torch.no_grad():
        return float(
            ((model(features).squeeze(1) > 0).long() == labels).double().mean()
        )


def main() -> int:
    torch.manual_seed(0)
    base = json.loads((PAPER_DIR / "configs" / "defaults.json").read_text())
    results = {}
    for antialias in (True, False):
        for pair in ([6, 9], [3, 6]):
            cfg = copy.deepcopy(base)
            cfg["dataset"].update(
                classes=pair, antialias=antialias, drop_zero_images=not antialias
            )
            cfg = resolve_config_dtypes(cfg)
            train_x, train_y = load_split(cfg, "train", 0)
            test_x, test_y = load_split(cfg, "test", 0)
            train_x, test_x = train_x.double(), test_x.double()
            ceiling = fit_logistic(tap_sums(train_x), train_y, intercept=False)
            pixels = fit_logistic(train_x.flatten(1), train_y, intercept=True)
            key = f"{pair[0]}-{pair[1]}_antialias={antialias}"
            results[key] = {
                "stride_1_2_ceiling_train": accuracy(
                    ceiling, tap_sums(train_x), train_y
                ),
                "stride_1_2_ceiling_test": accuracy(ceiling, tap_sums(test_x), test_y),
                "logistic_16_pixels_test": accuracy(pixels, test_x.flatten(1), test_y),
            }
            print(key, {k: round(v, 4) for k, v in results[key].items()})
    out_path = PAPER_DIR / "results" / "stride12_ceiling.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
