"""Registry of federated methods: local training phases and uplink messages.

QSNN methods accept the gate model (``qsnn``) and its photonic MerLin
adaptation (``qsnn_photonic``, Phase 4); both expose groups ``pole`` and ``angle``.

``phases``: ordered parameter-group lists; each phase runs L passes over the
local data updating only its groups (Algorithm 1). ``messages``: group ->
message class ('whole' needs R >= u_whole, 'small' needs R >= u_small).
Groups absent from ``messages`` are neither trained nor sent and keep their
global initial value.

Paper methods (Sec. 5.1): ``slimqfl``, ``vanilla_qfl``, ``slimqfl_pole``,
``classical_fl``. Added controls (LOG.md Fair Baseline Plan): ``classical_slimfl``
(MLP head sent like the pole), ``vanilla_qfl_2l`` (same SGD-step count as
SlimQFL), ``slimqfl_joint`` (pole and angle updated together), and
``logistic_fl`` (logistic regression through the one-message pipeline).
"""

from __future__ import annotations

METHODS: dict[str, dict] = {
    "slimqfl": {
        "model_kinds": ("qsnn", "qsnn_photonic"),
        "phases": [["pole"], ["angle"]],
        "messages": {"pole": "small", "angle": "whole"},
    },
    "vanilla_qfl": {
        "model_kinds": ("qsnn", "qsnn_photonic"),
        "phases": [["angle"]],
        "messages": {"angle": "whole"},
    },
    "vanilla_qfl_2l": {
        "model_kinds": ("qsnn", "qsnn_photonic"),
        "phases": [["angle"], ["angle"]],
        "messages": {"angle": "whole"},
    },
    "slimqfl_pole": {
        "model_kinds": ("qsnn", "qsnn_photonic"),
        "phases": [["pole"]],
        "messages": {"pole": "small"},
    },
    "slimqfl_joint": {
        "model_kinds": ("qsnn", "qsnn_photonic"),
        "phases": [["pole", "angle"], ["pole", "angle"]],
        "messages": {"pole": "small", "angle": "whole"},
    },
    "classical_fl": {
        "model_kinds": ("mlp",),
        "phases": [["head", "body"]],
        "messages": {"head": "whole", "body": "whole"},
    },
    "classical_slimfl": {
        "model_kinds": ("mlp",),
        "phases": [["head"], ["body"]],
        "messages": {"head": "small", "body": "whole"},
    },
    "logistic_fl": {
        "model_kinds": ("logistic",),
        "phases": [["head"]],
        "messages": {"head": "whole"},
    },
}


def resolve_method(cfg: dict) -> dict:
    """Return the method spec named by ``cfg['federated']['method']``.

    Raises
    ------
    ValueError
        If the method is unknown or ``cfg['model']['kind']`` does not match it.
    """
    name = cfg["federated"]["method"]
    if name not in METHODS:
        raise ValueError(f"Unknown method {name!r}; known: {sorted(METHODS)}")
    spec = METHODS[name]
    if cfg["model"]["kind"] not in spec["model_kinds"]:
        raise ValueError(
            f"Method {name!r} needs a model kind in {spec['model_kinds']}, config has {cfg['model']['kind']!r}"
        )
    return {"name": name, **spec}
