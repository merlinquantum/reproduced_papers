"""CLI override callables referenced from ``cli.json``."""

from __future__ import annotations


def set_photon_number(cfg: dict, value: int, arg_def: dict) -> dict:
    """Set the photon number for every experiment section that uses it.

    ``--n-photons`` applies to unitary learning (``task.n_photons``) and to metric
    learning (``model.n_photons``, which also fixes the leading-ones input and the
    matched classical embedding dimension).
    """
    cfg["task"]["n_photons"] = int(value)
    cfg["model"]["n_photons"] = int(value)
    return cfg
