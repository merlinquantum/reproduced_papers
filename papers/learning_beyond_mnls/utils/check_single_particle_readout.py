"""Check that the Phase 4 readout <(2 n_0 - n)/n> reduces to single-photon interference.

Usage: ``python utils/check_single_particle_readout.py``

For any Fock input |s> and any linear-optical V, <n_j>_out = sum_i |V_ji|^2 s_i: the
mean photon number is linear in single-photon transition probabilities and carries
no multiphoton interference. With V(x) = U2 D(x) U1, D(x) = diag(e^{i w_k x}), the
model f(x) = (2 <n_0> - n)/n therefore
  * equals (2 sum_i s_i |V(x)_0i|^2 - n) / n,
  * contains only the frequencies |w_k - w_l| (single-photon differences), not the
    full Fock spectrum {lambda(s) - lambda(t)} used as the P11 feature map,
  * is bounded above by 2/n - 1 for one photon per input mode (<n_0> <= 1).
The script verifies all three against the permanent-based Fock reference for random
U1, U2 and writes ``results/single_particle_readout_check.json``. Pure NumPy, seconds.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import unitary_group

PAPER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER_DIR))
sys.path.insert(0, str(PAPER_DIR.parents[1]))

from lib import photonic_merlin as pm  # noqa: E402

CASES = [
    ("photon_number", 3, 4),
    ("photon_number", 4, 5),
    ("exponential", 2, 3),
    ("exponential", 2, 4),
    ("exponential", 3, 4),
    ("golomb", 2, 6),
]


def check_case(encoding: str, n: int, m: int, rng: np.random.Generator) -> dict:
    U1 = unitary_group.rvs(m, random_state=rng)
    U2 = unitary_group.rvs(m, random_state=rng)
    basis = pm.fock_basis(n, m)
    occupation = tuple(pm.input_state(n, m))
    psi_in = np.zeros(len(basis), dtype=complex)
    psi_in[basis.index(occupation)] = 1.0
    psi0 = pm.fock_unitary(U1, n) @ psi_in
    after = pm.fock_unitary(U2, n)
    eigenvalues = pm.encoding_eigenvalues(encoding, n, m)
    observable = pm.observable_diagonal(n, m, "mean_n0")
    width = pm.spectrum_width(encoding, n, m)
    weights = np.zeros(m)
    encoded = pm.encoding_weights(encoding, n, m)
    weights[: encoded.size] = encoded
    occupied = np.array(occupation)

    f_fock, f_single = [], []
    for x in pm.dft_grid(width):
        psi = after @ (np.exp(1j * eigenvalues * x) * psi0)
        f_fock.append(np.real(np.vdot(psi, observable * psi)))
        V = U2 @ np.diag(np.exp(1j * weights * x)) @ U1
        f_single.append((2 * np.sum(occupied * np.abs(V[0]) ** 2) - n) / n)
    f_fock, f_single = np.array(f_fock), np.array(f_single)
    frequencies, coefficients = pm.dft_coefficients(f_fock, width)
    present = {
        int(f) for f, c in zip(frequencies, coefficients) if f > 0 and abs(c) > 1e-12
    }
    single = {int(abs(a - b)) for a in weights for b in weights if a != b}
    fock = {int(abs(a - b)) for a in eigenvalues for b in eigenvalues if a != b}
    return {
        "encoding": encoding,
        "n_photons": n,
        "n_modes": m,
        "max_abs_fock_minus_single_particle": float(np.max(np.abs(f_fock - f_single))),
        "f_max_on_grid": float(f_fock.max()),
        "upper_bound_2_over_n_minus_1": 2 / n - 1,
        "positive_frequencies_present": len(present),
        "present_subset_of_single_photon_differences": present <= single,
        "single_photon_difference_frequencies": len(single),
        "fock_spectrum_frequencies_used_as_features": len(fock),
    }


def main() -> None:
    rng = np.random.default_rng(1)
    rows = [check_case(*case, rng) for case in CASES]
    out = PAPER_DIR / "results" / "single_particle_readout_check.json"
    out.write_text(json.dumps({"seed": 1, "cases": rows}, indent=2))
    for r in rows:
        print(
            f"{r['encoding']} ({r['n_photons']},{r['n_modes']}): "
            f"max|diff|={r['max_abs_fock_minus_single_particle']:.1e} "
            f"f_max={r['f_max_on_grid']:.3f} <= {r['upper_bound_2_over_n_minus_1']:.3f} "
            f"freqs {r['positive_frequencies_present']} of single "
            f"{r['single_photon_difference_frequencies']} "
            f"(Fock features {r['fock_spectrum_frequencies_used_as_features']}) "
            f"subset={r['present_subset_of_single_photon_differences']}"
        )
    print(out)


if __name__ == "__main__":
    main()
