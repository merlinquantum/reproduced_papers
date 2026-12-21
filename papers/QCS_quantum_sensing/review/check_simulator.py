"""Independent validation of the qubit simulators in lib/qubit_sensors.py.

The reference circuits here are built from Pauli matrices with scipy.linalg.expm
and numpy.kron. They do not call any helper from lib/. Each check prints one line
with its maximum deviation.

Run from papers/QCS_quantum_sensing:
    ../../.venv/bin/python review/check_simulator.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import expm
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from lib.qubit_sensors import GeneralUnitaryQS, QSPSensor  # noqa: E402

I2 = np.eye(2, dtype=complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
HAD = expm(-1j * np.pi / 2 * (SZ + SX) / np.sqrt(2))  # paper Eq. (B2)


def on_qubit(gate, qubit, num_qubits):
    """Embed a 2x2 gate; qubit 0 is the most significant (leftmost) factor."""
    out = np.ones((1, 1), dtype=complex)
    for q in range(num_qubits):
        out = np.kron(out, gate if q == qubit else I2)
    return out


def reference_qsp(u, theta, zeta, num_qubits, input_dim, prep=None, ents=None):
    """Code-frame circuit written from the module docstring, gate by gate."""
    dim = 2**num_qubits
    psi = np.zeros(dim, dtype=complex)
    psi[0] = 1
    for q in range(num_qubits):
        psi = on_qubit(HAD, q, num_qubits) @ psi
    if prep is not None:
        psi = prep @ psi
    num_layers = zeta.shape[0]
    for layer in range(num_layers):
        for q in range(num_qubits):
            rz = expm(-1j * theta[layer, q] / 2 * SZ)
            sensing = expm(1j * (u[q % input_dim] + zeta[layer, q]) * SX)
            psi = on_qubit(sensing @ rz, q, num_qubits) @ psi
        if ents is not None:
            psi = ents[layer] @ psi
    for q in range(num_qubits):
        psi = on_qubit(expm(-1j * theta[-1, q] / 2 * SZ), q, num_qubits) @ psi
    if ents is not None:
        psi = ents[-1] @ psi
    for q in range(num_qubits):
        psi = on_qubit(HAD, q, num_qubits) @ psi
    return np.abs(psi) ** 2


def hermitian_unitary(coefficients):
    return expm(-1j * (coefficients + coefficients.conj().T) / 2)


def report(name, value, tol):
    status = "PASS" if value <= tol else "FAIL"
    print(f"{status} | {name} | max deviation {value:.3e} (tolerance {tol:g})")
    return value <= tol


def check_single_and_product(rng):
    ok = True
    for num_qubits, num_layers, input_dim in ((1, 7, 1), (2, 5, 2), (3, 3, 2)):
        model = QSPSensor(
            num_qubits, num_layers, 1, input_dim, 2, generator=rng
        ).double()
        u = rng.uniform(-1.5, 1.5, size=(20, input_dim))
        got = model.joint_probabilities(torch.tensor(u)).detach().numpy()
        theta, zeta = model.theta.detach().numpy(), model.zeta.detach().numpy()
        ref = np.array(
            [reference_qsp(row, theta, zeta, num_qubits, input_dim) for row in u]
        )
        ok &= report(
            f"product QSP M={num_qubits} L={num_layers} vs dense reference",
            np.abs(got - ref).max(),
            1e-12,
        )
    return ok


def check_entangled(rng):
    model = QSPSensor(
        2,
        4,
        1,
        2,
        2,
        generator=rng,
        entangling_gates=True,
        entangling_preparation=True,
        entangler_trainable=True,
    )
    u = rng.uniform(-1, 1, size=(15, 2))
    got = model.joint_probabilities(torch.tensor(u)).detach().numpy()
    theta, zeta = model.theta.detach().numpy(), model.zeta.detach().numpy()
    prep = hermitian_unitary(model.preparation_coefficients.detach().numpy()[0])
    ents = [hermitian_unitary(c) for c in model.entangler_coefficients.detach().numpy()]
    ref = np.array([reference_qsp(row, theta, zeta, 2, 2, prep, ents) for row in u])
    ok = report(
        "entangled QSP M=2 L=4 vs dense reference", np.abs(got - ref).max(), 1e-12
    )
    unitarity = max(np.abs(U @ U.conj().T - np.eye(4)).max() for U in ents + [prep])
    ok &= report("entangler unitarity", unitarity, 1e-12)
    ok &= report("normalization sum_k p_k = 1", np.abs(got.sum(1) - 1).max(), 1e-12)
    return ok


def check_general_qs(rng):
    ok = True
    for factor in (1.0, 2.0):
        model = GeneralUnitaryQS(2, 1, 2, 2, angle_factor=factor, generator=rng)
        with torch.no_grad():
            model.probe_generator += 0.3 * torch.randn(4, 4, dtype=torch.complex128)
            model.measurement_generator += 0.3 * torch.randn(
                4, 4, dtype=torch.complex128
            )
        u = rng.uniform(-1, 1, size=(10, 2))
        probe = hermitian_unitary(model.probe_generator.detach().numpy())
        meas = hermitian_unitary(model.measurement_generator.detach().numpy())
        phase = model.phase_offset.detach().numpy()
        ref = []
        for row in u:
            sensing = np.kron(
                expm(-1j * factor / 2 * (row[0] + phase[0]) * SZ),
                expm(-1j * factor / 2 * (row[1] + phase[1]) * SZ),
            )
            psi = meas @ sensing @ probe @ np.array([1, 0, 0, 0], dtype=complex)
            ref.append(np.abs(psi) ** 2)
        got = model.joint_probabilities(torch.tensor(u)).detach().numpy()
        ok &= report(
            f"general-unitary QS angle_factor={factor} vs dense reference",
            np.abs(got - np.array(ref)).max(),
            1e-12,
        )
    # Hadamard initialization: U = H(x)H exactly (up to global phase)
    model = GeneralUnitaryQS(2, 1, 2, 2, generator=rng)
    U = hermitian_unitary(model.probe_generator.detach().numpy())
    ok &= report(
        "probe generator initialised at H(x)H",
        np.abs(np.abs(U) - np.abs(np.kron(HAD, HAD))).max(),
        1e-12,
    )
    return ok


def check_analytic_cases(rng):
    ok = True
    u = np.linspace(-np.pi, np.pi, 41)[:, None]
    # zero trainable parameters, L = 1: |+> is an eigenstate of the x-sensing gate,
    # so the outcome is deterministic: P(0) = 1 for every u.
    model = QSPSensor(1, 1, 1, 1, 2, generator=rng)
    with torch.no_grad():
        model.theta.zero_()
        model.zeta.zero_()
    p = model.joint_probabilities(torch.tensor(u)).detach().numpy()
    ok &= report(
        "theta=zeta=0, L=1: P(0)=1 for all u", np.abs(p[:, 0] - 1).max(), 1e-12
    )
    # theta = pi/2 everywhere, zeta = 0, L layers: sensing angles add coherently
    # (no computation): P(0) = cos^2(L u + pi/4)... derived by hand below.
    for num_layers in (1, 3):
        model = QSPSensor(1, num_layers, 1, 1, 2, generator=rng)
        with torch.no_grad():
            model.theta.zero_()
            model.theta[0] = np.pi / 2
            model.theta[-1] = -np.pi / 2
            model.zeta.zero_()
        p0 = model.joint_probabilities(torch.tensor(u)).detach().numpy()[:, 0]
        # |+> --Rz(pi/2)--> |+i>; L rotations about x by -2u; Rz(-pi/2) back;
        # measure x: P(+) = cos^2(L u) (a long-interrogation Ramsey fringe).
        ok &= report(
            f"coherent accumulation L={num_layers}: P(0)=cos^2(L u)",
            np.abs(p0 - np.cos(num_layers * u[:, 0]) ** 2).max(),
            1e-12,
        )
    # Ramsey QS of Fig. 2 (zeta = -3 pi / 8): the paper's x_QS = cos^2(u - 3 pi/8)
    model = QSPSensor(
        1, 1, 1, 1, 2, trainable_quantum=False, ramsey_zeta=-3 * np.pi / 8
    )
    p0 = model.joint_probabilities(torch.tensor(u)).detach().numpy()[:, 0]
    ok &= report(
        "Ramsey zeta=-3pi/8: P(0) = cos^2(u - 3pi/8)",
        np.abs(p0 - np.cos(u[:, 0] - 3 * np.pi / 8) ** 2).max(),
        1e-12,
    )
    # periodicity: S(a + pi) = -S(a), so every probability has period pi in u
    model = QSPSensor(2, 6, 1, 2, 2, generator=rng, entangling_gates=True)
    x = torch.tensor(rng.uniform(-1, 1, size=(10, 2)))
    shift = torch.tensor([[np.pi, 0.0]], dtype=torch.float64)
    p1 = model.joint_probabilities(x).detach().numpy()
    p2 = model.joint_probabilities(x + shift).detach().numpy()
    half = model.joint_probabilities(x + shift / 2).detach().numpy()
    ok &= report("period pi in each input", np.abs(p1 - p2).max(), 1e-12)
    print(
        f"INFO | shift pi/2 changes probabilities by {np.abs(p1 - half).max():.3f} (must be > 0)"
    )
    return ok


def check_paper_frame_equivalence(rng):
    """Fit code-frame parameters to a random circuit written in the paper's frame.

    Paper (App. B1, Eqs. B1-B3, M = 1, no V): |0> -> H -> prod_l [R_l, U_sense] -> H,
    U_sense = exp(-i theta sz), R_l = exp(-i zeta_l sz) exp(-i phi_l/2 sx).
    If the code had the wrong factor of two in the sensing angle, or could not
    express the paper's family, the residual would stay O(0.1).
    """
    ok = True
    grid = np.linspace(0, np.pi / 4, 120)
    for num_layers in (2, 4):
        phi = rng.uniform(0, 2 * np.pi, num_layers)
        zp = rng.uniform(0, 2 * np.pi, num_layers)

        def paper_p0(theta_value):
            psi = HAD @ np.array([1, 0], dtype=complex)
            for layer in range(num_layers):  # noqa: B023 (closure is called within the same iteration)
                R = expm(-1j * zp[layer] * SZ) @ expm(-1j * phi[layer] / 2 * SX)  # noqa: B023 (closure is called within the same iteration)
                psi = expm(-1j * theta_value * SZ) @ R @ psi
            psi = HAD @ psi
            return np.abs(psi[0]) ** 2

        target = np.array([paper_p0(t) for t in grid])

        def code_p0(params, angles):
            # vectorized code-frame single qubit with closed-form rotations
            theta, zeta = params[: num_layers + 1], params[num_layers + 1 :]  # noqa: B023 (closure is called within the same iteration)
            psi = np.tile(HAD @ np.array([1, 0], dtype=complex), (angles.size, 1))
            for layer in range(num_layers):  # noqa: B023 (closure is called within the same iteration)
                rz = np.array(
                    [np.exp(-0.5j * theta[layer]), np.exp(0.5j * theta[layer])]
                )
                psi = psi * rz
                a = angles + zeta[layer]
                c, s_ = np.cos(a), np.sin(a)
                psi = np.stack(
                    [
                        c * psi[:, 0] + 1j * s_ * psi[:, 1],
                        1j * s_ * psi[:, 0] + c * psi[:, 1],
                    ],
                    1,
                )
            psi = psi * np.array([np.exp(-0.5j * theta[-1]), np.exp(0.5j * theta[-1])])
            psi = psi @ HAD.T
            return np.abs(psi[:, 0]) ** 2

        for sign, factor in ((1, 1.0), (-1, 1.0), (1, 0.5)):
            best = np.inf
            for _ in range(30):
                x0 = rng.uniform(0, 2 * np.pi, 2 * num_layers + 1)
                for flip in (False, True):
                    goal = 1 - target if flip else target
                    fit = least_squares(
                        lambda prm, s=sign, f=factor, g=goal: (
                            code_p0(prm, s * f * grid) - g
                        ),
                        x0,
                    )
                    best = min(best, np.abs(fit.fun).max())
                if best < 1e-9:
                    break
            label = (
                f"paper-frame L={num_layers} fitted with u = {sign:+d}*{factor}*theta"
            )
            if factor == 1.0:
                ok &= report(label, best, 1e-7)
            else:
                print(
                    f"INFO | {label} (wrong factor of 2, must fail): residual {best:.3e}"
                )
    return ok


def check_gradients(rng):
    """Autograd vs central finite differences of a random linear functional of p."""
    ok = True
    model = QSPSensor(
        2,
        3,
        1,
        2,
        2,
        generator=rng,
        entangling_gates=True,
        entangling_preparation=True,
        entangler_trainable=True,
    )
    qs = GeneralUnitaryQS(2, 1, 2, 2, generator=rng)
    with torch.no_grad():
        qs.probe_generator += 0.4 * torch.randn(4, 4, dtype=torch.complex128)
    for name, module in (("entangled QSP", model), ("general-unitary QS", qs)):
        u = torch.tensor(rng.uniform(-1, 1, size=(6, 2)))
        weights = torch.tensor(rng.normal(size=(6, 4)))

        def objective():
            return (module.joint_probabilities(u) * weights).sum()  # noqa: B023 (closure is called within the same iteration)

        worst = 0.0
        for pname, param in module.named_parameters():
            if pname.startswith("post_processor"):
                continue
            module.zero_grad()
            objective().backward()
            analytic = param.grad.detach().clone()
            flat = param.data.view(-1)
            grad_flat = analytic.view(-1)
            for idx in rng.choice(
                flat.numel(), size=min(6, flat.numel()), replace=False
            ):
                for part, delta in ((1.0, 1e-6), (1j, 1e-6)):
                    if part == 1j and not torch.is_complex(flat):
                        continue
                    original = flat[idx].clone()
                    flat[idx] = original + part * delta
                    plus = objective().item()
                    flat[idx] = original - part * delta
                    minus = objective().item()
                    flat[idx] = original
                    fd = (plus - minus) / (2 * delta)
                    # PyTorch's complex gradient convention: dL/dRe + i dL/dIm = conj(grad)
                    ad = (
                        grad_flat[idx].real.item()
                        if part == 1.0
                        else grad_flat[idx].imag.item()
                    )
                    worst = max(worst, abs(fd - ad) / max(1.0, abs(fd)))
        ok &= report(f"{name}: autograd vs finite differences", worst, 1e-6)
    return ok


def main():
    rng = np.random.default_rng(20261209)
    torch.manual_seed(0)
    results = [
        check_single_and_product(rng),
        check_entangled(rng),
        check_general_qs(rng),
        check_analytic_cases(rng),
        check_paper_frame_equivalence(rng),
        check_gradients(rng),
    ]
    print("ALL PASS" if all(results) else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()
