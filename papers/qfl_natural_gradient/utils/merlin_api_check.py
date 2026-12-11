"""Minimal checks reported to the MerLin team (ACTION_REQUIRED_SEND_TO_MERLIN_TEAM.md).

1. Does ``torch.func.functional_call`` substitute ``QuantumLayer`` phases?
2. Does ``merlin.__version__`` match the installed distribution?
3. Which UNBUNCHED output sizes C(m, n) exist for small mode counts?

Usage: ``python utils/merlin_api_check.py``. Prints the observations only.
"""

import importlib.metadata as md
import math

import merlin as ml
import torch
from torch.func import functional_call, jacfwd

builder = ml.CircuitBuilder(n_modes=4)
builder.add_entangling_layer()
builder.add_angle_encoding(scale=3.14159)
builder.add_entangling_layer()
layer = ml.QuantumLayer(
    input_size=4,
    builder=builder,
    input_state=[1, 0, 1, 0],
    n_photons=2,
    measurement_strategy=ml.MeasurementStrategy.amplitudes(
        computation_space=ml.ComputationSpace.UNBUNCHED
    ),
    dtype=torch.float64,
)
print("merlin.__version__", ml.__version__, "| dist", md.version("merlinquantum"))
names = [n for n, _ in layer.named_parameters()]
print(
    "named_parameters:",
    names,
    "| type(layer.thetas):",
    type(layer.thetas).__name__,
    "| output_size:",
    layer.output_size,
)
x = torch.rand(3, 4, dtype=torch.float64)
name = names[0]
theta0 = dict(layer.named_parameters())[name].detach().clone()


def f(theta):
    return torch.view_as_real(functional_call(layer, {name: theta}, (x,)))


jac = jacfwd(f)(theta0)
print("functional_call Jacobian max |J|:", float(jac.abs().max()))
shifted = functional_call(layer, {name: theta0 + 0.5}, (x,))
print(
    "output changes when substituted param shifted by 0.5:",
    bool((shifted - layer(x)).abs().max() > 1e-9),
)
for k in (4, 6, 8):
    print(f"UNBUNCHED sizes for {k} modes:", [math.comb(k, n) for n in range(2, k - 1)])
