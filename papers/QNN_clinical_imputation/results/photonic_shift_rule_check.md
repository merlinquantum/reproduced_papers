Photonic Butterfly, 8 modes, 4 photons, seed 0; exact simulation, no loss, no shot noise. Errors are the largest absolute difference to automatic differentiation.

| Readout | Input | Max exact gradient | Last-layer dependence on other pairs | Frequencies up to (step) | Circuits per gate | Single-gate error per layer | Simultaneous last-layer error |
|---|---|---:|---:|---|---:|---|---:|
| `number_resolving` | magic | 1.9e-16 | 8.3e-17 | 1 (1.0) | 2 | 2.5e-16, 3.5e-16, 1.9e-16 | 4.2e-16 |
| `number_resolving` | magic | 1.9e-16 | 8.3e-17 | 1 (0.5) | 4 | 2.8e-16, 3.6e-16, 3.0e-16 | 5.3e-16 |
| `number_resolving` | magic | 1.9e-16 | 8.3e-17 | 2 (1.0) | 4 | 6.3e-16, 6.4e-16, 6.4e-16 | 5.4e-16 |
| `number_resolving` | magic | 1.9e-16 | 8.3e-17 | 2 (0.5) | 8 | 1.8e-15, 1.9e-15, 1.9e-15 | 1.8e-15 |
| `number_resolving` | magic | 1.9e-16 | 8.3e-17 | 3 (1.0) | 6 | 2.1e-15, 2.0e-15, 2.1e-15 | 2.0e-15 |
| `number_resolving` | magic | 1.9e-16 | 8.3e-17 | 3 (0.5) | 12 | 4.6e-15, 4.3e-15, 4.5e-15 | 4.5e-15 |
| `number_resolving` | magic | 1.9e-16 | 8.3e-17 | 4 (1.0) | 8 | 3.6e-15, 3.8e-15, 4.0e-15 | 3.5e-15 |
| `number_resolving` | magic | 1.9e-16 | 8.3e-17 | 4 (0.5) | 16 | 4.2e-15, 4.3e-15, 4.7e-15 | 4.4e-15 |
| `number_resolving` | product | 4.9e-01 | 1.1e-16 | 1 (1.0) | 2 | 3.9e-16, 3.9e-16, 5.6e-16 | 3.9e-16 |
| `number_resolving` | product | 4.9e-01 | 1.1e-16 | 1 (0.5) | 4 | 5.6e-16, 5.6e-16, 5.6e-16 | 5.0e-16 |
| `number_resolving` | product | 4.9e-01 | 1.1e-16 | 2 (1.0) | 4 | 1.0e-15, 6.7e-16, 6.7e-16 | 7.8e-16 |
| `number_resolving` | product | 4.9e-01 | 1.1e-16 | 2 (0.5) | 8 | 3.3e-15, 3.1e-15, 2.8e-15 | 2.9e-15 |
| `number_resolving` | product | 4.9e-01 | 1.1e-16 | 3 (1.0) | 6 | 3.4e-15, 3.3e-15, 3.0e-15 | 3.0e-15 |
| `number_resolving` | product | 4.9e-01 | 1.1e-16 | 3 (0.5) | 12 | 7.4e-15, 7.3e-15, 7.1e-15 | 7.9e-15 |
| `number_resolving` | product | 4.9e-01 | 1.1e-16 | 4 (1.0) | 8 | 7.0e-15, 6.1e-15, 6.3e-15 | 6.1e-15 |
| `number_resolving` | product | 4.9e-01 | 1.1e-16 | 4 (0.5) | 16 | 7.2e-15, 6.9e-15, 7.1e-15 | 6.6e-15 |
| `click` | magic | 1.4e-01 | 5.6e-17 | 1 (1.0) | 2 | 1.3e-01, 6.1e-02, 8.8e-02 | 8.8e-02 |
| `click` | magic | 1.4e-01 | 5.6e-17 | 1 (0.5) | 4 | 1.3e-01, 6.1e-02, 8.8e-02 | 8.8e-02 |
| `click` | magic | 1.4e-01 | 5.6e-17 | 2 (1.0) | 4 | 5.1e-16, 5.8e-16, 1.2e-02 | 1.2e-02 |
| `click` | magic | 1.4e-01 | 5.6e-17 | 2 (0.5) | 8 | 1.6e-15, 1.7e-15, 1.2e-02 | 1.2e-02 |
| `click` | magic | 1.4e-01 | 5.6e-17 | 3 (1.0) | 6 | 1.8e-15, 1.8e-15, 2.0e-04 | 2.0e-04 |
| `click` | magic | 1.4e-01 | 5.6e-17 | 3 (0.5) | 12 | 4.1e-15, 4.2e-15, 2.0e-04 | 2.0e-04 |
| `click` | magic | 1.4e-01 | 5.6e-17 | 4 (1.0) | 8 | 3.4e-15, 3.6e-15, 3.7e-15 | 3.2e-15 |
| `click` | magic | 1.4e-01 | 5.6e-17 | 4 (0.5) | 16 | 4.2e-15, 4.0e-15, 4.2e-15 | 4.3e-15 |
| `click` | product | 4.4e-01 | 1.1e-16 | 1 (1.0) | 2 | 2.0e-01, 4.0e-02, 1.4e-01 | 1.4e-01 |
| `click` | product | 4.4e-01 | 1.1e-16 | 1 (0.5) | 4 | 2.0e-01, 4.0e-02, 1.4e-01 | 1.4e-01 |
| `click` | product | 4.4e-01 | 1.1e-16 | 2 (1.0) | 4 | 8.0e-16, 4.4e-16, 1.7e-02 | 1.7e-02 |
| `click` | product | 4.4e-01 | 1.1e-16 | 2 (0.5) | 8 | 2.2e-15, 2.1e-15, 1.7e-02 | 1.7e-02 |
| `click` | product | 4.4e-01 | 1.1e-16 | 3 (1.0) | 6 | 2.2e-15, 2.3e-15, 6.0e-04 | 6.0e-04 |
| `click` | product | 4.4e-01 | 1.1e-16 | 3 (0.5) | 12 | 5.6e-15, 4.8e-15, 6.0e-04 | 6.0e-04 |
| `click` | product | 4.4e-01 | 1.1e-16 | 4 (1.0) | 8 | 4.0e-15, 3.8e-15, 3.9e-15 | 4.2e-15 |
| `click` | product | 4.4e-01 | 1.1e-16 | 4 (0.5) | 16 | 4.6e-15, 4.7e-15, 4.6e-15 | 4.6e-15 |
| `postselected` | magic | 3.9e-01 | 2.5e-01 | 1 (1.0) | 2 | 4.1e-01, 7.7e-02, 2.5e-01 | 3.7e-01 |
| `postselected` | magic | 3.9e-01 | 2.5e-01 | 1 (0.5) | 4 | 4.1e-01, 7.8e-02, 2.5e-01 | 3.7e-01 |
| `postselected` | magic | 3.9e-01 | 2.5e-01 | 2 (1.0) | 4 | 3.5e-16, 2.4e-02, 3.7e-16 | 3.6e-01 |
| `postselected` | magic | 3.9e-01 | 2.5e-01 | 2 (0.5) | 8 | 6.7e-16, 3.5e-16, 5.0e-16 | 3.6e-01 |
| `postselected` | magic | 3.9e-01 | 2.5e-01 | 3 (1.0) | 6 | 6.8e-16, 3.1e-02, 5.6e-16 | 2.8e-01 |
| `postselected` | magic | 3.9e-01 | 2.5e-01 | 3 (0.5) | 12 | 8.6e-16, 7.9e-16, 1.2e-15 | 2.8e-01 |
| `postselected` | magic | 3.9e-01 | 2.5e-01 | 4 (1.0) | 8 | 1.1e-15, 3.9e-02, 1.0e-15 | 2.8e-01 |
| `postselected` | magic | 3.9e-01 | 2.5e-01 | 4 (0.5) | 16 | 1.0e-15, 1.1e-15, 1.1e-15 | 2.8e-01 |
| `postselected` | product | 4.8e-01 | 3.1e-01 | 1 (1.0) | 2 | 3.3e-01, 7.6e-02, 3.1e-01 | 2.5e-01 |
| `postselected` | product | 4.8e-01 | 3.1e-01 | 1 (0.5) | 4 | 3.3e-01, 7.2e-02, 3.1e-01 | 2.5e-01 |
| `postselected` | product | 4.8e-01 | 3.1e-01 | 2 (1.0) | 4 | 3.9e-16, 4.1e-02, 4.6e-16 | 3.9e-01 |
| `postselected` | product | 4.8e-01 | 3.1e-01 | 2 (0.5) | 8 | 7.2e-16, 1.2e-15, 6.9e-16 | 3.9e-01 |
| `postselected` | product | 4.8e-01 | 3.1e-01 | 3 (1.0) | 6 | 6.7e-16, 4.0e-02, 6.1e-16 | 3.6e-01 |
| `postselected` | product | 4.8e-01 | 3.1e-01 | 3 (0.5) | 12 | 8.9e-16, 7.2e-16, 1.0e-15 | 3.6e-01 |
| `postselected` | product | 4.8e-01 | 3.1e-01 | 4 (1.0) | 8 | 8.2e-16, 4.1e-02, 9.4e-16 | 3.6e-01 |
| `postselected` | product | 4.8e-01 | 3.1e-01 | 4 (0.5) | 16 | 7.2e-16, 1.9e-15, 9.2e-16 | 3.6e-01 |

MerLin 0.4.1 `UNBUNCHED` probabilities for the magic input, largest absolute difference to distributions built from Perceval 1.3.1 amplitudes:

| Candidate | Max probability difference |
|---|---:|
| components added, collision-free outcomes kept, normalised (physical postselection) | 3.1e-02 |
| each component normalised in the collision-free space, then added | 3.5e-17 |

Largest difference in mode occupation to physical postselection: 7.7e-02.
