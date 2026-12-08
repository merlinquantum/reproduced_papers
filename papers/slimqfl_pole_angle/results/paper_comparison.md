# Paper vs reproduction (last-10-round mean test accuracy, %, mean +- std over seeds 0-4)

Metric agreement: |delta| <= 3 pp (digitisation uncertainty of Figs. 6-7). Scope: paper-accurate (inferred protocol), simulated, primary protocol (u_whole 8, Algorithm 2, pi*x encoding, lr 0.01).

| Paper item | Claim tested | Paper value | Reproduced value | Delta (pp) | Metric agreement | Trend agreement | Claim support | Seeds | Comment |
|---|---|---:|---:|---:|---|---|---|---:|---|
| Fig. 6, SlimQFL, -40 dB | C1, C2 | 75.0 | 60.3 +- 1.4 | -14.7 | no | no: ours flat (-2 pp), paper -23 pp | C1 unresolved, C2 unsupported | 5 | digitised +-3 pp; thresholds inferred |
| Fig. 6, SlimQFL, -30 dB | C1, C2 | 65.0 | 60.2 +- 1.4 | -4.8 | no | no: ours flat (-2 pp), paper -23 pp | C1 unresolved, C2 unsupported | 5 | digitised +-3 pp; thresholds inferred |
| Fig. 6, SlimQFL, -20 dB | C1, C2 | 52.0 | 58.2 +- 3.3 | +6.2 | no | no: ours flat (-2 pp), paper -23 pp | C1 unresolved, C2 unsupported | 5 | digitised +-3 pp; thresholds inferred |
| Fig. 6, Vanilla QFL, -40 dB | C1 | 75.0 | 59.7 +- 3.0 | -15.3 | no | no: ours flat (-2 pp), paper -33 pp | C1 unresolved | 5 | digitised +-3 pp; thresholds inferred |
| Fig. 6, Vanilla QFL, -30 dB | C1 | 55.0 | 59.7 +- 3.0 | +4.7 | no | no: ours flat (-2 pp), paper -33 pp | C1 unresolved | 5 | digitised +-3 pp; thresholds inferred |
| Fig. 6, Vanilla QFL, -20 dB | C1 | 42.0 | 57.9 +- 4.3 | +15.9 | no | no: ours flat (-2 pp), paper -33 pp | C1 unresolved | 5 | digitised +-3 pp; thresholds inferred |
| Fig. 6, SlimQFL-Pole, -40 dB | C4 | 42.0 | 33.6 +- 5.5 | -8.4 | no | yes: flat and lowest | C4 supported | 5 | digitised +-3 pp; thresholds inferred |
| Fig. 6, SlimQFL-Pole, -30 dB | C4 | 39.0 | 33.6 +- 5.5 | -5.4 | no | yes: flat and lowest | C4 supported | 5 | digitised +-3 pp; thresholds inferred |
| Fig. 6, SlimQFL-Pole, -20 dB | C4 | 35.0 | 33.6 +- 5.5 | -1.4 | yes | yes: flat and lowest | C4 supported | 5 | digitised +-3 pp; thresholds inferred |
| Fig. 6, Classical FL (ours: MLP 16-3-4), -40 dB | C3 | 47.0 | 59.3 +- 19.2 | +12.3 | no | partial: lower at -20 dB | C3 unsupported (tuned baseline wins) | 5 | digitised +-3 pp; thresholds inferred |
| Fig. 6, Classical FL (ours: MLP 16-3-4), -30 dB | C3 | 40.0 | 59.0 +- 19.2 | +19.0 | no | partial: lower at -20 dB | C3 unsupported (tuned baseline wins) | 5 | digitised +-3 pp; thresholds inferred |
| Fig. 6, Classical FL (ours: MLP 16-3-4), -20 dB | C3 | 43.0 | 46.1 +- 15.2 | +3.1 | no | partial: lower at -20 dB | C3 unsupported (tuned baseline wins) | 5 | digitised +-3 pp; thresholds inferred |
| Fig. 7(a), N = 2 | C6 | 52.0 | 47.1 +- 6.4 | -4.9 | no | yes: rises with N | C6 trend supported | 5 | SlimQFL, -20 dB; panels inconsistent in the paper |
| Fig. 7(a), N = 5 | C6 | 63.0 | 55.8 +- 4.6 | -7.2 | no | yes: rises with N | C6 trend supported | 5 | SlimQFL, -20 dB; panels inconsistent in the paper |
| Fig. 7(a), N = 10 | C6 | 72.0 | 58.2 +- 3.3 | -13.8 | no | yes: rises with N | C6 trend supported | 5 | SlimQFL, -20 dB; panels inconsistent in the paper |
| Fig. 7(a), N = 20 | C6 | 82.0 | 59.6 +- 2.7 | -22.4 | no | yes: rises with N | C6 trend supported | 5 | SlimQFL, -20 dB; panels inconsistent in the paper |
| Fig. 7(b), L = 2 | C7 | 47.0 | 46.6 +- 6.0 | -0.4 | yes | partial: monotone, no L 5 dip | C7 trend supported | 5 | SlimQFL, -20 dB; panels inconsistent in the paper |
| Fig. 7(b), L = 5 | C7 | 42.0 | 55.3 +- 5.5 | +13.3 | no | partial: monotone, no L 5 dip | C7 trend supported | 5 | SlimQFL, -20 dB; panels inconsistent in the paper |
| Fig. 7(b), L = 10 | C7 | 55.0 | 58.2 +- 3.3 | +3.2 | no | partial: monotone, no L 5 dip | C7 trend supported | 5 | SlimQFL, -20 dB; panels inconsistent in the paper |
| Fig. 7(b), L = 20 | C7 | 72.0 | 60.1 +- 1.4 | -11.9 | no | partial: monotone, no L 5 dip | C7 trend supported | 5 | SlimQFL, -20 dB; panels inconsistent in the paper |
| Fig. 7(c), B = 4 | C8 | 72.0 | 60.6 +- 1.6 | -11.4 | no | yes: no consistent effect | C8 supported | 5 | SlimQFL, -20 dB; panels inconsistent in the paper |
| Fig. 7(c), B = 8 | C8 | 80.0 | 60.4 +- 1.4 | -19.6 | no | yes: no consistent effect | C8 supported | 5 | SlimQFL, -20 dB; panels inconsistent in the paper |
| Fig. 7(c), B = 16 | C8 | 63.0 | 60.1 +- 1.4 | -2.9 | yes | yes: no consistent effect | C8 supported | 5 | SlimQFL, -20 dB; panels inconsistent in the paper |
| Fig. 7(c), B = 32 | C8 | 75.0 | 58.2 +- 3.3 | -16.8 | no | yes: no consistent effect | C8 supported | 5 | SlimQFL, -20 dB; panels inconsistent in the paper |
| Tables 4-6, SlimQFL, -40 dB | C9 | 97.1 | 100.0 +- 0.0 | +2.9 | yes | partial: no channel effect on Pole | C9 partially supported | 5 | Medical MNIST at 4x4 is separable by brightness |
| Tables 4-6, SlimQFL, -30 dB | C9 | 97.2 | 100.0 +- 0.0 | +2.8 | yes | partial: no channel effect on Pole | C9 partially supported | 5 | Medical MNIST at 4x4 is separable by brightness |
| Tables 4-6, SlimQFL, -20 dB | C9 | 97.1 | 100.0 +- 0.0 | +2.9 | yes | partial: no channel effect on Pole | C9 partially supported | 5 | Medical MNIST at 4x4 is separable by brightness |
| Tables 4-6, SlimQFL-Pole, -40 dB | C9 | 96.0 | 91.3 +- 8.5 | -4.7 | no | partial: no channel effect on Pole | C9 partially supported | 5 | Medical MNIST at 4x4 is separable by brightness |
| Tables 4-6, SlimQFL-Pole, -30 dB | C9 | 96.3 | 91.3 +- 8.5 | -5.0 | no | partial: no channel effect on Pole | C9 partially supported | 5 | Medical MNIST at 4x4 is separable by brightness |
| Tables 4-6, SlimQFL-Pole, -20 dB | C9 | 87.0 | 91.3 +- 8.5 | +4.3 | no | partial: no channel effect on Pole | C9 partially supported | 5 | Medical MNIST at 4x4 is separable by brightness |
| Tables 4-6, Vanilla QFL, -40 dB | C9 | 97.0 | 100.0 +- 0.0 | +2.9 | yes | partial: no channel effect on Pole | C9 partially supported | 5 | Medical MNIST at 4x4 is separable by brightness |
| Tables 4-6, Vanilla QFL, -30 dB | C9 | 97.1 | 100.0 +- 0.0 | +2.9 | yes | partial: no channel effect on Pole | C9 partially supported | 5 | Medical MNIST at 4x4 is separable by brightness |
| Tables 4-6, Vanilla QFL, -20 dB | C9 | 97.0 | 100.0 +- 0.0 | +3.0 | yes | partial: no channel effect on Pole | C9 partially supported | 5 | Medical MNIST at 4x4 is separable by brightness |
| Tables 4-6, Classical FL (ours: MLP 16-3-4), -40 dB | C9 | 100.0 | 100.0 +- 0.0 | +0.0 | yes | partial: no channel effect on Pole | C9 partially supported | 5 | Medical MNIST at 4x4 is separable by brightness |
| Tables 4-6, Classical FL (ours: MLP 16-3-4), -30 dB | C9 | 100.0 | 100.0 +- 0.0 | +0.0 | yes | partial: no channel effect on Pole | C9 partially supported | 5 | Medical MNIST at 4x4 is separable by brightness |
| Tables 4-6, Classical FL (ours: MLP 16-3-4), -20 dB | C9 | 100.0 | 100.0 +- 0.0 | +0.0 | yes | partial: no channel effect on Pole | C9 partially supported | 5 | Medical MNIST at 4x4 is separable by brightness |
