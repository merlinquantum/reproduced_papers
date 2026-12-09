| System | Role | Seeds | validity % (mean ± std) | uniqueness % (mean ± std) | NVU recomputed (mean ± std) | NVU runtime | QED (mean) | Wall-clock/run |
|---|---|---|---|---|---|---|---|---|
| classical MolGAN reward (paper baseline) | molgan/None/trainable=False/50ep | [1, 2, 3] | 51.60 ± 50.08 | 1.35 ± 2.00 | 6.7 ± 10.0 | 0/1/0 | 0.282 | 4.4 min |
  - per-seed (val/uniq/NVU recomputed): s1: 100.0/0.4/2.0, s2: 54.8/3.6/18.2, s3: 0.0/0.0/0.0
| frozen VQC (as released) | molgan_qrl/None/trainable=False/50ep | [1, 2, 3] | 64.40 ± 55.88 | 1.21 ± 1.93 | 6.1 ± 9.6 | 6/0/0 | 0.362 | 73.6 min |
  - per-seed (val/uniq/NVU recomputed): s1: 93.2/3.4/17.2, s2: 0.0/0.0/0.0, s3: 100.0/0.2/1.0
| trained VQC (as described) | molgan_qrl/pennylane/trainable=True/50ep | [1, 2, 3] | 64.40 ± 55.88 | 1.21 ± 1.93 | 6.1 ± 9.6 | 16/0/1 | 0.362 | 143.3 min |
  - per-seed (val/uniq/NVU recomputed): s1: 93.2/3.4/17.2, s2: 0.0/0.0/0.0, s3: 100.0/0.2/1.0
| classical random projection (control) | molgan_qrl/classical_random/trainable=False/50ep | [1, 2, 3] | 90.73 ± 16.05 | 0.50 ± 0.52 | 2.5 ± 2.6 | 1/1/4 | 0.502 | 4.1 min |
  - per-seed (val/uniq/NVU recomputed): s1: 100.0/0.2/1.0, s2: 100.0/0.2/1.0, s3: 72.2/1.1/5.5
| frozen MerLin mesh (adaptation) | molgan_qrl/merlin/trainable=False/50ep | [1, 2, 3] | 57.73 ± 51.76 | 1.89 ± 3.10 | 9.4 ± 15.5 | 20/0/1 | 0.271 | 24.5 min |
  - per-seed (val/uniq/NVU recomputed): s1: 73.2/5.5/27.3, s2: 0.0/0.0/0.0, s3: 100.0/0.2/1.0
| trained MerLin mesh (adaptation) | molgan_qrl/merlin/trainable=True/50ep | [1, 2, 3] | 33.33 ± 57.74 | 0.07 ± 0.12 | 0.3 ± 0.6 | 1/0/0 | 0.144 | 8.4 min |
  - per-seed (val/uniq/NVU recomputed): s1: 100.0/0.2/1.0, s2: 0.0/0.0/0.0, s3: 0.0/0.0/0.0
