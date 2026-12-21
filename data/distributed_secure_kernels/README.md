# Data for `papers/distributed_secure_kernels`

| Folder | Tracked | Source | Licence |
|---|---|---|---|
| `parkinsons/` | yes | `Parkinsons_Dataset_Experiments/parkinsons.data` of https://github.com/mdppml/distributed-secure-kernel-based-QML at commit `aed2cf9`; UCI Parkinson's dataset 174 (Little et al., 2007), https://doi.org/10.24432/C59C74 | CC BY 4.0 |
| `framingham/` | no | `Heart_Dataset_Experiments/framingham.csv` of the same repository and commit; Kaggle dataset by A. Bhardwaj (2022) | "Unknown" on Kaggle, so not redistributed here |

Wine and Digits are loaded from scikit-learn (`load_wine`, `load_digits`) and need no file.

To place Framingham, download it from the authors' repository into
`framingham/framingham.csv`. Tests and configs that need it are skipped or fail
with a clear `FileNotFoundError` until it is there. Check Parkinson's with
`sha256sum -c SHA256SUMS` in its folder. The Framingham file at that commit
(195,955 bytes) has SHA-256
`40921748dbdf6587045b9822414199a1ae3349358b63b975ab2208aa3cccc45b`.
