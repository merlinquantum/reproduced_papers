"""Build sparse molecular datasets for the MOLGAN-QRL reproduction.

Reproduces the preprocessing of the paper's official repository:
- ``from-smi``: ``SparseMolecularDataset().generate(file.smi, filters<=9)``
  and save, exactly as the official ``sparse_molecular_dataset.py`` main
  block does for ``qm9_sample.smi``.
- ``sdf-subset``: extract from ``gdb9.sdf`` the molecules matching a ``.smi``
  list (the official ``sampling.py``/``filter_gdb9.py`` pipeline), save the
  subset SDF, then build its sparse dataset with the same <=9-atom filter.

Run from the repository root or the paper folder; outputs go to ``--outdir``
so a remote launch can fetch them back.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PAPER_ROOT = Path(__file__).resolve().parents[1]
if str(PAPER_ROOT) not in sys.path:
    sys.path.insert(0, str(PAPER_ROOT))

from lib.data import SparseMolecularDataset  # noqa: E402


def from_smi(args) -> None:
    data = SparseMolecularDataset()
    data.generate(args.source, filters=lambda x: x.GetNumAtoms() <= 9)
    out = Path(args.outdir) / Path(args.source).with_suffix(".sparsedataset").name
    out.parent.mkdir(parents=True, exist_ok=True)
    data.save(str(out))
    print(f"saved {out} ({len(data)} molecules)")


def sdf_subset(args) -> None:
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")

    # The official sampling.py pipeline matches gdb9.sdf molecules by mol_id
    # (gdb_N). SMILES matching is unreliable here: RDKit perceives
    # stereochemistry and charges from the SDF's 3D coordinates, so the
    # SDF-derived canonical SMILES differ from the .smi list's.
    wanted = [line.strip() for line in open(args.smi_list) if line.strip()]

    wanted_ids = None
    if args.ids:
        raw_to_id = {}
        canon_to_id = {}
        for line in open(args.ids):
            parts = line.split()
            if len(parts) != 2:
                continue
            smi, mol_id = parts
            raw_to_id[smi] = mol_id
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                canon_to_id[Chem.MolToSmiles(mol)] = mol_id
        wanted_ids = set()
        for s in wanted:
            if s in raw_to_id:
                wanted_ids.add(raw_to_id[s])
                continue
            mol = Chem.MolFromSmiles(s)
            canon = Chem.MolToSmiles(mol) if mol is not None else None
            if canon in canon_to_id:
                wanted_ids.add(canon_to_id[canon])
        print(
            f"resolved {len(wanted_ids)} of {len(wanted)} wanted molecules to gdb ids"
        )

    if wanted_ids is None:
        # No ids file: fall back to canonical-SMILES matching (incomplete for
        # 3D SDF sources; see the note above).
        subset = set()
        for s in wanted:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                subset.add(Chem.MolToSmiles(mol))
        print(f"canonicalized wanted list: {len(subset)} molecules")

    suppl = Chem.SDMolSupplier(args.source)
    kept = []
    for mol in suppl:
        if mol is None:
            continue
        if wanted_ids is not None:
            if mol.GetProp("_Name") in wanted_ids:
                kept.append(mol)
        else:
            if Chem.MolToSmiles(mol) in subset:
                kept.append(mol)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    sdf_out = outdir / (Path(args.smi_list).stem + ".sdf")
    writer = Chem.SDWriter(str(sdf_out))
    for mol in kept:
        writer.write(mol)
    writer.close()
    print(f"matched {len(kept)} molecules into {sdf_out}")

    data = SparseMolecularDataset()
    data.generate(str(sdf_out), filters=lambda x: x.GetNumAtoms() <= 9)
    sparse_out = outdir / (Path(args.smi_list).stem + ".sparsedataset")
    data.save(str(sparse_out))
    print(f"saved {sparse_out} ({len(data)} molecules)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("from-smi", help="Build a .sparsedataset from a .smi file")
    p1.add_argument("source", help="Path to the .smi file")
    p1.add_argument("--outdir", default=".", help="Output directory")
    p1.set_defaults(func=from_smi)

    p2 = sub.add_parser(
        "sdf-subset",
        help="Extract a gdb9.sdf subset matching a .smi list and build its sparse dataset",
    )
    p2.add_argument("source", help="Path to gdb9.sdf")
    p2.add_argument(
        "smi_list", help="Path to the .smi file listing the wanted molecules"
    )
    p2.add_argument(
        "--ids",
        default=None,
        help="Optional .smi file mapping SMILES to gdb ids ('<smiles> <gdb_N>')",
    )
    p2.add_argument("--outdir", default=".", help="Output directory")
    p2.set_defaults(func=sdf_subset)

    args = parser.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
