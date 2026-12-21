"""Chemistry reward and evaluation metrics for the MOLGAN-QRL reproduction.

Faithful port of the MolecularMetrics parts of utils.py from the paper's
official code (https://github.com/Ihebhergli22/MolGAN-QRL). The SA and NP
score models are the fragment-based pickles the original MolGAN ecosystem
uses; paths are resolved from cfg["data_root"] instead of the hard-coded
"data/" of the official repo.
"""

from __future__ import annotations

import gzip
import logging
import math
import pickle
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_SA_MODEL = None
_NP_MODEL = None
_MODELS_PATH = None


def _load_score_models(data_root):
    """Load the SA/NP fragment score pickles once per process."""
    global _SA_MODEL, _NP_MODEL, _MODELS_PATH
    if _SA_MODEL is not None and _MODELS_PATH == str(data_root):
        return

    root = Path(data_root)
    sa_path = root / "SA_score.pkl.gz"
    np_path = root / "NP_score.pkl.gz"
    if not sa_path.exists() or not np_path.exists():
        raise FileNotFoundError(
            f"SA/NP score models not found under {root}. "
            "See the paper README Data section for the acquisition commands."
        )

    with gzip.open(sa_path, "rb") as fh:
        _SA_MODEL = {
            i[j]: float(i[0])
            for i in pickle.load(fh, encoding="latin1")
            for j in range(1, len(i))
        }
    with gzip.open(np_path, "rb") as fh:
        _NP_MODEL = pickle.load(fh, encoding="latin1")
    _MODELS_PATH = str(data_root)
    logger.info(
        "SCORE_MODELS_LOADED | sa_entries=%d | np_type=%s",
        len(_SA_MODEL),
        type(_NP_MODEL).__name__,
    )


class MolecularMetrics:
    @staticmethod
    def _avoid_sanitization_error(op):
        try:
            return op()
        except ValueError:
            return None

    @staticmethod
    def remap(x, x_min, x_max):
        return (x - x_min) / (x_max - x_min)

    @staticmethod
    def valid_lambda(x):
        from rdkit import Chem

        return x is not None and Chem.MolToSmiles(x) != ""

    @staticmethod
    def valid_lambda_special(x):
        from rdkit import Chem

        s = Chem.MolToSmiles(x) if x is not None else ""
        return x is not None and "*" not in s and "." not in s and s != ""

    @staticmethod
    def valid_scores(mols):
        return np.array(
            [MolecularMetrics.valid_lambda_special(x) for x in mols], dtype=np.float32
        )

    @staticmethod
    def valid_filter(mols):
        valid_molecules = list(filter(MolecularMetrics.valid_lambda, mols))
        logger.info("VALID_MOLECULES | count=%d of %d", len(valid_molecules), len(mols))
        return valid_molecules

    @staticmethod
    def valid_total_score(mols):
        return np.array(
            [MolecularMetrics.valid_lambda(x) for x in mols], dtype=np.float32
        ).mean()

    @staticmethod
    def novel_scores(mols, data):
        from rdkit import Chem

        return np.array(
            [
                MolecularMetrics.valid_lambda(x)
                and Chem.MolToSmiles(x) not in data.smiles
                for x in mols
            ]
        )

    @staticmethod
    def novel_filter(mols, data):
        from rdkit import Chem

        return list(
            filter(
                lambda x: (
                    MolecularMetrics.valid_lambda(x)
                    and Chem.MolToSmiles(x) not in data.smiles
                ),
                mols,
            )
        )

    @staticmethod
    def novel_total_score(mols, data):
        valid = MolecularMetrics.valid_filter(mols)
        if not valid:
            # All-invalid sample sets have no novelty; report 0 instead of a
            # mean over an empty array (which is NaN).
            return 0.0
        return MolecularMetrics.novel_scores(valid, data).mean()

    @staticmethod
    def unique_scores(mols):
        from rdkit import Chem

        smiles = [
            Chem.MolToSmiles(x) if MolecularMetrics.valid_lambda(x) else ""
            for x in mols
        ]
        return np.clip(
            0.75
            + np.array(
                [1 / smiles.count(x) if x != "" else 0 for x in smiles],
                dtype=np.float32,
            ),
            0,
            1,
        )

    @staticmethod
    def unique_total_score(mols):
        from rdkit import Chem

        v = MolecularMetrics.valid_filter(mols)
        s = {Chem.MolToSmiles(x) for x in v}
        return 0 if len(v) == 0 else len(s) / len(v)

    @staticmethod
    def natural_product_scores(mols, norm=False):
        from rdkit import Chem

        # calculating the score
        scores = [
            sum(
                _NP_MODEL.get(bit, 0)
                for bit in Chem.rdMolDescriptors.GetMorganFingerprint(
                    mol, 2
                ).GetNonzeroElements()
            )
            / float(mol.GetNumAtoms())
            if mol is not None
            else None
            for mol in mols
        ]

        # preventing score explosion for exotic molecules
        scores = [
            score
            if score is None
            else (
                4 + math.log10(score - 4 + 1)
                if score > 4
                else (-4 - math.log10(-4 - score + 1) if score < -4 else score)
            )
            for score in scores
        ]

        scores = np.array([-4 if x is None else x for x in scores])
        scores = (
            np.clip(MolecularMetrics.remap(scores, -3, 1), 0.0, 1.0) if norm else scores
        )

        return scores

    @staticmethod
    def quantitative_estimation_druglikeness_scores(mols, norm=False):
        from rdkit.Chem import QED

        return np.array(
            [
                0 if x is None else x
                for x in [
                    MolecularMetrics._avoid_sanitization_error(
                        lambda mol=mol: QED.qed(mol)
                    )
                    if mol is not None
                    else None
                    for mol in mols
                ]
            ]
        )

    @staticmethod
    def water_octanol_partition_coefficient_scores(mols, norm=False):  # logP
        from rdkit.Chem import Crippen

        scores = [
            MolecularMetrics._avoid_sanitization_error(
                lambda mol=mol: (
                    Crippen.MolLogP(mol)
                    / (mol.GetNumAtoms() if mol.GetNumAtoms() else 1)
                )
            )
            if mol is not None
            else None
            for mol in mols
        ]
        scores = np.array([-3 if x is None else x for x in scores])
        scores = (
            np.clip(MolecularMetrics.remap(scores, -0.4, -2.6), 0.0, 1.0)
            if norm
            else scores
        )

        return scores

    @staticmethod
    def _compute_SAS(mol):
        from rdkit import Chem

        fp = Chem.rdMolDescriptors.GetMorganFingerprint(mol, 2)
        fps = fp.GetNonzeroElements()
        score1 = 0.0
        nf = 0
        for bitId, v in fps.items():
            nf += v
            sfp = bitId
            score1 += _SA_MODEL.get(sfp, -4) * v
        score1 /= nf

        # features score
        nAtoms = mol.GetNumAtoms()
        nChiralCenters = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
        ri = mol.GetRingInfo()
        nSpiro = Chem.rdMolDescriptors.CalcNumSpiroAtoms(mol)
        nBridgeheads = Chem.rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        nMacrocycles = 0
        for x in ri.AtomRings():
            if len(x) > 8:
                nMacrocycles += 1

        sizePenalty = nAtoms**1.005 - nAtoms
        stereoPenalty = math.log10(nChiralCenters + 1)
        spiroPenalty = math.log10(nSpiro + 1)
        bridgePenalty = math.log10(nBridgeheads + 1)
        macrocyclePenalty = 0.0

        # This differs from the SA paper, which defines
        # macrocyclePenalty = math.log10(nMacrocycles+1). This form
        # generates better results when 2 or more macrocycles are present.
        if nMacrocycles > 0:
            macrocyclePenalty = math.log10(2)

        score2 = (
            0.0
            - sizePenalty
            - stereoPenalty
            - spiroPenalty
            - bridgePenalty
            - macrocyclePenalty
        )

        # correction for the fingerprint density, added in SA version 1.1
        score3 = 0.0
        if nAtoms > len(fps):
            score3 = math.log(float(nAtoms) / len(fps)) * 0.5

        sascore = score1 + score2 + score3

        # transform "raw" value into scale between 1 and 10
        min_ = -4.0
        max_ = 2.5
        sascore = 11.0 - (sascore - min_ + 1) / (max_ - min_) * 9.0
        # smooth the 10-end
        if sascore > 8.0:
            sascore = 8.0 + math.log(sascore + 1.0 - 9.0)
        if sascore > 10.0:
            sascore = 10.0
        elif sascore < 1.0:
            sascore = 1.0

        return sascore

    @staticmethod
    def synthetic_accessibility_score_scores(mols, norm=False):
        scores = [
            MolecularMetrics._compute_SAS(mol) if mol is not None else None
            for mol in mols
        ]
        scores = np.array([10 if x is None else x for x in scores])
        scores = (
            np.clip(MolecularMetrics.remap(scores, 5, 1.5), 0.0, 1.0)
            if norm
            else scores
        )

        return scores

    @staticmethod
    def diversity_scores(mols, data):
        from rdkit import Chem

        rand_mols = np.random.choice(data.data, 100)
        fps = [
            Chem.rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 4, nBits=2048)
            for mol in rand_mols
        ]

        scores = np.array(
            [
                MolecularMetrics._compute_diversity(x, fps) if x is not None else 0
                for x in mols
            ]
        )
        scores = np.clip(MolecularMetrics.remap(scores, 0.9, 0.945), 0.0, 1.0)

        return scores

    @staticmethod
    def _compute_diversity(mol, fps):
        from rdkit import Chem, DataStructs

        ref_fps = Chem.rdMolDescriptors.GetMorganFingerprintAsBitVect(
            mol, 4, nBits=2048
        )
        dist = DataStructs.BulkTanimotoSimilarity(ref_fps, fps, returnDistance=True)
        score = np.mean(dist)
        return score

    @staticmethod
    def drugcandidate_scores(mols, data):
        scores = (
            MolecularMetrics.constant_bump(
                MolecularMetrics.water_octanol_partition_coefficient_scores(
                    mols, norm=True
                ),
                0.210,
                0.945,
            )
            + MolecularMetrics.synthetic_accessibility_score_scores(mols, norm=True)
            + MolecularMetrics.novel_scores(mols, data)
            + (1 - MolecularMetrics.novel_scores(mols, data)) * 0.3
        ) / 4

        return scores

    @staticmethod
    def constant_bump(x, x_low, x_high, decay=0.025):
        return np.select(
            condlist=[x <= x_low, x >= x_high],
            choicelist=[
                np.exp(-((x - x_low) ** 2) / decay),
                np.exp(-((x - x_high) ** 2) / decay),
            ],
            default=np.ones_like(x),
        )


def reward(mols, data, metric, data_root):
    """Product of the named normalized scores, as in the official solver."""
    _load_score_models(data_root)
    rr = 1.0
    for m in metric.split(","):
        if m == "np":
            rr *= MolecularMetrics.natural_product_scores(mols, norm=True)
        elif m == "logp":
            rr *= MolecularMetrics.water_octanol_partition_coefficient_scores(
                mols, norm=True
            )
        elif m == "sas":
            rr *= MolecularMetrics.synthetic_accessibility_score_scores(mols, norm=True)
        elif m == "qed":
            rr *= MolecularMetrics.quantitative_estimation_druglikeness_scores(
                mols, norm=True
            )
        elif m == "novelty":
            rr *= MolecularMetrics.novel_scores(mols, data)
        elif m == "dc":
            rr *= MolecularMetrics.drugcandidate_scores(mols, data)
        elif m == "unique":
            rr *= MolecularMetrics.unique_scores(mols)
        elif m == "diversity":
            rr *= MolecularMetrics.diversity_scores(mols, data)
        elif m == "validity":
            rr *= MolecularMetrics.valid_scores(mols)
        else:
            raise RuntimeError(f"{m} is not defined as a metric")

    return rr.reshape(-1, 1)


def all_scores(mols, data, norm=False, data_root=None):
    """The official all_scores: property scores and generative percentages."""
    if data_root is not None:
        _load_score_models(data_root)
    m0 = {
        k: list(filter(lambda e: e is not None, v))
        for k, v in {
            "NP": MolecularMetrics.natural_product_scores(mols, norm=norm),
            "QED": MolecularMetrics.quantitative_estimation_druglikeness_scores(mols),
            "Solute": MolecularMetrics.water_octanol_partition_coefficient_scores(
                mols, norm=norm
            ),
            "SA": MolecularMetrics.synthetic_accessibility_score_scores(
                mols, norm=norm
            ),
            "diverse": MolecularMetrics.diversity_scores(mols, data),
            "drugcand": MolecularMetrics.drugcandidate_scores(mols, data),
        }.items()
    }

    m1 = {
        "valid": MolecularMetrics.valid_total_score(mols) * 100,
        "unique": MolecularMetrics.unique_total_score(mols) * 100,
        "novel": MolecularMetrics.novel_total_score(mols, data) * 100,
    }

    return m0, m1


def nvu_count(mols):
    """Number of distinct valid molecules in a generated set (the paper's NVU).

    The paper's reported NVU values are consistent with counting distinct
    valid molecules: e.g. its (SMILES, 5k) MolGAN-QRL row reports uniqueness
    6.91% over ~390 valid molecules and NVU 27, matching 0.0691 * 390. We
    therefore count distinct canonical SMILES among the valid molecules.
    """
    from rdkit import Chem

    smiles = {
        Chem.MolToSmiles(m)
        for m in mols
        if MolecularMetrics.valid_lambda(m) and Chem.MolToSmiles(m) != ""
    }
    return len(smiles)
