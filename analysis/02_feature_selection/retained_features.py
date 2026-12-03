"""Lists the features still in the model at a given round of the full backward elimination (Fig. 8, report Table S2).

Input: results/02_feature_selection/sbfe_full/seed_1234/<DATASET>_MODEL2/sbfe_full_history.csv
(written by sequential_elimination_full.py). Each row = one round: the metric with n_features features, then
the feature removed in that round. So the features left at k = the features removed in the rows with
n_features <= k + the one feature that was never removed.
Usage:
  python retained_features.py                       # best round of each dataset + k = 20
  python retained_features.py --k 73 59 20          # any numbers of features left
Writes retained_<DATASET>_MODEL2_<k>.txt into results/02_feature_selection/sbfe_full/seed_1234/.
"""
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SBFE = ROOT / "results" / "02_feature_selection" / "sbfe_full" / "seed_1234"
MODEL_D = ROOT.parent / "csv" / "Model_D.csv"
NON_FEATURES = {"code", "code1", "ssp_from_true", "dseq_from_true", "dpos_from_true", "aligner"}
STRUCTURE = ["MEAN_RES_PAIR_SCORE", "MEAN_COL_SCORE"]      # the 2 FoldMason scores, empirical data only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="*", help="numbers of features left (default: best round and 20)")
    args = ap.parse_args()
    base = [c for c in pd.read_csv(MODEL_D, nrows=0).columns if c not in NON_FEATURES]
    for ds, feats in {"ORTHOMAM_MODEL2": base, "BALIBASE_MODEL2": base + STRUCTURE}.items():
        h = pd.read_csv(SBFE / ds / "sbfe_full_history.csv")
        never = [f for f in feats if f not in set(h.feature_removed)]
        assert len(feats) == h.n_features.max() and len(never) == 1, (ds, len(feats), never)
        ks = args.k or [int(h.loc[h.metric.idxmax(), "n_features"]), 20]
        for k in ks:
            kept = [f for f in feats if f in set(h.loc[h.n_features <= k, "feature_removed"]) or f in never]
            metric = h.loc[h.n_features == k, "metric"].iloc[0]
            out = SBFE / ds / f"retained_{ds}_{k}.txt"
            out.write_text("\n".join(kept) + "\n")
            print(f"{ds}: {len(kept)} features left (within-MSA-batch Spearman {metric:.3f}) -> {out.name}")


if __name__ == "__main__":
    main()
