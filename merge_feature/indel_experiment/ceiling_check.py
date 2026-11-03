"""Ceiling check (25 Oct): is ranking inside BAli-Phy hard because the MSAs barely differ?
No training. Reads Model_D.csv (truth, aligner, SoP) + existing test predictions. Writes only results/ceiling_check/.
Per family x aligner (~400 alternatives):
  spread of d_seq (SD, IQR, range, best-to-median gap, % tied values)
  normalised regret of a pick = (d_seq(pick) - best) / (mean - best): 0 = perfect, 1 = as good as a random pick
  for SoP, Model D, Model E, Model D + consistency (normal Model 2, 10 seeds, test families only).
Usage: python ceiling_check.py"""
import glob, re
from pathlib import Path
import numpy as np, pandas as pd

LAB = Path(__file__).resolve().parents[3]
OUT = Path("results/ceiling_check"); OUT.mkdir(parents=True, exist_ok=True)
Y, SOP = "dseq_from_true", "sp_BLOSUM62_GO_-10_GE_-0.5"
AL = ["mafft", "prank", "muscle", "baliphy"]
t = pd.read_csv(LAB / "csv" / "Model_D.csv", usecols=["code1", "code", "aligner", Y, SOP],
                dtype={"code1": str, "code": str, "aligner": str}, engine="c")
t = t[t.aligner.isin(AL)].dropna(subset=[Y])

# 1. spread of d_seq inside each family x aligner (all 340 families)
def spread(g):
    y = g[Y].to_numpy(); best = y.min()
    return pd.Series({"n": len(y), "sd": y.std(), "iqr": np.subtract(*np.percentile(y, [75, 25])),
                      "range": y.max() - best, "median_minus_best": np.median(y) - best,
                      "mean": y.mean(), "best": best, "cv": y.std() / y.mean() if y.mean() else np.nan,
                      "tied_pct": 100 * (1 - len(np.unique(np.round(y, 6))) / len(y))})
sp = t.groupby(["code1", "aligner"]).apply(spread).reset_index()
sp.to_csv(OUT / "spread_per_family_aligner.csv", index=False)
print("=== Spread of d_seq inside one family x aligner (median over 340 families) ===")
print(sp.groupby("aligner")[["n", "best", "mean", "sd", "iqr", "range", "median_minus_best", "cv", "tied_pct"]].median().loc[AL].round(4).to_string())

# 2. normalised regret of the pick inside each aligner, test families of each seed
def regret_rows(df, score_col, higher_better, label, seed):
    rows = []
    for (fam, al), g in df.groupby(["code1", "aligner"]):
        y = g[Y].to_numpy(); s = g[score_col].to_numpy()
        pick = y[s.argmax()] if higher_better else y[s.argmin()]
        best, mean = y.min(), y.mean()
        rows.append({"method": label, "seed": seed, "code1": fam, "aligner": al, "best": best,
                     "pick": pick, "regret": pick - best,
                     "norm_regret": (pick - best) / (mean - best) if mean > best else np.nan,
                     "pick_rank_pct": 100 * (y < pick).mean()})
    return rows

rows = []
SETS = {"Model D": "model_d_hist", "Model E": "model_d_subst2pairs_hist", "Model D + consistency": "model_d_cons_hist"}
for label, tag in SETS.items():
    for f in sorted(glob.glob(f"models/{tag}_seed*/prediction_DL_*_mode1_dseq_from_true.csv")):
        seed = re.search(r"_seed(\d+)/", f).group(1)
        p = pd.read_csv(f, usecols=["code1", "code", "predicted_score"], dtype={"code1": str, "code": str})
        df = t.merge(p, on=["code1", "code"])
        rows += regret_rows(df, "predicted_score", False, label, seed)
        if label == "Model D":        # SoP on exactly the same test families
            rows += regret_rows(df, SOP, True, "SoP", seed)
r = pd.DataFrame(rows)
r.to_csv(OUT / "regret_per_family_aligner.csv", index=False)
order = ["SoP", "Model D", "Model E", "Model D + consistency"]
for col, title in [("norm_regret", "Normalised regret of the pick inside each aligner (0 = best MSA, 1 = random pick)"),
                   ("regret", "Regret = d_seq(pick) - best d_seq inside the aligner"),
                   ("pick_rank_pct", "% of the aligner's MSAs that are better than the pick")]:
    print(f"\n=== {title}; mean over seeds x test families ===")
    print(r.pivot_table(index="method", columns="aligner", values=col, aggfunc="mean").loc[order, AL].round(4).to_string())
print(f"\nseeds per method: {r.groupby('method').seed.nunique().to_dict()}")
