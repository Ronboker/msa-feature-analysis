"""Ceiling check part 3: regret with the median instead of the mean, and the numbers for the chart
(d_seq above the best MSA: median MSA, mean MSA = random pick, and each method's pick), per aligner."""
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[3]; OUT = Path("results/ceiling_check")
Y = "dseq_from_true"; AL = ["mafft", "prank", "muscle", "baliphy"]
t = pd.read_csv(LAB / "csv" / "Model_D.csv", usecols=["code1", "aligner", Y], dtype={"code1": str, "aligner": str}, engine="c")
t = t[t.aligner.isin(AL)].dropna()
g = t.groupby(["code1", "aligner"])[Y].agg(best="min", mean="mean", median="median").reset_index()
r = pd.read_csv(OUT / "regret_per_family_aligner.csv", dtype={"code1": str}).drop(columns="best").merge(g, on=["code1", "aligner"])
r["gap_pick"] = r.pick - r.best
r["gap_mean"] = r["mean"] - r.best
r["gap_median"] = r["median"] - r.best
r["norm_regret_median"] = np.where(r.gap_median > 0, r.gap_pick / r.gap_median, np.nan)
order = ["SoP", "Model D", "Model E", "Model D + consistency"]
print("=== normalised regret, MEDIAN version (0 = best MSA, 1 = as good as the median MSA) ===")
print(r.pivot_table(index="method", columns="aligner", values="norm_regret_median", aggfunc="mean").loc[order, AL].round(3).to_string())
print("\n=== same, median over families instead of mean ===")
print(r.pivot_table(index="method", columns="aligner", values="norm_regret_median", aggfunc="median").loc[order, AL].round(3).to_string())
ref = r[r.method == "Model D"].groupby("aligner")[["gap_median", "gap_mean"]].mean().loc[AL]
pk = r.pivot_table(index="aligner", columns="method", values="gap_pick", aggfunc="mean").loc[AL, order]
chart = pd.concat([ref, pk], axis=1).round(5)
print("\n=== chart numbers: d_seq above the best MSA (mean over seeds x test families) ===")
print(chart.to_string())
chart.to_csv(OUT / "chart_gap_to_best.csv")
