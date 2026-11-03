"""Ceiling check part 4: numbers for the range chart. Per test family x aligner (same seeds/families as the picks):
d_seq above the best MSA at the 25th, 50th, 75th, 90th percentile and the mean, averaged over seeds x test families."""
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[3]; OUT = Path("results/ceiling_check")
Y = "dseq_from_true"; AL = ["mafft", "prank", "muscle", "baliphy"]
t = pd.read_csv(LAB / "csv" / "Model_D.csv", usecols=["code1", "aligner", Y], dtype={"code1": str, "aligner": str}, engine="c")
t = t[t.aligner.isin(AL)].dropna()
def q(g):
    y = g.to_numpy() - g.min()
    return pd.Series({"q25": np.percentile(y, 25), "median": np.median(y), "q75": np.percentile(y, 75),
                      "p90": np.percentile(y, 90), "mean": y.mean(), "max": y.max(), "best_abs": g.min()})
s = t.groupby(["code1", "aligner"])[Y].apply(q).unstack().reset_index()
r = pd.read_csv(OUT / "regret_per_family_aligner.csv", dtype={"code1": str})
keys = r[r.method == "Model D"][["seed", "code1", "aligner"]]
m = keys.merge(s, on=["code1", "aligner"]).groupby("aligner")[["best_abs", "q25", "median", "q75", "p90", "mean", "max"]].mean().loc[AL]
picks = r.pivot_table(index="aligner", columns="method", values="regret", aggfunc="mean").loc[AL]
out = pd.concat([m, picks], axis=1).round(5)
print(out.to_string()); out.to_csv(OUT / "chart_range.csv")
