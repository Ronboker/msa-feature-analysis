"""Ceiling check part 2: precision/ties of d_seq, best possible Spearman given ties, BAli-Phy outliers vs MCMC sample index."""
from pathlib import Path
import re, numpy as np, pandas as pd
from scipy.stats import spearmanr
LAB = Path(__file__).resolve().parents[3]; OUT = Path("results/ceiling_check")
Y = "dseq_from_true"; AL = ["mafft", "prank", "muscle", "baliphy"]
t = pd.read_csv(LAB / "csv" / "Model_D.csv", usecols=["code1", "code", "aligner", Y], dtype=str, engine="c")
print("examples of d_seq as stored:", t[Y].head(5).tolist())
t[Y] = t[Y].astype(float); t = t[t.aligner.isin(AL)].dropna()
rng = np.random.default_rng(0); rows = []
for (fam, al), g in t.groupby(["code1", "aligner"]):
    y = g[Y].to_numpy()
    perfect = y + rng.uniform(0, 1e-9, len(y))           # a perfect, untied prediction
    rows.append({"code1": fam, "aligner": al, "distinct": len(np.unique(y)),
                 "max_spearman": spearmanr(perfect, y)[0]})
c = pd.DataFrame(rows)
print("\n=== distinct d_seq values per family x aligner, and the best Spearman a perfect untied score can reach ===")
print(c.groupby("aligner")[["distinct", "max_spearman"]].median().loc[AL].round(4).to_string())
b = t[t.aligner == "baliphy"].copy()
b["idx"] = b.code.str.extract(r"bali_phy_msa\.(\d+)\.fas", expand=False).astype(float)
print("\nBAli-Phy name examples:", b.code.head(3).tolist(), "| parsed index ok:", b.idx.notna().mean().round(3))
b["gap_to_best"] = b[Y] - b.groupby("code1")[Y].transform("min")
b["bad"] = b.gap_to_best > 0.05
print(f"BAli-Phy samples > 0.05 worse than the family's best: {100*b.bad.mean():.2f}% "
      f"(families with any: {b.groupby('code1').bad.any().mean()*100:.1f}%)")
b["idx_bin"] = pd.cut(b.idx, [-1, 10, 25, 50, 100, 200, 400, 1e9])
print("\n=== BAli-Phy: d_seq gap to the family's best by MCMC sample index ===")
print(b.groupby("idx_bin", observed=True).agg(n=("gap_to_best", "size"), mean_gap=("gap_to_best", "mean"),
      median_gap=("gap_to_best", "median"), bad_pct=("bad", lambda s: 100 * s.mean())).round(4).to_string())
rho = b.groupby("code1").apply(lambda g: spearmanr(g.idx, g[Y])[0]).median()
print(f"\nmedian per-family Spearman(sample index, d_seq) in BAli-Phy: {rho:.3f}")
c.to_csv(OUT / "ties_and_max_spearman.csv", index=False)
