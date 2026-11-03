"""Inside-BAli-Phy evaluation of saved test predictions (no training). Paired over common seeds.
Usage: python eval_baliphy.py BASE_TAG NEW_TAG   (e.g. model_d_cons_wa_baliphyonly_hist model_d_cons_wa_baliphyonly_weighted_ranknet_hist)
Per test family, only BAli-Phy MSAs: Spearman(prediction, d_seq) (higher = better ranking),
picked d_seq above the best, normalised regret vs the median MSA, % of MSAs better than the pick. Writes nothing."""
import glob, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr, ttest_1samp
LAB = Path(__file__).resolve().parents[3]; Y = "dseq_from_true"
t = pd.read_csv(LAB / "csv" / "Model_D.csv", usecols=["code1", "code", "aligner", Y], dtype={"code1": str, "code": str, "aligner": str}, engine="c")
t = t[t.aligner == "baliphy"].dropna()
def per_seed(tag):
    out = {}
    for f in glob.glob(f"models/{tag}_seed*/prediction_DL_*_mode1_dseq_from_true.csv"):
        seed = re.search(r"_seed(\d+)/", f).group(1)
        if f"{tag}_seeds" in f: continue
        p = pd.read_csv(f, usecols=["code1", "code", "predicted_score"], dtype={"code1": str, "code": str})
        df = t.merge(p, on=["code1", "code"]); rows = []
        for fam, g in df.groupby("code1"):
            y, s = g[Y].to_numpy(), g.predicted_score.to_numpy(); pick = y[s.argmin()]; best, med = y.min(), np.median(y)
            rows.append({"spearman": spearmanr(s, y)[0], "gap": pick - best,
                         "norm_regret_median": (pick - best) / (med - best) if med > best else np.nan,
                         "better_than_pick_pct": 100 * (y < pick).mean()})
        out[seed] = pd.DataFrame(rows).mean()
    return pd.DataFrame(out).T
a, b = per_seed(sys.argv[1]), per_seed(sys.argv[2]); seeds = sorted(set(a.index) & set(b.index))
if not seeds: sys.exit(f"no common seeds: {sys.argv[1]} {list(a.index)} / {sys.argv[2]} {list(b.index)}")
print(f"{sys.argv[1]} -> {sys.argv[2]}  (BAli-Phy only, {len(seeds)} paired seeds)")
print(f"{'metric':24s}{'base':>10s}{'new':>10s}{'diff':>10s}{'t':>8s}  new better")
for m, hb in [("spearman", True), ("gap", False), ("norm_regret_median", False), ("better_than_pick_pct", False)]:
    d = b.loc[seeds, m] - a.loc[seeds, m]; tt = ttest_1samp(d, 0).statistic if len(d) > 1 else np.nan
    better = int(((d > 0) if hb else (d < 0)).sum())
    print(f"{m:24s}{a.loc[seeds, m].mean():10.4f}{b.loc[seeds, m].mean():10.4f}{d.mean():+10.4f}{tt:8.2f}  {better}/{len(seeds)}")
