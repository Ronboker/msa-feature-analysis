"""Step 7 helper (no training, writes nothing): after the 5-seed screen of steps 6/6b/6c, pick for each model family
the loss variant with the best BAli-Phy Spearman (mean over the paired seeds), only if it beats the usual loss on
average AND in at least 3/5 seeds. Prints the screen table, then one line per winner: WINNER|FAMILY|BASE_TAG|NEW_TAG|BASE_ARGS|NEW_ARGS
Usage: python pick_best_variant.py"""
import glob, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
LAB = Path(__file__).resolve().parents[3]; Y = "dseq_from_true"
t = pd.read_csv(LAB / "csv" / "Model_D.csv", usecols=["code1", "code", "aligner", Y], dtype={"code1": str, "code": str, "aligner": str}, engine="c")
t = t[t.aligner == "baliphy"].dropna()
def per_seed(tag):
    out = {}
    for f in glob.glob(f"models/{tag}_seed*/prediction_DL_*_mode1_dseq_from_true.csv"):
        seed = re.search(r"_seed(\d+)/", f).group(1)
        p = pd.read_csv(f, usecols=["code1", "code", "predicted_score"], dtype={"code1": str, "code": str})
        df = t.merge(p, on=["code1", "code"])
        out[seed] = np.nanmean([spearmanr(g.predicted_score, g[Y])[0] for _, g in df.groupby("code1")])
    return pd.Series(out, dtype=float)
FAMILIES = {"baliphyonly": ("model_d_cons_wa_baliphyonly", "--within-aligner --aligner baliphy"),
            "normal": ("model_d_cons", ""), "wa": ("model_d_cons_wa", "--within-aligner")}
VARIANTS = {"weighted_ranknet": "--loss weighted_ranknet_loss", "hybrid_weighted_ranknet": "--loss hybrid_weighted_ranknet_loss",
            "mixrank0.05": "--mix-rank 0.05", "mixrank0.2": "--mix-rank 0.2"}
SCREEN = ["12345", "1", "2", "3", "4"]
winners = []
print("5-seed screen, BAli-Phy Spearman (higher = better ranking inside BAli-Phy)")
for fam, (stem, fargs) in FAMILIES.items():
    base = per_seed(f"{stem}_hist").reindex(SCREEN)
    print(f"  {fam:12s} usual loss            {base.mean():.4f}  ({base.notna().sum()} seeds)")
    best = None
    for v, vargs in VARIANTS.items():
        new = per_seed(f"{stem}_{v}_hist").reindex(SCREEN); ok = base.notna() & new.notna()
        if ok.sum() < 3: print(f"  {fam:12s} {v:22s} missing"); continue
        d = new[ok] - base[ok]; nb = int((d > 0).sum())
        print(f"  {fam:12s} {v:22s} {new[ok].mean():.4f}  diff {d.mean():+.4f}  better {nb}/{ok.sum()}")
        if d.mean() > 0 and nb >= 3 and (best is None or d.mean() > best[0]): best = (d.mean(), v, vargs)
    if best: winners.append(f"{fam}|{stem}_hist|{stem}_{best[1]}_hist|{fargs}|{fargs} {best[2]}")
    else: print(f"  {fam:12s} -> no variant beats the usual loss, nothing to extend")
for w in winners: print("WINNER|" + w)
