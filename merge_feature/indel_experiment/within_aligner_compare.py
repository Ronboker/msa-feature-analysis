"""
Step A evaluation (23 Oct): within-aligner Model 2 (run_history.py --within-aligner, tag *_wa_hist)
vs the normal Model 2 of the same feature set, on the SAME seeds (= same test families). No training.

Per test MSA-batch (family), from the saved predictions + raw d_seq:
  - Spearman(prediction, d_seq) inside each aligner (the target of Step A; BAli-Phy was .489 for Model D)
  - pick-the-best inside each aligner: % batches where the model's pick among that aligner's MSAs is closer
    to the reference than the SoP pick among the same MSAs (paper method restricted to one aligner),
    and the d_seq of that pick
  - overall pick-the-best over all MSAs (paper metric): % closer than the SoP pick, d_seq of the pick
Paired t-test over seeds (|t| > 2.78 for 5 seeds, 2.26 for 10).
Writes only new files: results/within_aligner/<base>__<new>.csv / .txt
Usage: python within_aligner_compare.py model_d_hist model_d_wa_hist
       python within_aligner_compare.py model_d_wa_{al}only_hist model_d_subst2pairs_wa_{al}only_hist   (Step A3)
Note: for Step A3 (separate models per aligner) the overall pick across aligners (closer_all, dseq_pick_all) is not
meaningful - the 4 models' scores are not on one scale. Use the per-aligner rows.
"""
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_rel

LAB = Path(__file__).resolve().parents[3]
SRC = LAB / "csv" / "Model_D.csv"
TRUE, SOP, PRED = "dseq_from_true", "sp_BLOSUM62_GO_-10_GE_-0.5", "predicted_score"
ALIGNERS = ["mafft", "prank", "muscle", "baliphy"]
OUT = Path("results/within_aligner"); OUT.mkdir(parents=True, exist_ok=True)
BASE, NEW = sys.argv[1], sys.argv[2]

truth = pd.concat([pd.read_csv(f, usecols=["code1", "code", TRUE, SOP, "aligner"],
                               dtype={"code1": str, "code": str, "aligner": str})
                   for f in (SRC, LAB / "the data" / "balibase_features_w_aligner_090426.csv")],   # + BAliBASE (24 Oct)
                  ignore_index=True)
truth = truth[truth["aligner"].isin(ALIGNERS)].dropna()


def preds(tag):
    """seed -> prediction file(s). A tag with {al} (Step A3, one model per aligner, e.g.
    model_d_wa_{al}only_hist) gives the 4 per-aligner files of each seed; only seeds with all 4 are used."""
    if "{al}" in tag:
        per = [preds(tag.replace("{al}", a)) for a in ALIGNERS]
        return {s: [p[s] for p in per] for s in set.intersection(*[set(p) for p in per])}
    out = {}
    for f in glob.glob(f"models/{tag}_seed*/prediction_DL_*_mode1_dseq_from_true.csv"):
        m = re.search(rf"models/{re.escape(tag)}_seed(\d+)/", f)
        if m:
            out[int(m.group(1))] = f
    return out


def evaluate(pred_file):
    files = pred_file if isinstance(pred_file, list) else [pred_file]
    p = pd.concat([pd.read_csv(f, dtype={"code1": str, "code": str}) for f in files], ignore_index=True)
    df = truth.merge(p[["code1", "code", PRED]], on=["code1", "code"], how="inner")
    r = {}
    rows = []
    for fam, g in df.groupby("code1"):
        y, pr, sp, al = g[TRUE].to_numpy(), g[PRED].to_numpy(), g[SOP].to_numpy(), g["aligner"].to_numpy()
        row = {"closer_all": float(y[pr.argmin()] < y[sp.argmax()]), "dseq_pick_all": y[pr.argmin()]}
        for a in ALIGNERS:
            m = al == a
            if m.sum() > 2:
                ya, pa, sa = y[m], pr[m], sp[m]
                row[f"spearman_{a}"] = spearmanr(pa, ya)[0]
                row[f"closer_{a}"] = float(ya[pa.argmin()] < ya[sa.argmax()])
                row[f"dseq_pick_{a}"] = ya[pa.argmin()]
                row[f"dseq_best_{a}"] = ya.min()
        rows.append(row)
    fam = pd.DataFrame(rows)
    r = fam.mean().to_dict()
    for k in list(r):
        if k.startswith("closer"):
            r[k] *= 100
    r["n_batches"] = len(fam)
    return r


pb, pn = preds(BASE), preds(NEW)
seeds = sorted(set(pb) & set(pn))
if not seeds:
    sys.exit(f"no common seeds: {BASE} {sorted(pb)}  {NEW} {sorted(pn)}")
rows = []
for s in seeds:
    for tag, f in ((BASE, pb[s]), (NEW, pn[s])):
        rows.append({"model": tag, "seed": s, **evaluate(f)})
res = pd.DataFrame(rows)
res.to_csv(OUT / f"{BASE}__{NEW}.csv".replace("{al}", "AL"), index=False)

metrics = ([f"spearman_{a}" for a in ALIGNERS] + [f"closer_{a}" for a in ALIGNERS] + ["closer_all"]
           + [f"dseq_pick_{a}" for a in ALIGNERS] + ["dseq_pick_all"])
lines = [f"{BASE} vs {NEW}: {len(seeds)} paired seeds {seeds}, {int(res.n_batches.iloc[0])} test MSA-batches per seed",
         f"{'metric':22s} {'base':>9s} {'new':>9s} {'diff':>9s} {'t':>7s}  new better"]
for m in metrics:
    b = res[res.model == BASE].set_index("seed")[m].loc[seeds]
    n = res[res.model == NEW].set_index("seed")[m].loc[seeds]
    d = n - b
    t = ttest_rel(n, b).statistic if len(seeds) > 1 and d.std() > 0 else np.nan
    better = (d < 0).sum() if m.startswith("dseq") else (d > 0).sum()
    lines.append(f"{m:22s} {b.mean():9.4f} {n.mean():9.4f} {d.mean():+9.4f} {t:7.2f}  {better}/{len(seeds)}")
lines.append("spearman = within-aligner ranking (higher better); closer = % batches pick closer than SoP pick "
             "(higher better); dseq_pick = distance of the picked MSA (lower better)")
txt = "\n".join(lines)
print(txt)
(OUT / f"{BASE}__{NEW}.txt".replace("{al}", "AL")).write_text(txt + "\n")
