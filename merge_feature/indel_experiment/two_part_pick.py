"""
Two-part pick (idea from the bike-sharing notebook: count = casual + registered -> one model per part).
d_seq = aligner level in this family + deviation inside the aligner.
  Part 1: the NORMAL Model 2 (e.g. model_d_hist) chooses the aligner = the aligner of its own top pick.
  Part 2: the WITHIN-ALIGNER model (e.g. model_d_wa_hist) picks the best MSA inside that aligner.
Scored with the paper metric over ALL MSAs of the batch: % batches closer than the SoP pick, and d_seq of the pick.
No training - saved predictions only (same seeds = same test families).
Writes only new files: results/within_aligner/two_part_<normal>__<within>.csv
Usage: python two_part_pick.py NORMAL WITHIN [NORMAL2 WITHIN2 ...]
"""
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

LAB = Path(__file__).resolve().parents[3]
TRUE, SOP, PRED = "dseq_from_true", "sp_BLOSUM62_GO_-10_GE_-0.5", "predicted_score"
OUT = Path("results/within_aligner"); OUT.mkdir(parents=True, exist_ok=True)
truth = pd.concat([pd.read_csv(f, usecols=["code1", "code", TRUE, SOP, "aligner"],
                               dtype={"code1": str, "code": str, "aligner": str})
                   for f in (LAB / "csv" / "Model_D.csv", LAB / "the data" / "balibase_features_w_aligner_090426.csv")],
                  ignore_index=True).dropna()   # + BAliBASE (24 Oct)


def preds(tag):
    out = {}
    for f in glob.glob(f"models/{tag}_seed*/prediction_DL_*_mode1_dseq_from_true.csv"):
        m = re.search(rf"models/{re.escape(tag)}_seed(\d+)/", f)
        if m:
            out[int(m.group(1))] = pd.read_csv(f, dtype={"code1": str, "code": str})[["code1", "code", PRED]]
    return out


def score(normal, within):
    df = truth.merge(normal.rename(columns={PRED: "p_norm"}), on=["code1", "code"]) \
              .merge(within.rename(columns={PRED: "p_wa"}), on=["code1", "code"])
    rows = []
    for fam, g in df.groupby("code1"):
        y, sp = g[TRUE].to_numpy(), g[SOP].to_numpy()
        al = g["aligner"].to_numpy()
        i_norm = g["p_norm"].to_numpy().argmin()
        m = al == al[i_norm]                                   # part 1: aligner of the normal model's pick
        idx = np.flatnonzero(m)
        i_two = idx[g["p_wa"].to_numpy()[m].argmin()]          # part 2: best inside that aligner (within model)
        i_sop = sp.argmax()
        rows.append({"closer_normal": y[i_norm] < y[i_sop], "closer_two_part": y[i_two] < y[i_sop],
                     "dseq_normal": y[i_norm], "dseq_two_part": y[i_two], "dseq_best": y.min(),
                     "same_pick": i_two == i_norm})
    r = pd.DataFrame(rows).mean()
    for k in ("closer_normal", "closer_two_part", "same_pick"):
        r[k] *= 100
    return r


args = sys.argv[1:]
for normal_tag, within_tag in zip(args[::2], args[1::2]):
    pn, pw = preds(normal_tag), preds(within_tag)
    seeds = sorted(set(pn) & set(pw))
    res = pd.DataFrame({s: score(pn[s], pw[s]) for s in seeds}).T
    res.index.name = "seed"
    res.to_csv(OUT / f"two_part_{normal_tag}__{within_tag}.csv")
    print(f"\nPart 1 = {normal_tag} chooses the aligner, part 2 = {within_tag} picks inside it ({len(seeds)} seeds {seeds})")
    for a, b, lab in [("closer_normal", "closer_two_part", "% closer than SoP pick (higher better)"),
                      ("dseq_normal", "dseq_two_part", "d_seq of the pick (lower better)")]:
        t = ttest_rel(res[b], res[a]).statistic
        better = int((res[b] > res[a]).sum()) if a.startswith("closer") else int((res[b] < res[a]).sum())
        print(f"  {lab:42s} normal {res[a].mean():.4f}  two-part {res[b].mean():.4f}  diff {res[b].mean() - res[a].mean():+.4f}  t={t:.2f}  better {better}/{len(seeds)}")
    print(f"  same MSA picked in {res['same_pick'].mean():.1f}% of batches; best possible d_seq {res['dseq_best'].mean():.4f}")
