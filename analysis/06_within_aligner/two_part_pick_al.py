"""
Two-stage pipeline (report 4.6, Table 5, Figure 11):
  Stage 1: the normal Model 2 (e.g. model_d_cons_hist) chooses the aligner = the aligner of its own top pick.
  Stage 2: a within-aligner model picks the MSA inside that aligner.
A within tag may contain {al} (one model per aligner, e.g. model_d_cons_wa_{al}only_hybrid_weighted_ranknet_hist):
the 4 per-aligner prediction files of a seed are merged (only seeds with all 4). Scores of different aligners are never
compared with each other, so separate models per aligner are fine here.

Usage: python two_part_pick_al.py NORMAL WITHIN_A [WITHIN_B ...]
Prints the normal Model 2, the SoP pick and every pipeline on the same seeds, and paired t-tests
(each pipeline vs normal, and each pipeline vs the first pipeline WITHIN_A). |t| > 2.26 for 10 seeds, 2.78 for 5.
Writes results/within_aligner/pipeline_<normal>__<within...>.csv / .txt
(two_part_pick.py is the first version, with one within-aligner model for all aligners.)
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
BALI = next((p for p in (LAB / "the data" / "balibase_features_w_aligner_090426.csv",
                         LAB / "csv" / "the data" / "balibase_features_w_aligner_090426.csv") if p.exists()), None)
ALIGNERS = ["mafft", "prank", "muscle", "baliphy"]
OUT = Path("results/within_aligner")
OUT.mkdir(parents=True, exist_ok=True)
truth = pd.concat([pd.read_csv(f, usecols=["code1", "code", TRUE, SOP, "aligner"],
                               dtype={"code1": str, "code": str, "aligner": str})
                   for f in (LAB / "csv" / "Model_D.csv", BALI)],
                  ignore_index=True).dropna()


def files(tag):
    """seed -> list of prediction files ({al} tags give the 4 per-aligner files)"""
    if "{al}" in tag:
        per = [files(tag.replace("{al}", a)) for a in ALIGNERS]
        common = set.intersection(*[set(p) for p in per])
        return {s: sum((p[s] for p in per), []) for s in common}
    out = {}
    for f in glob.glob(f"models/{tag}_seed*/prediction_DL_*_mode1_dseq_from_true.csv"):
        m = re.search(rf"models/{re.escape(tag)}_seed(\d+)/", f)
        if m:
            out[int(m.group(1))] = [f]
    return out


def load(fs):
    p = pd.concat([pd.read_csv(f, dtype={"code1": str, "code": str})[["code1", "code", PRED]] for f in fs],
                  ignore_index=True)
    return p.drop_duplicates(["code1", "code"])


def score(normal, withins):
    df = truth.merge(normal.rename(columns={PRED: "p_norm"}), on=["code1", "code"])
    for k, w in enumerate(withins):
        df = df.merge(w.rename(columns={PRED: f"p_w{k}"}), on=["code1", "code"])
    rows = []
    for fam, g in df.groupby("code1"):
        y, sp, al = g[TRUE].to_numpy(), g[SOP].to_numpy(), g["aligner"].to_numpy()
        i_norm, i_sop = g["p_norm"].to_numpy().argmin(), sp.argmax()
        idx = np.flatnonzero(al == al[i_norm])                       # stage 1: aligner of the normal model's pick
        row = {"dseq_sop": y[i_sop], "dseq_best": y.min(), "dseq_normal": y[i_norm],
               "closer_normal": 100.0 * (y[i_norm] < y[i_sop]), "n_msas": len(y)}
        for k in range(len(withins)):
            i = idx[g[f"p_w{k}"].to_numpy()[idx].argmin()]           # stage 2: best inside that aligner
            row[f"dseq_pipe{k}"] = y[i]
            row[f"closer_pipe{k}"] = 100.0 * (y[i] < y[i_sop])
        rows.append(row)
    r = pd.DataFrame(rows).mean()
    r["n_batches"] = len(rows)
    return r


normal_tag, within_tags = sys.argv[1], sys.argv[2:]
fn, fw = files(normal_tag), [files(t) for t in within_tags]
seeds = sorted(set(fn).intersection(*[set(f) for f in fw]))
if not seeds:
    sys.exit(f"no common seeds: {normal_tag} {sorted(fn)} " + " ".join(f"{t} {sorted(f)}" for t, f in zip(within_tags, fw)))
res = pd.DataFrame({s: score(load(fn[s]), [load(f[s]) for f in fw]) for s in seeds}).T
res.index.name = "seed"
name = f"pipeline_{normal_tag}__" + "__".join(within_tags)
name = name.replace("{al}", "AL")[:200]
res.to_csv(OUT / f"{name}.csv")

L = [f"Stage 1 = {normal_tag} chooses the aligner; stage 2 = within-aligner model picks the MSA.",
     f"{len(seeds)} paired seeds {seeds}; {int(res.n_batches.iloc[0])} test MSA-batches per seed; "
     f"~{res.n_msas.mean():.0f} MSAs per batch",
     f"  SoP pick d_seq {res.dseq_sop.mean():.4f}   best possible d_seq {res.dseq_best.mean():.4f}",
     f"  normal Model 2:  d_seq {res.dseq_normal.mean():.4f}   closer than SoP {res.closer_normal.mean():.1f}%"]
for k, t in enumerate(within_tags):
    L.append(f"  pipeline {chr(65 + k)} [{t}]:  d_seq {res[f'dseq_pipe{k}'].mean():.4f}   "
             f"closer than SoP {res[f'closer_pipe{k}'].mean():.1f}%")
L.append("paired t-tests over seeds (d_seq: lower better; closer: higher better)")


def test(a, b, lab):
    for m, low in (("dseq", True), ("closer", False)):
        x, z = res[f"{m}_{b}"], res[f"{m}_{a}"]
        d = x - z
        t = ttest_rel(x, z).statistic if d.std() > 0 else np.nan
        better = int((d < 0).sum()) if low else int((d > 0).sum())
        L.append(f"  {lab:28s} {m:7s} diff {d.mean():+.4f}  t={t:6.2f}  better {better}/{len(seeds)}")


for k in range(len(within_tags)):
    test("normal", f"pipe{k}", f"pipeline {chr(65 + k)} vs normal")
for k in range(1, len(within_tags)):
    test("pipe0", f"pipe{k}", f"pipeline {chr(65 + k)} vs A")
txt = "\n".join(L)
print(txt)
(OUT / f"{name}.txt").write_text(txt + "\n")
