"""
Does the model judge MSA quality, or does it mostly recognise which aligner made the MSA? (report 4.1.3)

Every MSA-batch holds alternative MSAs from 4 aligners (MAFFT, PRANK, Muscle, BAli-Phy; ~400 each).
For every test MSA-batch and every trained run (existing predictions - no training):
  1. within-aligner ranking: Spearman(prediction, d_seq) computed separately inside each aligner's MSAs
     -> does the model rank MSAs of the same aligner, or only separate aligners from each other?
  2. aligner share of variance (eta^2): how much of the variation inside a batch is explained by
     the aligner label - for the true d_seq and for the prediction. If the prediction is much higher than
     the truth, the model leans on the aligner more than the data justifies (report: 54% vs 81-83%).
  3. which aligner the picked MSA comes from: model pick vs SoP pick vs the truly best MSA,
     and % batches where the pick's aligner = the best MSA's aligner.
  4. pick-the-best inside each aligner (paper method restricted to one aligner's MSAs):
     % batches where the model's pick is closer to the reference than the SoP pick of the same aligner.
Writes results/aligner/*.csv (results/aligner_balibase/ with --dataset balibase)
Usage: python aligner_analysis.py [--dataset balibase]
"""
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LAB = Path(__file__).resolve().parents[3]
TRUTH = LAB / "csv" / "orthomam_first_model.csv"
ALIGN = LAB / "the data" / "orthomam_features_w_aligner_090426.csv"
TRUE, SOP, PRED = "dseq_from_true", "sp_BLOSUM62_GO_-10_GE_-0.5", "predicted_score"
ALIGNERS = ["mafft", "prank", "muscle", "baliphy"]
SETS = {"baseline_only": "OrthoMaM", "merged_features": "Merged", "model_a": "Model A",
        "model_b": "Model B", "model_c": "Model C", "model_d": "Model D"}
import sys
BALI = "--dataset" in sys.argv and sys.argv[sys.argv.index("--dataset") + 1] == "balibase"
if BALI:
    TRUTH = ALIGN = LAB / "the data" / "balibase_features_w_aligner_090426.csv"
    SETS = {"balibase_d": "BAliBASE D", "balibase_e": "BAliBASE E", "balibase_e_learned": "BAliBASE E-LearnedSoP"}
OUT = Path("results/aligner_balibase" if BALI else "results/aligner")
OUT.mkdir(parents=True, exist_ok=True)

t = pd.read_csv(TRUTH, usecols=["code1", "code", TRUE, SOP], dtype={"code1": str, "code": str})
t[TRUE] = pd.to_numeric(t[TRUE], errors="coerce")
t[SOP] = pd.to_numeric(t[SOP], errors="coerce")
a = pd.read_csv(ALIGN, usecols=["code1", "code", "aligner"], dtype=str)
truth = t.dropna().merge(a, on=["code1", "code"], how="left")
truth = truth[truth["aligner"].isin(ALIGNERS)]


def eta2(values, groups):
    """share of the spread of values that the groups explain: sum n_g (mean_g - mean)^2 / sum (v - mean)^2"""
    v = pd.Series(values)
    g = pd.Series(groups)
    tot = ((v - v.mean()) ** 2).sum()
    if tot == 0:
        return np.nan
    between = sum(len(x) * (x.mean() - v.mean()) ** 2 for _, x in v.groupby(g.values))
    return between / tot


def evaluate(pred_file):
    p = pd.read_csv(pred_file, dtype={"code1": str, "code": str})
    df = truth.merge(p, on=["code1", "code"], how="inner")
    rows = []
    for fam, g in df.groupby("code1"):
        y, pr = g[TRUE].to_numpy(), g[PRED].to_numpy()
        al = g["aligner"].to_numpy()
        r = {"code1": fam,
             "best_aligner": al[y.argmin()], "pick_aligner": al[pr.argmin()], "sop_aligner": al[g[SOP].to_numpy().argmax()],
             "eta2_true": eta2(y, al), "eta2_pred": eta2(-pr, al),
             "spearman_all": spearmanr(pr, y)[0]}
        for x in ALIGNERS:
            m = al == x
            if m.sum() > 2:
                r[f"spearman_{x}"] = spearmanr(pr[m], y[m])[0]
                ys, ps, ss = y[m], pr[m], g[SOP].to_numpy()[m]
                r[f"closer_than_sop_{x}"] = float(ys[ps.argmin()] < ys[ss.argmax()])
                r[f"tie_sop_{x}"] = float(ys[ps.argmin()] == ys[ss.argmax()])
        rows.append(r)
    return pd.DataFrame(rows)


per_run = []
EXTRA_SETS = {  # extra runs: Random Forest, Optuna-tuned networks, Model D with pairs instead of the 12 SoP
    "Model 2 RF": {f"{k}_rf": v for k, v in SETS.items()},
    "Model 2 Optuna": {"model_d_tuned": "Model D", "model_a_tuned": "Model A", "model_d_subst2pairs_tuned": "Model D-12+pairs"},
}
GROUPS = [("", "Model 2", SETS), ("_model1", "Model 1", SETS),
          ("", "Model 2", {"model_d_subst2pairs": "Model D-12+pairs"})] + [("", c, d) for c, d in EXTRA_SETS.items()]
if BALI:   # run_history.py tags: <name>_hist (Model 2), <name>_model1_hist (Model 1), run_rf.py: <name>_rf
    GROUPS = [("_hist", "Model 2", SETS), ("_model1_hist", "Model 1", SETS), ("_rf", "Model 2 RF", SETS)]
for tag_glob, config, sets in GROUPS:
    for key, label in sets.items():
        files = sorted(set(glob.glob(f"models/{key}{tag_glob}_seed*/prediction_DL_*_mode1_dseq_from_true.csv")
                       + glob.glob(f"models/{key}{tag_glob}_seeds5-9_seed*/prediction_DL_*_mode1_dseq_from_true.csv")))   # set: the first pattern also matches seeds5-9 dirs
        for f in files:
            seed = int(re.search(r"_seed(\d+)/", f).group(1))
            fam = evaluate(f)
            s = {"config": config, "set": label, "seed": seed, "n_batches": len(fam),
                 "spearman_all": fam["spearman_all"].mean(),
                 "eta2_true": fam["eta2_true"].mean(), "eta2_pred": fam["eta2_pred"].mean(),
                 "pick_aligner_matches_best_%": 100 * (fam["pick_aligner"] == fam["best_aligner"]).mean(),
                 "sop_aligner_matches_best_%": 100 * (fam["sop_aligner"] == fam["best_aligner"]).mean()}
            for x in ALIGNERS:
                s[f"spearman_{x}"] = fam[f"spearman_{x}"].mean()
                s[f"closer_than_sop_{x}_%"] = 100 * fam[f"closer_than_sop_{x}"].mean()
                s[f"best_from_{x}_%"] = 100 * (fam["best_aligner"] == x).mean()
                s[f"pick_from_{x}_%"] = 100 * (fam["pick_aligner"] == x).mean()
                s[f"sop_pick_from_{x}_%"] = 100 * (fam["sop_aligner"] == x).mean()
            per_run.append(s)
            print(f"{config} {label} seed {seed}: done", flush=True)

runs = pd.DataFrame(per_run)
runs.to_csv(OUT / "aligner_per_run.csv", index=False)
order = list(SETS.values()) + ["Model D-12+pairs"]
CONFIGS = ["Model 2", "Model 1", "Model 2 Optuna", "Model 2 RF"]
summ = runs.groupby(["config", "set"]).mean(numeric_only=True).drop(columns="seed")
summ.insert(0, "n_seeds", runs.groupby(["config", "set"]).size())
summ = summ.reindex([(c, s) for c in CONFIGS for s in order if (c, s) in summ.index])
summ.to_csv(OUT / "aligner_summary.csv")
pd.set_option("display.width", 250, "display.max_columns", 40)
for title, cols in [
    ("Ranking inside each aligner (Spearman, mean over test MSA-batches)",
     ["n_seeds", "spearman_all"] + [f"spearman_{x}" for x in ALIGNERS]),
    ("Share of within-batch variance explained by the aligner (eta^2)", ["eta2_true", "eta2_pred"]),
    ("Which aligner the picked MSA comes from (%)",
     [f"best_from_{x}_%" for x in ALIGNERS] + [f"pick_from_{x}_%" for x in ALIGNERS] + ["pick_aligner_matches_best_%", "sop_aligner_matches_best_%"]),
    ("Pick-the-best inside each aligner: closer than that aligner's SoP pick (%)",
     [f"closer_than_sop_{x}_%" for x in ALIGNERS]),
]:
    print(f"\n=== {title} ===")
    print(summ[cols].round(3).to_string())

# which model is best for which aligner (within-aligner Spearman), per configuration
print("\n=== Best set per aligner (highest within-aligner Spearman) ===")
best = []
for c in CONFIGS:
    if c not in summ.index.get_level_values(0):
        continue
    sub = summ.loc[c]
    for x in ALIGNERS:
        col = f"spearman_{x}"
        best.append({"config": c, "aligner": x, "best set": sub[col].idxmax(), "spearman": round(sub[col].max(), 3),
                     "Model D": round(sub[col].get("Model D", np.nan), 3), "Model A": round(sub[col].get("Model A", np.nan), 3)})
best = pd.DataFrame(best)
best.to_csv(OUT / "aligner_best_set.csv", index=False)
print(best.to_string(index=False))
