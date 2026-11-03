"""
Scores every trained run with the same measures and names as the paper
(Serok et al. 2026, "A deep learning-based score to evaluate multiple sequence alignments").
The "success rate" of the report = closer_than_SoP_%.

Paper metrics (test MSA-batches only):
  Model 2 - "pick-the-best-MSA": in each MSA-batch the model selects one MSA (lowest
            predicted score). It is compared with the MSA selected by the SoP score
            (highest sp_BLOSUM62_GO_-10_GE_-0.5 = BLOSUM62, gap open -10, gap extension -0.5)
            and with the default output of each aligner (MAFFT, PRANK, Muscle, BAli-Phy).
            "closer" = lower d_seq to the reference MSA. Reported as % of MSA-batches
            closer / tie / farther, + Chi-square test with df = 1 (closer vs farther, 50:50).
  Model 1 - per MSA-batch Pearson correlation with d_seq; "Model outperformed SoP" =
            % of MSA-batches where |r(model, d_seq)| > |r(SoP, d_seq)|.
Both are computed for every run (model1 and model2 configs).

Inputs: predictions of run_fair.py / run_history.py (models/<tag>_seed<seed>/),
csv/orthomam_first_model.csv (d_seq + SoP), the data/*_features_w_aligner_090426.csv
(d_seq of the default aligner MSAs). Writes results/paper_metrics/ (per_batch_<tag>_seed<seed>.csv
is the per-family input of family_bootstrap.py and equivalence_tests.py).

Usage:
  python paper_metrics.py                       # every run that has predictions
  python paper_metrics.py --compare model_d model_d_subst2pairs   # paired test on common seeds
"""
import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

LAB = Path(__file__).resolve().parents[3]          # .../lab
TRUTH_CSV = LAB / "csv" / "orthomam_first_model.csv"
DEFAULTS_CSV = LAB / "the data" / "orthomam_features_w_aligner_090426.csv"
BALIBASE_CSV = LAB / "the data" / "balibase_features_w_aligner_090426.csv"   # for the balibase_* runs
TRUE, SOP, PRED = "dseq_from_true", "sp_BLOSUM62_GO_-10_GE_-0.5", "predicted_score"
ALIGNERS = {"mafft": "MAFFT", "prank": "PRANK", "muscle": "Muscle", "baliphy": "BAli-Phy"}
OUT = Path("results/paper_metrics")


def load_truth():
    t = pd.read_csv(TRUTH_CSV, usecols=["code1", "code", TRUE, SOP], dtype={"code1": str, "code": str})
    t[TRUE] = pd.to_numeric(t[TRUE], errors="coerce")
    t[SOP] = pd.to_numeric(t[SOP], errors="coerce")
    b = pd.read_csv(BALIBASE_CSV, usecols=["code1", "code", TRUE, SOP], dtype={"code1": str, "code": str})
    t = pd.concat([t, b], ignore_index=True)   # family names never collide (numbers vs BBA/BBS)
    t[TRUE] = pd.to_numeric(t[TRUE], errors="coerce")
    t[SOP] = pd.to_numeric(t[SOP], errors="coerce")
    t = t.dropna(subset=[TRUE, SOP])
    d = pd.concat([pd.read_csv(DEFAULTS_CSV, usecols=["code1", "code", TRUE, "aligner"], dtype=str),
                   pd.read_csv(BALIBASE_CSV, usecols=["code1", "code", TRUE, "aligner"], dtype=str)], ignore_index=True)
    d = d[d["aligner"].isin(ALIGNERS) & d["code"].str.startswith("MSA.")]
    d[TRUE] = pd.to_numeric(d[TRUE], errors="coerce")
    defaults = d.pivot_table(index="code1", columns="aligner", values=TRUE, aggfunc="first")
    return t, defaults


def runs():
    """{tag: {seed: prediction_file}} for every run_fair.py output."""
    found = {}
    for f in glob.glob("models/*_seed*/prediction_DL_*_mode1_dseq_from_true.csv"):
        m = re.match(r"models/(.+)_seed(\d+)/", f)
        if m and not m.group(1).endswith("_quick"):
            tag = re.sub(r"_seeds\d+-\d+$", "", m.group(1))   # seeds 5-9 runs (--seeds) belong to the same model
            found.setdefault(tag, {})[int(m.group(2))] = f
    return found


def evaluate(truth, defaults, pred_file):
    p = pd.read_csv(pred_file, dtype={"code1": str, "code": str})
    df = truth.merge(p, on=["code1", "code"], how="inner")
    rows = []
    for fam, g in df.groupby("code1"):
        y, pr, sop = g[TRUE].to_numpy(), g[PRED].to_numpy(), g[SOP].to_numpy()
        pick = y[pr.argmin()]
        row = {"code1": fam, "n_msas": len(g), "pick_dseq": pick, "sop_pick_dseq": y[sop.argmax()],
               "best_dseq": y.min()}
        ok = np.ptp(y) > 0
        row["r_model"] = stats.pearsonr(pr, y)[0] if ok and np.ptp(pr) > 0 else np.nan
        row["r_sop"] = stats.pearsonr(sop, y)[0] if ok and np.ptp(sop) > 0 else np.nan
        for a in ALIGNERS:
            row[f"{a}_dseq"] = defaults.at[fam, a] if fam in defaults.index and a in defaults.columns else np.nan
        rows.append(row)
    fam = pd.DataFrame(rows)

    def cmp(other):
        o = fam[other]
        valid = o.notna()
        closer = (fam["pick_dseq"] < o)[valid].sum()
        farther = (fam["pick_dseq"] > o)[valid].sum()
        n = int(valid.sum())
        tie = n - closer - farther
        p = stats.chisquare([closer, farther]).pvalue if closer + farther > 0 else np.nan
        return n, 100 * closer / n, 100 * tie / n, 100 * farther / n, p

    s = {"n_batches": len(fam)}
    for key, col in [("SoP", "sop_pick_dseq")] + [(v, f"{k}_dseq") for k, v in ALIGNERS.items()]:
        n, c, t, f, p = cmp(col)
        s[f"closer_than_{key}_%"], s[f"tie_{key}_%"], s[f"farther_than_{key}_%"] = c, t, f
        s[f"chi2_p_{key}"] = p
    both = fam[["r_model", "r_sop"]].dropna()
    s["model1_outperformed_SoP_%"] = 100 * (both["r_model"].abs() > both["r_sop"].abs()).mean()
    s["mean_batch_pearson_model"] = fam["r_model"].mean()
    s["mean_batch_pearson_SoP"] = fam["r_sop"].mean()
    s["mean_pick_dseq"] = fam["pick_dseq"].mean()
    return s, fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "NEW"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    truth, defaults = load_truth()
    allruns = runs()
    tags = args.compare if args.compare else sorted(allruns)
    per_run = []
    for tag in tags:
        if tag not in allruns:
            sys.exit(f"no predictions for {tag}")
        for seed, f in sorted(allruns[tag].items()):
            s, fam = evaluate(truth, defaults, f)
            s.update(tag=tag, seed=seed)
            per_run.append(s)
            fam.to_csv(OUT / f"per_batch_{tag}_seed{seed}.csv", index=False)
    runs_df = pd.DataFrame(per_run)
    main_cols = ["closer_than_SoP_%", "tie_SoP_%", "farther_than_SoP_%", "closer_than_MAFFT_%",
                 "closer_than_PRANK_%", "closer_than_Muscle_%", "closer_than_BAli-Phy_%",
                 "model1_outperformed_SoP_%", "mean_batch_pearson_model", "mean_pick_dseq"]

    if args.compare:
        base, new = args.compare
        a = runs_df[runs_df.tag == base].set_index("seed")
        b = runs_df[runs_df.tag == new].set_index("seed")
        seeds = sorted(set(a.index) & set(b.index))
        print(f"{new} vs {base}  (paired, {len(seeds)} common seeds: {seeds})")
        print(f"{'metric':32s}{base[:11]:>12s}{new[:11]:>12s}{'diff':>9s}{'t':>8s}{'p':>8s}  new better")
        for c in main_cols:
            x, y = a.loc[seeds, c], b.loc[seeds, c]
            d = y - x
            t, p = stats.ttest_rel(y, x) if d.std() > 0 else (np.nan, np.nan)
            lower_is_better = c.startswith(("farther", "mean_pick"))
            better = "-" if c.startswith("tie") else f"{int(((d < 0) if lower_is_better else (d > 0)).sum())}/{len(seeds)}"
            print(f"{c:32s}{x.mean():12.3f}{y.mean():12.3f}{d.mean():+9.3f}{t:8.2f}{p:8.3f}  {better}")
        runs_df.to_csv(OUT / f"compare_{base}__{new}.csv", index=False)
        return

    runs_df.to_csv(OUT / "paper_metrics_per_run.csv", index=False)
    summary = runs_df.groupby("tag")[main_cols + ["chi2_p_SoP"]].agg(["mean", "std"])
    summary.insert(0, ("n_seeds", ""), runs_df.groupby("tag").size())
    summary.to_csv(OUT / "paper_metrics_summary.csv")
    pd.set_option("display.width", 250, "display.max_columns", 50)
    show = runs_df.groupby("tag")[main_cols].mean().round(2)
    show.insert(0, "n_seeds", runs_df.groupby("tag").size())
    print(show.to_string())
    print(f"\nwritten: {OUT}/paper_metrics_per_run.csv, paper_metrics_summary.csv, per_batch_*.csv")


if __name__ == "__main__":
    main()
