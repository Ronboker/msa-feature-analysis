"""Report 4.1.3 (first bullet) + Section 5 item 5.

Result: The best MSA of a family is BAli-Phy's in 99.7% of simulated families (339/340); empirical: Muscle 68%, MAFFT 25%, BAli-Phy 7%.

Reads: LAB1/csv/the data/*_features_w_aligner_090426.csv
Writes: report_scripts/results/best_msa_aligner.txt

Run: python r4_1_3_best_msa_aligner.py            (analysis only, uses the saved runs)
     python r4_1_3_best_msa_aligner.py --retrain  (also repeats the trainings; hours)
"""
from _run import *

import pandas as pd
out = []
for ds, name in [("orthomam", "Simulated"), ("balibase", "Empirical")]:
    d = pd.read_csv(LAB1 / "csv" / "the data" / f"{ds}_features_w_aligner_090426.csv", usecols=["code1", "aligner", "dseq_from_true"])
    d = d[d.aligner.str.upper() != "TRUE"]                      # OrthoMaM also holds the true MSA itself
    best = d.loc[d.groupby("code1").dseq_from_true.idxmin()]     # one best MSA per family
    share = best.aligner.value_counts(normalize=True).mul(100).round(1)
    out.append(f"{name}: {best.code1.nunique()} families, aligner of the best MSA (%): " + ", ".join(f"{a} {v}" for a, v in share.items()))
    top = d[d.dseq_from_true <= d.groupby("code1").dseq_from_true.transform(lambda x: x.quantile(0.01))]
    out.append(f"  share of each aligner among the best 1% MSAs of each family (%): " + ", ".join(f"{a} {v}" for a, v in top.aligner.value_counts(normalize=True).mul(100).round(1).items()))
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "best_msa_aligner.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
