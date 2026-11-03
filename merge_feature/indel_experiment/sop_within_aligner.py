"""Ranking of the default SoP score inside each aligner, on the same test families as the models (Table 4, first row).

For every family x aligner: Spearman(SoP, -d_seq) (higher SoP = better MSA, so -d_seq). Then the mean over the
test families of each seed (taken from per_batch_model_d_seed*.csv), and the means over 10, 5 and 3 seeds,
which match the seeds of Model 2, Model 1 and the random forest.

Inputs: the data/orthomam_features_w_aligner_090426.csv, results/paper_metrics/per_batch_model_d_seed*.csv
Writes results/aligner/sop_within_aligner_test.csv
"""
import glob, re, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

LAB = Path(__file__).resolve().parents[3]
S, T = "sp_BLOSUM62_GO_-10_GE_-0.5", "dseq_from_true"
d = pd.read_csv(LAB / "the data/orthomam_features_w_aligner_090426.csv", usecols=["code1", "code", "aligner", T, S],
                dtype={"code1": str, "code": str, "aligner": str})
d = d[d.aligner.isin(["mafft", "prank", "muscle", "baliphy"]) & ~d.code.str.startswith("MSA.")]   # alternatives only
d[S], d[T] = pd.to_numeric(d[S], errors="coerce"), pd.to_numeric(d[T], errors="coerce")
d = d.dropna()

fam_rho = {}   # (family, aligner) -> Spearman of SoP (higher = better) with accuracy
for (f, a), g in d.groupby(["code1", "aligner"]):
    fam_rho[(f, a)] = spearmanr(g[S], -g[T])[0]
fam_all = {f: spearmanr(g[S], -g[T])[0] for f, g in d.groupby("code1")}

rows = []
for p in sorted(glob.glob("results/paper_metrics/per_batch_model_d_seed*.csv")):
    seed = re.search(r"seed(\d+)", p).group(1)
    fams = pd.read_csv(p, dtype={"code1": str}).code1   # test families of this seed
    r = {"seed": seed, "n_test_families": len(fams), "spearman_all": np.nanmean([fam_all.get(f, np.nan) for f in fams])}
    for a in ["mafft", "prank", "muscle", "baliphy"]:
        r[f"spearman_{a}"] = np.nanmean([fam_rho.get((f, a), np.nan) for f in fams])
    rows.append(r)
res = pd.DataFrame(rows)

allfam = {"seed": "all 340 families", "n_test_families": len(fam_all), "spearman_all": np.nanmean(list(fam_all.values())),
          **{f"spearman_{a}": np.nanmean([v for (f, b), v in fam_rho.items() if b == a]) for a in ["mafft", "prank", "muscle", "baliphy"]}}
seeds3 = res[res.seed.isin(["12345", "1", "2"])].mean(numeric_only=True)
seeds5 = res[res.seed.isin(["12345", "1", "2", "3", "4"])].mean(numeric_only=True)
out = pd.concat([res, pd.DataFrame([{"seed": "MEAN 10 seeds (Model 2)", **res.mean(numeric_only=True)},
                                    {"seed": "MEAN seeds 12345,1-4 (Model 1)", **seeds5},
                                    {"seed": "MEAN seeds 12345,1,2 (RF)", **seeds3}, allfam])]).round(3)
Path("results/aligner").mkdir(parents=True, exist_ok=True)
out.to_csv("results/aligner/sop_within_aligner_test.csv", index=False)
print(out.to_string(index=False))
