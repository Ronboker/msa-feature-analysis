"""P-values for the report checks that are not network-vs-network comparisons.
Reads only saved results; writes other_pvalues.csv (one row per test)."""
import os, json, glob
import numpy as np, pandas as pd
from scipy.stats import ttest_rel, wilcoxon, binomtest, norm
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "../..")
IE = f"{ROOT}/merge_feature/indel_experiment/results"
rows = []
def add(section, test, stat, p, n, note=""):
    rows.append(dict(section=section, test=test, statistic=stat, p=p, n=n, note=note))

# A + B: eta2 and within-aligner ranking vs SoP (Model 2 D, 10 seeds; Model 1 D, 5 seeds)
al = pd.read_csv(f"{IE}/aligner/aligner_per_run.csv")
sop = pd.read_csv(f"{IE}/aligner/sop_within_aligner_test.csv"); sop["seed"] = sop.seed.astype(str)
for cfg in ["Model 2", "Model 1"]:
    d = al[(al.config == cfg) & (al.set == "Model D")].copy(); d["seed"] = d.seed.astype(str)
    if cfg == "Model 2":
        t, p = ttest_rel(d.eta2_pred, d.eta2_true)
        add("4.1 eta2", f"{cfg}: eta2 predictions vs eta2 true", f"{d.eta2_pred.mean():.3f} vs {d.eta2_true.mean():.3f}, t={t:.2f}", p, len(d), "paired t over seeds")
    m = d.merge(sop, on="seed", suffixes=("", "_sop"))
    for a in ["mafft", "prank", "muscle", "baliphy"]:
        t, p = ttest_rel(m[f"spearman_{a}"], m[f"spearman_{a}_sop"])
        add("4.1 within-aligner vs SoP", f"{cfg} vs SoP, Spearman within {a}",
            f"{m[f'spearman_{a}'].mean():.3f} vs {m[f'spearman_{a}_sop'].mean():.3f}, t={t:.2f}", p, len(m), "paired t over seeds")

# C: gap enrichment in true BAliBASE alignments (per family E_x)
e = pd.read_csv(f"{IE}/gap_pairs/gap_enrichment_reference.csv")
CORE, LOOP = list("IVLFMWCYA"), list("GPSND")
for r in [c for c in e.columns if len(c) == 1]:
    x = e[r].dropna(); x = x[x != 1]
    k = int((x > 1).sum())
    add("4.4 gap enrichment", f"E_{r} differs from 1 (median {e[r].median():.2f})", f"{k}/{len(x)} families >1",
        binomtest(k, len(x), 0.5).pvalue, len(x), "two-sided sign test over families")
core, loop = e[CORE].mean(1), e[LOOP].mean(1)
add("4.4 gap enrichment", "loop vs core enrichment (per family)", f"median {loop.median():.2f} vs {core.median():.2f}",
    wilcoxon(loop, core).pvalue, len(e), "Wilcoxon signed-rank")

# D: share of gaps facing residue x vs d_seq (within family): sign test on % families with rho > 0
g = pd.read_csv(f"{IE}/gap_pairs/gap_pair_composition.csv")
for _, r in g.iterrows():
    k = int(round(r.pct_fam_pos / 100 * r.n_fam))
    add("4.4 gap share vs d_seq", f"{r.data}: {r.residue} ({r.group}) mean rho {r.mean_rho:+.3f}",
        f"{k}/{int(r.n_fam)} families rho>0", binomtest(k, int(r.n_fam), 0.5).pvalue, int(r.n_fam), "two-sided sign test")

# E: Ridge B vs B_total (bootstrap 95% CI -> normal-approximation p)
import re
for ds in ["emp", "sim"]:
    txt = open(f"{IE}/gap_pairs/ridge_b_vs_btotal_{ds}.txt").read()
    m = re.search(r"within family: ([+-][\d.]+)\s+95% CI \[([+-][\d.]+), ([+-][\d.]+)\]", txt)
    if m:
        d_, lo, hi = map(float, m.groups()); se = (hi - lo) / 3.92
        add("4.4 B vs B_total", f"Ridge {ds}: B - B_total within-family rho {d_:+.4f} [{lo:+.4f}, {hi:+.4f}]", "",
            2 * norm.sf(abs(d_) / se) if se > 0 else np.nan, 294 if ds == "emp" else 340, "from family-bootstrap CI")

# F: Boruta with Benjamini-Hochberg instead of Bonferroni (30 rounds)
def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]; return np.minimum(q, 1)
for ds in ["orthomam", "balibase"]:
    b = pd.read_csv(f"{ROOT}/analysis/02_feature_selection/results/boruta_{ds}_features.csv")
    pg = [binomtest(int(h), 30, 0.5, alternative="greater").pvalue for h in b.hits]
    q = bh(pg)
    add("4.2 Boruta", f"{ds}: features confirmed with BH q<0.05", f"{int((q < 0.05).sum())}/{len(b)} (Bonferroni: {int((b.status == 'confirmed').sum())})",
        np.nan, len(b), "binomial per feature, BH over features")

# G: PERMANOVA / PERMDISP (999 permutations, BH over 60 families)
pf = pd.read_csv(f"{ROOT}/analysis/01_eda_overlap_aligner/results/pcoa_many/per_family.csv").drop_duplicates("family")
for col, name in [("p", "PERMANOVA aligner effect"), ("disp_p", "PERMDISP dispersion differs")]:
    q = bh(pf[col])
    add("4.1 PERMANOVA", f"{name}: families with BH q<0.05", f"{int((q < 0.05).sum())}/{len(pf)}", q.max(), len(pf), "max BH q over families (999 permutations)")

# H: overfitting gap (train - validation within-family Pearson), paired over seeds
def gaps(tag):
    f = f"{IE}/{tag}.json"
    if not os.path.exists(f): return {}
    r = json.load(open(f))["runs"]
    return {s: v["train"]["avg_per_msa_corr"] - v["validation"]["avg_per_msa_corr"] for s, v in r.items()}
for base, new, lab in [("model_d_hist", "model_d_subst2pairs_hist", "E vs D"), ("model_d_subst2pairs_hist", "model_e_learned_hist", "E-LearnedSoP vs E"),
                       ("model_d_hist", "model_e_learned_hist", "E-LearnedSoP vs D"), ("model_d_hist", "model_c_hist", "C vs D")]:
    A, B = gaps(base), gaps(new); s = sorted(set(A) & set(B))
    if len(s) >= 3:
        a = np.array([A[x] for x in s]); b = np.array([B[x] for x in s]); t, p = ttest_rel(b, a)
        add("4.3 overfitting gap", f"{lab}: gap {b.mean():.4f} vs {a.mean():.4f}", f"t={t:.2f}", p, len(s), "paired t over seeds")
out = pd.DataFrame(rows); out.to_csv(os.path.join(HERE, "other_pvalues.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80); pd.set_option("display.max_rows", 200)
print(out.to_string())
