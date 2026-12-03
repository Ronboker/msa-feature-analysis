"""P-values for every network comparison in the report (paired t-test over seeds).

Reads only saved results (per_batch_<tag>_seed<s>.csv and results/within_aligner/*.csv).
Writes report_scripts/pvalues/network_pvalues.csv. Changes nothing else.
"""
import glob, os, re, sys
import numpy as np, pandas as pd
from scipy.stats import ttest_rel

IE = os.path.join(os.path.dirname(__file__), "../../merge_feature/indel_experiment/results")
PM, WA = f"{IE}/paper_metrics", f"{IE}/within_aligner"

def perseed(tag):
    out = {}
    for f in glob.glob(f"{PM}/per_batch_{tag}_seed*.csv"):
        s = re.search(r"_seed(\d+)\.csv$", f).group(1)
        d = pd.read_csv(f)
        out[s] = {"success": 100 * (d.pick_dseq < d.sop_pick_dseq).mean(),
                  "pick_dseq": d.pick_dseq.mean(), "pearson": d.r_model.mean()}
    return out

_wa = None
def wa(tag):
    global _wa
    if _wa is None:
        _wa = pd.concat([pd.read_csv(f) for f in glob.glob(f"{WA}/*.csv")
                         if "pipeline" not in f and "two_part" not in f and "quick" not in f], ignore_index=True)
    d = _wa[_wa.model == tag].drop_duplicates("seed")
    return {str(r.seed): {f"rho_{a}": r[f"spearman_{a}"] for a in ("mafft", "prank", "muscle", "baliphy")}
            for _, r in d.iterrows()}

def fair(tag):
    import json
    out = {}
    for f in (f"{IE}/{tag}_fair.json", f"{IE}/{tag}_seeds5-9_fair.json"):
        if os.path.exists(f):
            for r in json.load(open(f))["runs"]:
                out[str(r["random_state"])] = {"pearson_fair": r["pearson_r"]}
    return out

def merged(tag):
    a, b, c = perseed(tag), wa(tag), fair(tag)
    return {s: {**a.get(s, {}), **b.get(s, {}), **c.get(s, {})} for s in set(a) | set(b) | set(c)}

# (section/table row, data, base tag, new tag)
C = [
 ("T3 sim: D-NoSubSoP vs D", "sim", "model_d", "model_d_nosubst"),
 ("T3 sim: E vs D", "sim", "model_d", "model_d_subst2pairs"),
 ("T3 sim: E-NoGapSoP vs E", "sim", "model_d_subst2pairs", "model_d_unw2pairs"),
 ("T3 sim: A vs D", "sim", "model_d", "model_a"),
 ("T3 sim: E-LearnedSoP vs D", "sim", "model_d_hist", "model_e_learned_hist"),
 ("T3 sim: Model1 E raw vs D", "sim", "model_d_model1_hist", "model_d_subst2pairs_model1_hist"),
 ("T3 sim: Model1 E norm vs D", "sim", "model_d_model1_hist", "model_e_pairnorm_model1_hist"),
 ("T3 sim: D+cons vs D", "sim", "model_d_hist", "model_d_cons_hist"),
 ("T3 sim: E+cons vs D+cons", "sim", "model_d_cons_hist", "model_e_cons_hist"),
 ("T6 sim: B vs B_total (network)", "sim", "model_b_total_hist", "model_b_hist"),
 ("T3 emp: D-NoSubSoP vs D", "emp", "balibase_d_hist", "balibase_d_m12_hist"),
 ("T3 emp: E vs D", "emp", "balibase_d_hist", "balibase_e_hist"),
 ("T3 emp: A vs D", "emp", "balibase_d_hist", "balibase_a_hist"),
 ("T3 emp: B vs A", "emp", "balibase_a_hist", "balibase_b_hist"),
 ("T3 emp: B vs D", "emp", "balibase_d_hist", "balibase_b_hist"),
 ("T3 emp: E_gap21 vs D", "emp", "balibase_d_hist", "balibase_e_gap21_hist"),
 ("T3 emp: C_gap21 vs D", "emp", "balibase_d_hist", "balibase_c_gap21_hist"),
 ("T3 emp: C_gap21 vs B", "emp", "balibase_b_hist", "balibase_c_gap21_hist"),
 ("T3 emp: nostruct B vs D", "emp", "balibase_d_noguid_hist", "balibase_b_noguid_hist"),
 ("T3 emp: nostruct C_gap21 vs D", "emp", "balibase_d_noguid_hist", "balibase_c_gap21_noguid_hist"),
 ("T3 emp: D vs D_nostruct", "emp", "balibase_d_noguid_hist", "balibase_d_hist"),
 ("T3 emp: D+cons vs D", "emp", "balibase_d_hist", "balibase_d_cons_hist"),
 ("T3 emp: D_nostruct+cons vs D_nostruct", "emp", "balibase_d_noguid_hist", "balibase_d_cons_nostruct_hist"),
 ("T3 emp: D_nostruct+cons vs D", "emp", "balibase_d_hist", "balibase_d_cons_nostruct_hist"),
 ("T3 emp: D_nostruct+cons vs D+cons", "emp", "balibase_d_cons_hist", "balibase_d_cons_nostruct_hist"),
 ("T6 emp: B vs B_total (network)", "emp", "balibase_b_total_hist", "balibase_b_hist"),
 ("T4 step1: single-aligner minibatches", "sim", "model_d_hist", "model_d_wa_hist"),
 ("T4 step2: four models", "sim", "model_d_wa_hist", "model_d_wa_{al}only_hist"),
 ("T4 step3: + consistency", "sim", "model_d_wa_{al}only_hist", "model_d_cons_wa_{al}only_hist"),
 ("T4 step4: Kendall", "sim", "model_d_cons_wa_hist", "model_d_cons_wa_kendall_hist"),
 ("T4 step4: approx NDCG", "sim", "model_d_cons_wa_hist", "model_d_cons_wa_approx_ndcg_hist"),
 ("T4 emp step1", "emp", "balibase_d_hist", "balibase_d_wa_hist"),
]

rows = []
for name, data, base, new in C:
    A, B = merged(base), merged(new)
    seeds = sorted(set(A) & set(B))
    for m in ["success", "pick_dseq", "pearson", "pearson_fair", "rho_mafft", "rho_prank", "rho_muscle", "rho_baliphy"]:
        s2 = [s for s in seeds if m in A[s] and m in B[s] and pd.notna(A[s][m]) and pd.notna(B[s][m])]
        if len(s2) < 3:
            continue
        a = np.array([A[s][m] for s in s2]); b = np.array([B[s][m] for s in s2])
        d = b - a
        t, p = ttest_rel(b, a) if d.std() > 0 else (np.nan, 1.0)
        rows.append(dict(comparison=name, data=data, base=base, new=new, metric=m, n_seeds=len(s2),
                         base_mean=a.mean(), new_mean=b.mean(), diff=d.mean(), t=t, p=p,
                         new_better=int(((d < 0) if m == "pick_dseq" else (d > 0)).sum())))
# Table 5: two-stage pipeline vs Model 2 (d_seq of the chosen MSA)
T5 = [("T5 sim D", "two_part_model_d_hist__model_d_wa_hist.csv", "dseq_normal", "dseq_two_part"),
      ("T5 sim E", "two_part_model_d_subst2pairs_hist__model_d_subst2pairs_wa_hist.csv", "dseq_normal", "dseq_two_part"),
      ("T5 sim D+cons one model", "two_part_model_d_cons_hist__model_d_cons_wa_hist.csv", "dseq_normal", "dseq_two_part"),
      ("T5 sim full combination", "pipeline_model_d_cons_hist__model_d_cons_wa_hist__model_d_cons_wa_ALonly_hist__model_d_cons_wa_ALonly_hybrid_weighted_ranknet_hist.csv", "dseq_normal", "dseq_pipe2"),
      ("T5 emp D", "two_part_balibase_d_hist__balibase_d_wa_hist.csv", "dseq_normal", "dseq_two_part"),
      ("T5 emp E", "two_part_balibase_e_hist__balibase_e_wa_hist.csv", "dseq_normal", "dseq_two_part"),
      ("T5 emp full combination", "pipeline_balibase_d_cons_hist__balibase_d_cons_wa_ALonly_hist__balibase_d_cons_wa_ALonly_hybrid_weighted_ranknet_hist.csv", "dseq_normal", None)]
for name, f, a_, b_ in T5:
    d = pd.read_csv(f"{WA}/{f}")
    if b_ is None:
        b_ = [c for c in d.columns if c.startswith("dseq_pipe")][-1]
    t, p = ttest_rel(d[b_], d[a_])
    rows.append(dict(comparison=name, data=name.split()[1], base="Model 2", new="pipeline", metric="pick_dseq", n_seeds=len(d),
                     base_mean=d[a_].mean(), new_mean=d[b_].mean(), diff=(d[b_] - d[a_]).mean(), t=t, p=p,
                     new_better=int((d[b_] < d[a_]).sum())))
# Table 4 step 4: BAli-Phy regret (eval_baliphy.py, paired t over 10 seeds, df = 9)
from scipy.stats import t as tdist
for name, base_, new_, tval, bm, nm in [
        ("T4 step4: Kendall regret", "model_d_cons_wa_hist", "model_d_cons_wa_kendall_hist", -1.31, 0.3979, 0.3863),
        ("T4 step4: approx NDCG regret", "model_d_cons_wa_hist", "model_d_cons_wa_approx_ndcg_hist", -2.44, 0.3979, 0.3765),
        ("T4 step4: weighted RankNet regret", "model_d_cons_wa_baliphyonly_hist", "model_d_cons_wa_baliphyonly_weighted_ranknet_hist", -3.16, 0.3859, 0.3236),
        ("T4 step4: hybrid weighted RankNet regret", "model_d_cons_wa_baliphyonly_hist", "model_d_cons_wa_baliphyonly_hybrid_weighted_ranknet_hist", -3.49, 0.3859, 0.3114),
        ("T4 step4: weighted RankNet BAli-Phy rho", "model_d_cons_wa_baliphyonly_hist", "model_d_cons_wa_baliphyonly_weighted_ranknet_hist", -7.07, 0.6633, 0.6547),
        ("T4 step4: hybrid weighted RankNet BAli-Phy rho", "model_d_cons_wa_baliphyonly_hist", "model_d_cons_wa_baliphyonly_hybrid_weighted_ranknet_hist", -6.51, 0.6633, 0.6551)]:
    rows.append(dict(comparison=name, data="sim", base=base_, new=new_, metric="regret" if "regret" in name else "rho_baliphy", n_seeds=10,
                     base_mean=bm, new_mean=nm, diff=nm - bm, t=tval, p=2 * tdist.sf(abs(tval), 9), new_better=np.nan))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(os.path.dirname(__file__), "network_pvalues.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400)
print(out[["comparison", "metric", "n_seeds", "base_mean", "new_mean", "diff", "t", "p"]].round(4).to_string())
