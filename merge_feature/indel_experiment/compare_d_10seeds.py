"""Model D vs Model D + hydrophobic/polar groups over 10 seeds (first 5 from the earlier run + seeds 5-9).
Paired comparison: same seed = same train/val/test families, so the per-seed difference is fair."""
import json, os, statistics as st, math

def runs(*files):
    out = {}
    for f in files:
        if os.path.exists(f):
            for r in json.load(open(f))["runs"]:
                out[r["random_state"]] = r
        else:
            print(f"(missing {f})")
    return out

D  = runs("results/model_d_fair.json",    "results/model_d_seeds5-9_fair.json")
DH = runs("results/model_d_hp_fair.json", "results/model_d_hp_seeds5-9_fair.json")
seeds = sorted(set(D) & set(DH))
print(f"seeds compared: {len(seeds)} -> {seeds}\n")
for k in ["pearson_r", "avg_per_msa_corr", "top50_percentage", "val_loss"]:
    a = [D[s][k] for s in seeds]; b = [DH[s][k] for s in seeds]; d = [y - x for x, y in zip(a, b)]
    m, sd = st.mean(d), st.stdev(d); t = m / (sd / math.sqrt(len(d)))
    better = sum((x < 0) if k == "val_loss" else (x > 0) for x in d)
    print(f"{k:18s} D={st.mean(a):.4f}±{st.stdev(a):.4f}  D+hp={st.mean(b):.4f}±{st.stdev(b):.4f}  "
          f"diff={m:+.4f}  t={t:+.2f} (df={len(d)-1})  D+hp better in {better}/{len(d)} seeds")
print("\n|t| > 2.26 with 10 seeds (df=9) means p < 0.05 (two-sided paired t-test).")
