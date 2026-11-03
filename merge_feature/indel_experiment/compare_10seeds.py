"""Paired t-test of two models over 10 seeds (run_fair.py results).

Seeds 12345, 1-4 are in results/<name>_fair.json and seeds 5-9 in results/<name>_seeds5-9_fair.json.
The same seed gives the same train/validation/test families, so the difference per seed is fair,
and t = mean(diff) / (sd(diff) / sqrt(n)) is a paired t-test.

Usage: python compare_10seeds.py <base_name> <new_name>
       e.g. python compare_10seeds.py model_d model_d_subst2pairs
"""
import json, os, sys, statistics as st, math


def runs(name):
    """{seed: metrics} from both result files of one model"""
    out = {}
    for f in (f"results/{name}_fair.json", f"results/{name}_seeds5-9_fair.json"):
        if os.path.exists(f):
            for r in json.load(open(f))["runs"]:
                out[r["random_state"]] = r
        else:
            print(f"(missing {f})")
    return out


base, new = sys.argv[1], sys.argv[2]
A, B = runs(base), runs(new)
seeds = sorted(set(A) & set(B))
print(f"{new} vs {base}: {len(seeds)} paired seeds -> {seeds}\n")
for k in ["pearson_r", "avg_per_msa_corr", "top50_percentage", "val_loss"]:
    a = [A[s][k] for s in seeds]
    b = [B[s][k] for s in seeds]
    d = [y - x for x, y in zip(a, b)]
    m, sd = st.mean(d), st.stdev(d)
    t = m / (sd / math.sqrt(len(d)))
    better = sum((x < 0) if k == "val_loss" else (x > 0) for x in d)
    print(f"{k:18s} {base}={st.mean(a):.4f}±{st.stdev(a):.4f}  {new}={st.mean(b):.4f}±{st.stdev(b):.4f}  "
          f"diff={m:+.4f}  t={t:+.2f} (df={len(d)-1})  {new} better in {better}/{len(d)} seeds")

crit = {4: 2.78, 9: 2.26}.get(len(seeds) - 1)   # two-sided t critical values for p = 0.05
if crit:
    print(f"\n|t| > {crit} with {len(seeds)} seeds means p < 0.05 (two-sided paired t-test).")
