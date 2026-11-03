"""Family-level bootstrap (Galtier 2004 idea: MSAs/batches are not independent; resample FAMILIES).
Uses saved per-batch files from paper_metrics.py (read only), pairs BASE and NEW on the same seed
(same test families), then resamples test families with replacement (2,000 times).
Usage: python family_bootstrap.py model_d_hist model_e_learned_hist   -> results/bootstrap/<base>__<new>.txt"""
import glob, re, sys, numpy as np, pandas as pd
from pathlib import Path
base, new = sys.argv[1], sys.argv[2]; B = 2000
P = Path("results/paper_metrics")
def load(tag):
    out = {}
    for f in glob.glob(str(P / f"per_batch_{tag}_seed*.csv")) + glob.glob(str(P / f"per_batch_{tag}_seeds5-9_seed*.csv")):
        s = re.search(r"_seed(\d+)\.csv$", f).group(1); out[s] = pd.read_csv(f, dtype={"code1": str})
    return out
a, b = load(base), load(new); seeds = sorted(set(a) & set(b))
rows = []
for s in seeds:
    m = a[s].merge(b[s], on="code1", suffixes=("_b", "_n"))
    for _, r in m.iterrows():
        rows.append(dict(seed=s, fam=r.code1,
                         closer_b=float(r.pick_dseq_b < r.sop_pick_dseq_b), closer_n=float(r.pick_dseq_n < r.sop_pick_dseq_n),
                         dseq_b=r.pick_dseq_b, dseq_n=r.pick_dseq_n, r_b=r.r_model_b, r_n=r.r_model_n))
d = pd.DataFrame(rows)
fam = d.groupby("fam").mean(numeric_only=True)        # one value per family (averaged over the seeds it was tested in)
stats = {"closer than SoP, % (base)": lambda f: 100 * f.closer_b.mean(),
         "closer than SoP, % (new)": lambda f: 100 * f.closer_n.mean(),
         "closer than SoP, new - base (points)": lambda f: 100 * (f.closer_n - f.closer_b).mean(),
         "picked MSA d_seq, new - base (lower = better)": lambda f: (f.dseq_n - f.dseq_b).mean(),
         "per-batch Pearson, new - base": lambda f: (f.r_n - f.r_b).mean()}
rng = np.random.default_rng(0); idx = np.arange(len(fam))
boot = {k: [] for k in stats}
for _ in range(B):
    f = fam.iloc[rng.choice(idx, len(idx))]
    for k, g in stats.items(): boot[k].append(g(f))
lines = [f"{base} vs {new}: seeds {seeds}, {len(d)} test batches, {len(fam)} distinct families, {B} family resamples"]
for k, g in stats.items():
    v = np.array(boot[k]); lo, hi = np.percentile(v, [2.5, 97.5])
    extra = f"  P(new better) = {np.mean(v > 0) if 'Pearson' in k or 'points' in k else np.mean(v < 0):.3f}" if "new - base" in k else ""
    lines.append(f"  {k:48s} {g(fam):8.4f}   95% CI [{lo:.4f}, {hi:.4f}]{extra}")
out = Path("results/bootstrap"); out.mkdir(parents=True, exist_ok=True)
(out / f"{base}__{new}.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
