"""Averages the backward-elimination runs over the 5 split seeds (after the cluster runs, on the Mac).

For each of the 22 runs (dataset x feature set x aligner):
  * curve: mean and SD over seeds of the validation and test within-MSA-batch Spearman at every number of features;
  * full: the value with all features (round 0), the baseline every point is compared with;
  * smallest number of features whose mean validation Spearman is not lower than the full set by more than TOL
    (default 0.005, about the seed-to-seed SD), and the test Spearman there;
  * how often each feature is still in the model at that number of features (out of 5 seeds) - stable features = 5/5.
Reads results/<dataset>_<variant>_<aligner>_seed<s>/history.csv and all_features.txt.
Writes aggregate/curves.csv, aggregate/summary.csv, aggregate/retention_<run>.csv, aggregate/curves.png.
Usage: python aggregate_sbfe.py [--results results] [--tol 0.005]
"""
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd


def kept_at(hist, feats, k, key):
    """features still in the model when k units are left; a removed group unit removes all its columns"""
    gone = {u for r in hist.loc[hist[key] > k, "removed"].dropna() for u in str(r).split("|") if u}
    def unit(f):
        if len(f) == 3 and f[1] == "_":
            return "pairs_gap21" if "-" in f else "pairs_aa210"
        return f
    return [f for f in feats if f not in gone and unit(f) not in gone]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--tol", type=float, default=0.005)
    a = ap.parse_args()
    out = Path("aggregate"); out.mkdir(exist_ok=True)
    runs = {}
    for d in sorted(Path(a.results).glob("*_seed*")):
        m = re.match(r"(.+)_seed(\d+)$", d.name)
        if (d / "history.csv").exists():
            runs.setdefault(m.group(1), []).append(d)
    curves, summary = [], []
    for run, dirs in runs.items():
        H = {d: pd.read_csv(d / "history.csv") for d in dirs}
        key = "n_units" if all("n_units" in h for h in H.values()) else "n_features"   # units = features or pair groups
        n_common = sorted(set.intersection(*[set(h[key]) for h in H.values()]), reverse=True)
        for n in n_common:   # n = number of units left (features, or pair groups counted as one)
            v = [h.loc[h[key] == n, "val_spearman"].iloc[0] for h in H.values()]
            t = [h.loc[h[key] == n, "test_spearman"].iloc[0] for h in H.values()]
            curves.append(dict(run=run, seeds=len(dirs), n_features=n, val_mean=np.mean(v), val_sd=np.std(v, ddof=1) if len(v) > 1 else np.nan,
                               test_mean=np.mean(t), test_sd=np.std(t, ddof=1) if len(t) > 1 else np.nan))
        c = pd.DataFrame([r for r in curves if r["run"] == run])
        full = c.iloc[0]
        ok = c[c.val_mean >= full.val_mean - a.tol]
        k = int(ok.n_features.min())
        feats = (dirs[0] / "all_features.txt").read_text().split()
        counts = pd.Series(0, index=feats)
        for d, h in H.items():
            counts[kept_at(h, feats, k, key)] += 1
        counts.sort_values(ascending=False).rename("seeds_kept").to_csv(out / f"retention_{run}.csv")
        finished = sum((d / "summary.json").exists() for d in dirs)
        summary.append(dict(run=run, seeds=len(dirs), finished=finished, full_features=int(full.n_features),
                            full_val=full.val_mean, full_test=full.test_mean, smallest_n_within_tol=k,
                            val_at_n=float(c.loc[c.n_features == k, "val_mean"].iloc[0]),
                            test_at_n=float(c.loc[c.n_features == k, "test_mean"].iloc[0]),
                            features_kept_in_all_seeds=int((counts == len(dirs)).sum())))
    pd.DataFrame(curves).to_csv(out / "curves.csv", index=False)
    s = pd.DataFrame(summary)
    s.to_csv(out / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.to_string(index=False))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        C = pd.DataFrame(curves)
        fig, axes = plt.subplots(len(runs) // 4 + 1, 4, figsize=(16, 3 * (len(runs) // 4 + 1)), squeeze=False)
        for ax, (run, g) in zip(axes.flat, C.groupby("run")):
            ax.plot(g.n_features, g.test_mean, color="#2E5F99"); ax.fill_between(g.n_features, g.test_mean - g.test_sd, g.test_mean + g.test_sd, alpha=.25, color="#2E5F99")
            ax.axhline(g.test_mean.iloc[0], ls=":", color="grey"); ax.invert_xaxis(); ax.set_title(run, fontsize=9)
        fig.tight_layout(); fig.savefig(out / "curves.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
