"""
Boruta check of the Model D features (a second, independent feature-selection test for report section 4.2).

Boruta (Kursa and Rudnicki 2010) asks, for every feature, whether a random forest finds it more useful
than random noise. In each round every feature gets a "shadow" copy with its values shuffled, a random
forest is trained on real + shadow features, and a feature scores a hit if its importance is above the best
shadow. After all rounds a binomial test splits the features into confirmed, rejected and tentative.

Setup, as close to Model 2 as possible:
  - features and the label (dseq_from_true) are rank-scaled inside each family (0 = lowest, 1 = highest)
  - Boruta runs on the training families only (80%, split by family), so the test families never take part
  - at the end a random forest on the confirmed features is compared with one on all features,
    by within-family Spearman on the test families

To keep it fast on the Mac, each family contributes a random sample of MSAs (--per-family).

Usage:
  python boruta_check.py --dataset orthomam
  python boruta_check.py --dataset balibase
Output: results/boruta_<dataset>.txt and results/boruta_<dataset>_features.csv (next to this script)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.ensemble import RandomForestRegressor

CSV = Path(__file__).resolve().parents[3] / "csv"   # LAB1/csv
FILES = {"orthomam": CSV / "Model_D.csv",
         "balibase": CSV / "balibase" / "BAliBASE_Model_D_cons_nostruct.csv"}   # the 3 cons_ columns are dropped below
NOT_FEATURES = {"code", "code1", "aligner", "ssp_from_true", "dseq_from_true", "dpos_from_true",
                "cons_respair", "cons_respair_gap", "cons_column"}
LABEL = "dseq_from_true"


def load(path, per_family, seed):
    """Read only a random sample of MSAs from every family (the full files do not fit in memory)."""
    families = pd.read_csv(path, usecols=["code1"])["code1"].values
    rng = np.random.default_rng(seed)
    keep = []
    for fam in np.unique(families):
        rows = np.where(families == fam)[0]
        keep.extend(rng.choice(rows, size=min(per_family, len(rows)), replace=False))
    keep = set(int(i) + 1 for i in keep)          # +1: line 0 is the header
    return pd.read_csv(path, skiprows=lambda i: i > 0 and i not in keep)


def rank_in_family(df, cols):
    """Model 2 scaling: rank each column inside its family and map the ranks to [0, 1]."""
    ranked = df.groupby("code1")[cols].rank(method="average")
    size = df.groupby("code1")[cols[0]].transform("size")
    return ((ranked - 1).div((size - 1).clip(lower=1), axis=0)).astype("float32")


def within_family_spearman(y, pred, families):
    rhos = [spearmanr(y[families == f], pred[families == f])[0] for f in np.unique(families)]
    return float(np.nanmean(rhos))


def boruta(X, y, rounds, seed):
    rng = np.random.default_rng(seed)
    hits = np.zeros(X.shape[1], dtype=int)
    for r in range(rounds):
        shadow = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
        forest = RandomForestRegressor(n_estimators=100, max_depth=12, max_features="sqrt",
                                       n_jobs=-1, random_state=seed + r)
        forest.fit(np.hstack([X, shadow]), y)
        imp = forest.feature_importances_
        real, best_shadow = imp[:X.shape[1]], imp[X.shape[1]:].max()
        hits += real > best_shadow
        print(f"round {r + 1}/{rounds}: {int((real > best_shadow).sum())} features above the best shadow", flush=True)
    return hits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=FILES, required=True)
    p.add_argument("--per-family", type=int, default=60)
    p.add_argument("--rounds", type=int, default=30)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    df = load(FILES[args.dataset], args.per_family, args.seed)
    features = [c for c in df.columns if c not in NOT_FEATURES]
    X_all = rank_in_family(df, features).fillna(0).values
    y_all = rank_in_family(df, [LABEL])[LABEL].values
    fam = df["code1"].values

    # split by family: Boruta only sees the training families
    rng = np.random.default_rng(args.seed)
    fams = rng.permutation(np.unique(fam))
    test_fams = set(fams[: int(0.2 * len(fams))])
    test = np.isin(fam, list(test_fams))
    print(f"{args.dataset}: {len(features)} features, {(~test).sum()} training MSAs, {test.sum()} test MSAs")

    hits = boruta(X_all[~test], y_all[~test], args.rounds, args.seed)

    # two-sided binomial test per feature, Bonferroni over the features
    alpha = 0.05 / len(features)
    status = []
    for h in hits:
        if binomtest(h, args.rounds, 0.5, alternative="greater").pvalue < alpha:
            status.append("confirmed")
        elif binomtest(h, args.rounds, 0.5, alternative="less").pvalue < alpha:
            status.append("rejected")
        else:
            status.append("tentative")
    table = pd.DataFrame({"feature": features, "hits": hits, "status": status}).sort_values("hits", ascending=False)

    # does the confirmed set predict as well as all features? (test families only)
    def test_rho(cols):
        idx = [features.index(c) for c in cols]
        forest = RandomForestRegressor(n_estimators=200, max_depth=12, max_features="sqrt",
                                       n_jobs=-1, random_state=args.seed)
        forest.fit(X_all[~test][:, idx], y_all[~test])
        return within_family_spearman(y_all[test], forest.predict(X_all[test][:, idx]), fam[test])

    confirmed = table.loc[table.status == "confirmed", "feature"].tolist()
    rho_all = test_rho(features)
    rho_conf = test_rho(confirmed) if confirmed else float("nan")

    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    table.to_csv(out / f"boruta_{args.dataset}_features.csv", index=False)
    counts = table.status.value_counts()
    lines = [f"Boruta on {args.dataset} (Model D features, {args.per_family} MSAs per family, {args.rounds} rounds, seed {args.seed})",
             f"confirmed {counts.get('confirmed', 0)}, tentative {counts.get('tentative', 0)}, "
             f"rejected {counts.get('rejected', 0)} of {len(features)}",
             f"random forest, within-family Spearman on test families: all features {rho_all:.3f}, "
             f"confirmed only {rho_conf:.3f}",
             "", "top 20 by hits:", table.head(20).to_string(index=False)]
    (out / f"boruta_{args.dataset}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
