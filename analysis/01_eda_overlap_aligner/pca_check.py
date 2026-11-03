"""
PCA of the Model D features: how many independent directions do the 153 features really span?

Section 4.1 found that the features form about 40 groups (clustering). PCA asks the same question in
another way: it rotates the features into new axes (principal components) ordered by how much of the
spread they explain, so we can count how many components are needed for 80%, 90% and 95% of it.

We then check whether a few components keep the information needed to rank MSAs: a Ridge model on the
first k components is compared with Ridge on all features (within-family Spearman on test families).

Setup (same as boruta_check.py):
  - features and the label are rank-scaled inside each family, as Model 2 sees them,
    then centred to mean zero (PCA needs this)
  - PCA and Ridge are fitted on the training families only (80%, split by family), and only applied
    to the test families, so the test families do not leak into the components
  - 60 random MSAs per family, to fit in the Mac's memory

Usage:
  python pca_check.py --dataset orthomam
  python pca_check.py --dataset balibase
Output: results/pca_<dataset>.txt and results/pca_<dataset>.png (next to this script)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

# reuse the data loading and scaling of the Boruta check, so both use exactly the same MSAs
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_feature_selection"))
from boruta_check import FILES, NOT_FEATURES, LABEL, load, rank_in_family, within_family_spearman


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=FILES, required=True)
    p.add_argument("--per-family", type=int, default=60)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    df = load(FILES[args.dataset], args.per_family, args.seed)
    features = [c for c in df.columns if c not in NOT_FEATURES]
    X = rank_in_family(df, features).fillna(0).values
    y = rank_in_family(df, [LABEL])[LABEL].values
    fam = df["code1"].values

    rng = np.random.default_rng(args.seed)
    fams = rng.permutation(np.unique(fam))
    test = np.isin(fam, fams[: int(0.2 * len(fams))])

    # drop features that are constant inside every family (e.g. taxa_num): after rank scaling they are 0
    keep = X[~test].std(axis=0) > 0
    X, features = X[:, keep], [f for f, k in zip(features, keep) if k]

    pca = PCA(random_state=args.seed).fit(X[~test])        # centring is done inside PCA
    cum = np.cumsum(pca.explained_variance_ratio_)
    need = {q: int(np.searchsorted(cum, q) + 1) for q in (0.8, 0.9, 0.95)}

    # how much ranking information do the first k components keep?
    def ridge_rho(Xtr, Xte):
        model = Ridge(alpha=1.0).fit(Xtr, y[~test])
        return within_family_spearman(y[test], model.predict(Xte), fam[test])

    rho_all = ridge_rho(X[~test], X[test])
    Z_tr, Z_te = pca.transform(X[~test]), pca.transform(X[test])
    ks = [k for k in (1, 2, 5, 10, 20, 40, 80) if k <= len(features)]
    rho_k = {k: ridge_rho(Z_tr[:, :k], Z_te[:, :k]) for k in ks}

    # the features that weigh most in the first two components
    def top_loadings(i, n=5):
        order = np.argsort(-np.abs(pca.components_[i]))[:n]
        return ", ".join(features[j] for j in order)

    lines = [f"PCA on {args.dataset} (Model D features rank-scaled in family, {len(features)} non-constant features, "
             f"{(~test).sum()} training MSAs)",
             f"components needed: 80% of the variance {need[0.8]}, 90% {need[0.9]}, 95% {need[0.95]}",
             f"PC1 explains {pca.explained_variance_ratio_[0]:.1%}, PC2 {pca.explained_variance_ratio_[1]:.1%}",
             f"PC1 top features: {top_loadings(0)}",
             f"PC2 top features: {top_loadings(1)}",
             "",
             "Ridge, within-family Spearman on test families:",
             f"  all features: {rho_all:.3f}"] + [f"  first {k:3d} components: {r:.3f}" for k, r in rho_k.items()]

    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    (out / f"pca_{args.dataset}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].plot(np.arange(1, len(cum) + 1), cum, color="#2a6fb0")
    for q in (0.8, 0.9, 0.95):
        ax[0].axhline(q, color="grey", lw=0.6, ls="--")
    ax[0].set_xlabel("number of components")
    ax[0].set_ylabel("cumulative share of variance")
    ax[0].set_title(f"{args.dataset}: variance explained")
    ax[1].plot(list(rho_k), list(rho_k.values()), "o-", color="#2a6fb0", label="first k components")
    ax[1].axhline(rho_all, color="#c0392b", ls="--", label="all features")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("k (components)")
    ax[1].set_ylabel("within-family Spearman (test)")
    ax[1].set_title("Ridge on k components")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / f"pca_{args.dataset}.png", dpi=150)


if __name__ == "__main__":
    main()
