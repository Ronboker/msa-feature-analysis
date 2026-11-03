"""
Shared data setup for the Ridge / LASSO scripts in this folder (ridge_matrix.py, lasso_matrix.py, ridge_path.py,
aa_groups_test.py), so that all of them use the same data, the same per-family demeaning and the same 5 family folds.

  - features = per-pair frequencies (count / total pairs in the MSA), plus gap-pair frequencies,
    plus sp_go / sp_ge (gap opening / extension) as per-pair rates
  - label = dseq_from_true (distance from the true MSA; lower = better)
  - everything is demeaned per family (code1), so a model only learns within-family differences (Model 2's question)
  - Ridge is solved with the normal equations X'X w = X'y, where X'X and X'y are summed over the training families
"""
import time

import numpy as np
import pandas as pd

DEFAULT_SRC = "../../../csv/merged_features_ordered.csv"
LABEL, FAM = "dseq_from_true", "code1"
AAS = list("AGPSTDENQHKRILMVFWYC")   # Dayhoff group order: small | acid/amide | basic | hydrophobic | aromatic | C


def solve(XtX, Xty, a):
    """Ridge weights for penalty a"""
    return np.linalg.solve(XtX + a * np.eye(len(Xty)), Xty)


def to_matrix(s, aa_pairs):
    """20 x 20 symmetric matrix (AAS order) from a Series indexed by the 210 pair names (e.g. "a_g")"""
    M = pd.DataFrame(np.nan, index=AAS, columns=AAS)
    for c in aa_pairs:
        a, b = c[0].upper(), c[2].upper()
        M.loc[a, b] = M.loc[b, a] = s[c]
    return M


def ref_matrix(name):
    """BLOSUM62 / PAM250 as a 20 x 20 DataFrame in AAS order"""
    from Bio.Align import substitution_matrices   # only ridge_matrix.py and lasso_matrix.py need Biopython
    m = substitution_matrices.load(name)
    return pd.DataFrame([[m[a][b] for b in AAS] for a in AAS], index=AAS, columns=AAS)


class PairData:
    """The pair-frequency matrix M_all (rows sorted by family, demeaned per family) and the label y."""

    def __init__(self, src):
        self.t0 = time.time()
        header = pd.read_csv(src, nrows=0).columns
        pair_cols = [c for c in header if len(c) == 3 and c[1] == "_"]
        self.aa_pairs = [c for c in pair_cols if "-" not in c]
        self.gap_pairs = [c for c in pair_cols if "-" in c]
        sop_cols = ["sp_match_BLOSUM62", "sp_mismatch_BLOSUM62", "sp_match_PAM250", "sp_mismatch_PAM250"]
        self.extra = ["sp_go", "sp_ge"]
        assert len(self.aa_pairs) == 210 and len(self.gap_pairs) == 21, (len(self.aa_pairs), len(self.gap_pairs))
        use = [FAM, LABEL] + pair_cols + self.extra + sop_cols
        dtypes = {c: "float32" for c in use if c != FAM}
        dtypes[FAM] = "str"
        df = pd.concat(pd.read_csv(src, usecols=use, dtype=dtypes, chunksize=50_000), ignore_index=True)
        df = df.dropna(subset=[LABEL] + pair_cols)
        print(f"loaded {len(df):,} rows, {df[FAM].nunique()} families, {time.time() - self.t0:.0f}s", flush=True)

        # counts -> per-pair frequencies / rates, as one float32 matrix (to save memory)
        ALL = pair_cols + self.extra + sop_cols
        col = {c: i for i, c in enumerate(ALL)}
        M_all = df[ALL].to_numpy(dtype="float32")
        total = M_all[:, :len(pair_cols)].sum(axis=1, dtype="float64").astype("float32")
        M_all /= total[:, None]
        # two more columns for the "identity" feature set: share of same-aa pairs and of different-aa pairs
        diag_cols = [c for c in self.aa_pairs if c[0] == c[2]]
        off_cols = [c for c in self.aa_pairs if c[0] != c[2]]
        same = M_all[:, [col[c] for c in diag_cols]].sum(1)
        diff = M_all[:, [col[c] for c in off_cols]].sum(1)
        M_all = np.hstack([M_all, same[:, None], diff[:, None]])
        col["same_aa"] = len(col)
        col["diff_aa"] = len(col)
        fam_codes, g = np.unique(df[FAM].values, return_inverse=True)
        truth = df[LABEL].to_numpy(dtype="float64")
        del df

        # sort rows by family, then demean inside every family, in place
        order = np.argsort(g, kind="stable")
        bounds = np.r_[0, np.cumsum(np.bincount(g))]
        M_all = M_all[order]
        truth = truth[order]
        self.fam_slices = [slice(bounds[i], bounds[i + 1]) for i in range(len(fam_codes))]
        y = truth.copy()
        for s in self.fam_slices:
            M_all[s] -= M_all[s].mean(axis=0, dtype="float64").astype("float32")
            y[s] -= y[s].mean()
        self.col, self.M_all, self.truth, self.y = col, M_all, truth, y
        # 5 folds over families (the same folds in every script)
        self.fold_of_fam = np.random.default_rng(42).permutation(len(self.fam_slices)) % 5

    def within_family_spearman(self, pred):
        return np.nanmean([pd.Series(pred[s]).corr(pd.Series(self.truth[s]), method="spearman")
                           for s in self.fam_slices])

    def fam_stats(self, idx):
        """per-family X'X and X'y for the chosen columns (ridge via normal equations)."""
        XtX, Xty = [], []
        for s in self.fam_slices:
            X = self.M_all[s][:, idx].astype("float64")
            XtX.append(X.T @ X)
            Xty.append(X.T @ self.y[s])
        return np.array(XtX), np.array(Xty)

    def cv_predict(self, XtX, Xty, idx, a):
        """out-of-fold Ridge predictions for every MSA (each fold's families predicted by a model fit on the rest)"""
        pred = np.zeros_like(self.y)
        for k in range(5):
            tr = self.fold_of_fam != k
            w = solve(XtX[tr].sum(0), Xty[tr].sum(0), a)
            for f in np.where(~tr)[0]:
                s = self.fam_slices[f]
                pred[s] = self.M_all[s][:, idx].astype("float64") @ w
        return pred

    def r2(self, pred):
        return 1 - ((self.y - pred) ** 2).sum() / (self.y ** 2).sum()

    def cv_eval(self, idx, alphas):
        """5-fold CV over families for every alpha; returns the best alpha (by R2), its R2, its
        within-family Spearman, and the per-family X'X, X'y"""
        XtX, Xty = self.fam_stats(idx)
        best = None
        for a in alphas:
            pred = self.cv_predict(XtX, Xty, idx, a)
            r2 = self.r2(pred)
            if best is None or r2 > best[1]:
                best = (a, r2, pred)
        a, r2, pred = best
        return a, r2, self.within_family_spearman(pred), XtX, Xty
