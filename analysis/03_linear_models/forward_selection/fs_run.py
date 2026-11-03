"""
Step 2: greedy forward selection with Ridge.  Usage: python fs_run.py A|all
  A   = the 300 features of csv/Model_A.csv (base + 231 pair counts, no BLOSUM/PAM SoP)
  all = all 384 features of merged_features_ordered.csv (A + 84 SoP features)
At each step, every remaining feature is tried; the one giving the lowest 5-fold CV MSE (family folds, 80% of
families) is added. Resumable: progress in fs_<set>_order.json; re-run to continue.
When the order is complete, within-family Spearman is measured on the 20% held-out TEST families
at checkpoints (fit on all training families) -> fs_<set>_results.txt + fs_<set>.png.
"""
import json, os, sys, time, numpy as np, pandas as pd
t0 = time.time(); SET = sys.argv[1]; BUDGET = 150
CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../csv")   # LAB1/csv, next to the repository
S = np.load("fs_stats.npz"); feats = list(S["feats"]); XtX, Xty, yty, nrow = S["XtX"], S["Xty"], S["yty"], S["nrow"]
if SET == "A":
    a_cols = set(pd.read_csv(f"{CSV}/Model_A.csv", nrows=0).columns)
    pool = [i for i, f in enumerate(feats) if f in a_cols]
else:
    pool = list(range(len(feats)))
TR = [0, 1, 2, 3, 4]
tot = XtX[TR].sum(0); totb = Xty[TR].sum(0)

def cv_mse(idx, alpha):
    idx = np.asarray(idx); sse = 0.0
    for k in TR:
        A = tot[np.ix_(idx, idx)] - XtX[k][np.ix_(idx, idx)] + alpha * np.eye(len(idx))
        b = totb[idx] - Xty[k][idx]
        w = np.linalg.solve(A, b)
        sse += yty[k] - 2 * w @ Xty[k][idx] + w @ XtX[k][np.ix_(idx, idx)] @ w
    return sse / nrow[TR].sum()

prog = f"fs_{SET}_order.json"
if os.path.exists(prog):
    st = json.load(open(prog))
else:
    grid = [1e-1, 1, 10, 100, 1e3, 1e4, 1e5]
    scores = {a: cv_mse(pool, a) for a in grid}
    alpha = min(scores, key=scores.get)
    st = {"set": SET, "pool": len(pool), "alpha": alpha, "full_cv_mse": scores[alpha], "order": [], "cv_mse": []}
    print(f"alpha={alpha} (full-pool CV MSE {scores[alpha]:.6f})")
alpha = st["alpha"]; chosen = [feats.index(f) for f in st["order"]]
var_y = sum(yty[TR]) / nrow[TR].sum()
while len(chosen) < len(pool) and time.time() - t0 < BUDGET:
    best = None
    for j in pool:
        if j in chosen: continue
        m = cv_mse(chosen + [j], alpha)
        if best is None or m < best[0]: best = (m, j)
    chosen.append(best[1]); st["order"].append(feats[best[1]]); st["cv_mse"].append(best[0])
    json.dump(st, open(prog, "w"))
if len(chosen) < len(pool):
    print(f"paused at {len(chosen)}/{len(pool)} features ({time.time()-t0:.0f}s) - run again"); sys.exit()

# held-out test evaluation at checkpoints
cache = os.path.expanduser("~/fs_cache")
Xt, yt, gt = np.load(f"{cache}/X_test.npy"), np.load(f"{cache}/y_test.npy"), np.load(f"{cache}/g_test.npy")
fams = np.unique(gt); fam_idx = [np.where(gt == f)[0] for f in fams]
def test_spearman(idx):
    idx = np.asarray(idx)
    w = np.linalg.solve(tot[np.ix_(idx, idx)] + alpha * np.eye(len(idx)), totb[idx])
    p = Xt[:, idx].astype("float64") @ w
    return float(np.nanmean([pd.Series(p[r]).corr(pd.Series(yt[r]), method="spearman") for r in fam_idx]))
cps = sorted({k for k in [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 125, 150, 200, 250, 300, len(pool)] if k <= len(pool)})
test = {k: test_spearman(chosen[:k]) for k in cps}
r2 = [1 - m / var_y for m in st["cv_mse"]]
best_k = int(np.argmin(st["cv_mse"])) + 1
within = next(k for k in range(1, len(r2) + 1) if r2[k - 1] >= r2[best_k - 1] - 0.002)
with open(f"fs_{SET}_results.txt", "w") as fh:
    fh.write(f"Greedy forward selection, Ridge alpha={alpha}, pool={len(pool)} features ({SET}).\n")
    fh.write("Selection: 5-fold CV over 80% of families (per-family demeaned). Test: 68 held-out families, within-family Spearman.\n")
    fh.write(f"best CV R2 at k={best_k} ({r2[best_k-1]:.4f}); smallest k within 0.002 R2 of best: k={within} ({r2[within-1]:.4f})\n\n")
    fh.write("test-set within-family Spearman at checkpoints:\n")
    for k in cps: fh.write(f"  k={k:4d}  CV R2={r2[k-1]:.4f}  test Spearman={test[k]:.4f}\n")
    fh.write("\norder of entry (k, feature, CV R2):\n")
    for k, (f, v) in enumerate(zip(st["order"], r2), 1): fh.write(f"  {k:4d}  {f:55s} {v:.4f}\n")
st["test_spearman"] = test; json.dump(st, open(prog, "w"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(range(1, len(r2) + 1), r2, color="#888", lw=1.5, label="CV R² (selection folds)")
ax2 = ax.twinx(); ax2.plot(cps, [test[k] for k in cps], "o-", color="#2b6cd8", label="test Spearman (held-out families)")
ax.set_xscale("log"); ax.set_xlabel("number of features (log scale), in order of entry"); ax.set_ylabel("CV R²"); ax2.set_ylabel("test within-family Spearman")
ax.axvline(within, color="#d62728", ls="--", lw=1); ax.set_title(f"Forward selection with Ridge ({SET}, {len(pool)} features): first 10 = {', '.join(st['order'][:3])}, …")
fig.legend(loc="lower right"); plt.tight_layout(); plt.savefig(f"fs_{SET}.png", dpi=130)
print(f"done {SET}: best k={best_k}, within-0.002 k={within}; test spearman: " + ", ".join(f"{k}:{test[k]:.3f}" for k in cps) + f" [{time.time()-t0:.0f}s]")
