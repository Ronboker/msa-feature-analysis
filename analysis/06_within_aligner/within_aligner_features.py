"""
Do the 153 features of Model D already tell good from bad MSAs inside one aligner? (report 4.1.3, Table 4, Figure 5)
No training of the network - only correlations and a small linear check.

A group = one family x one aligner (~400 alternative MSAs of the same aligner).
  1. For every feature and every aligner: Spearman(feature, d_seq) inside each group,
     then mean / median over the 340 families, and sign consistency (% groups with the majority sign).
     A feature whose sign differs between aligners is a "sign flip" (Figure 5).
  2. Linear check (Ridge, 5-fold split by family): features rank-scaled inside each group
     (like Model 2), prediction scored by within-group Spearman with d_seq.
       a. one Ridge per aligner (trained only on that aligner's MSAs)
       b. one Ridge on all aligners together, evaluated inside each aligner
     Compared with Model 2 (Model D) within-aligner Spearman (results/aligner/aligner_summary.csv).
Reads LAB1/csv/Model_D.csv (or the BAliBASE table). Writes results/within_aligner_features[_balibase]/
Usage: python within_aligner_features.py [--dataset balibase]
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

LAB = Path(__file__).resolve().parents[3]
import sys
BALI = "--dataset" in sys.argv and sys.argv[sys.argv.index("--dataset") + 1] == "balibase"   # BAliBASE D (155 features)
SRC = LAB / "the data" / "balibase_features_w_aligner_090426.csv" if BALI else LAB / "csv" / "Model_D.csv"
OUT = Path("results/within_aligner_features_balibase" if BALI else "results/within_aligner_features")
OUT.mkdir(parents=True, exist_ok=True)
Y = "dseq_from_true"
NOT_FEAT = {"code", "code1", "ssp_from_true", "dseq_from_true", "dpos_from_true", "aligner"}
ALIGNERS = ["mafft", "prank", "muscle", "baliphy"]
ENGINE = "c"   # the pyarrow CSV engine ran out of memory on these tables

cols = pd.read_csv(SRC, nrows=0).columns
FEATS = [c for c in cols if c not in NOT_FEAT]
print(f"{len(FEATS)} features", flush=True)
df = pd.read_csv(SRC, usecols=["code1", "aligner", Y] + FEATS,
                 dtype={**{f: np.float32 for f in FEATS}, "code1": str, "aligner": str, Y: np.float32}, engine=ENGINE)
df = df[df["aligner"].isin(ALIGNERS)].dropna(subset=[Y]).reset_index(drop=True)
df[FEATS] = df[FEATS].fillna(0)
keys = [df["code1"], df["aligner"]]
print(f"{len(df)} MSAs, {df.groupby(keys).ngroups} groups (family x aligner)", flush=True)

# ---- ranks inside each group (Spearman = Pearson of ranks) ----
R = df.groupby(keys)[FEATS].rank().astype(np.float32)
ry = df.groupby(keys)[Y].rank().astype(np.float32)
gid = df.groupby(keys).ngroup().to_numpy()
Rc = R - R.groupby(gid).transform("mean")
yc = ry - ry.groupby(gid).transform("mean")
num = Rc.mul(yc, axis=0).groupby(gid).sum()
den = np.sqrt((Rc ** 2).groupby(gid).sum().mul((yc ** 2).groupby(gid).sum(), axis=0))
rho = (num / den.replace(0, np.nan))           # groups x features (NaN = constant feature in that group)
ginfo = df.groupby(gid)[["code1", "aligner"]].first()
rho["aligner"] = ginfo["aligner"].to_numpy()

rows = []
for al in ALIGNERS + ["all"]:
    sub = rho if al == "all" else rho[rho["aligner"] == al]
    for f in FEATS:
        v = sub[f].dropna()
        if len(v) == 0:
            continue
        maj = np.sign(v.median()) if v.median() != 0 else 1
        rows.append({"aligner": al, "feature": f, "mean_rho": v.mean(), "median_rho": v.median(),
                     "abs_mean_rho": abs(v.mean()), "same_sign_%": 100 * (np.sign(v) == maj).mean(),
                     "n_groups": len(v)})
per = pd.DataFrame(rows)
per.to_csv(OUT / "feature_within_aligner_spearman.csv", index=False)
rho.to_csv(OUT / "feature_rho_per_group.csv.gz", index=False, compression="gzip")

wide = per.pivot(index="feature", columns="aligner", values="mean_rho")[ALIGNERS + ["all"]]
wide["abs_baliphy"] = wide["baliphy"].abs()
wide = wide.sort_values("abs_baliphy", ascending=False)
wide.to_csv(OUT / "feature_within_aligner_wide.csv")
pd.set_option("display.width", 200, "display.max_rows", 200)
print("\n=== Top 25 single features inside BAli-Phy (mean within-group Spearman with d_seq; - = higher feature, better MSA) ===")
print(wide.head(25).round(3).to_string())
print("\n=== Best single |Spearman| per aligner ===")
for al in ALIGNERS:
    s = per[per.aligner == al].sort_values("abs_mean_rho", ascending=False).head(3)
    print(al, " | ".join(f"{r.feature} {r.mean_rho:+.3f} ({r['same_sign_%']:.0f}% same sign)" for _, r in s.iterrows()))
    print(f"   features with |mean rho| > 0.3: {(per[per.aligner == al].abs_mean_rho > 0.3).sum()}, > 0.5: {(per[per.aligner == al].abs_mean_rho > 0.5).sum()}")

# ---- linear check: Ridge on group-rank-scaled features ----
size = df.groupby(keys)[Y].transform("size").to_numpy(np.float32)
X = ((R.to_numpy() - 1) / np.maximum(size[:, None] - 1, 1)).astype(np.float32)
yr = ((ry.to_numpy() - 1) / np.maximum(size - 1, 1)).astype(np.float32)
fam = df["code1"].to_numpy()
al_arr = df["aligner"].to_numpy()
del R, Rc, yc


def within_spearman(pred, mask):
    """mean over groups (family x aligner) of Spearman(pred, d_seq)"""
    d = pd.DataFrame({"g": gid[mask], "p": pred, "y": yr[mask]})
    d["p"] = d.groupby("g")["p"].rank()
    d["y"] = d.groupby("g")["y"].rank()
    return d.groupby("g").apply(lambda x: x["p"].corr(x["y"]), include_groups=False).mean()


gkf = GroupKFold(n_splits=5)
res = {}
for name in ALIGNERS + ["pooled"]:
    m = np.ones(len(df), bool) if name == "pooled" else (al_arr == name)
    pred = np.zeros(m.sum(), np.float32)
    Xm, ym, fm = X[m], yr[m], fam[m]
    for tr, te in gkf.split(Xm, ym, fm):
        pred[te] = Ridge(alpha=1.0).fit(Xm[tr], ym[tr]).predict(Xm[te])
    if name == "pooled":
        for a in ALIGNERS:
            res[("pooled Ridge", a)] = within_spearman(pred[al_arr == a], al_arr == a)
    else:
        res[("per-aligner Ridge", name)] = within_spearman(pred, m)
    print(f"Ridge {name} done", flush=True)

lin = pd.Series(res).unstack()[ALIGNERS]
ref = Path("results/aligner_balibase/aligner_summary.csv" if BALI else "results/aligner/aligner_summary.csv")
if ref.exists():
    s = pd.read_csv(ref)
    s = s[(s.config == "Model 2") & (s.set == ("BAliBASE D" if BALI else "Model D"))]
    if len(s):
        lin.loc["Model 2 Model D (network, test fams)"] = [s[f"spearman_{a}"].iloc[0] for a in ALIGNERS]
best1 = per[per.aligner.isin(ALIGNERS)].sort_values("abs_mean_rho").groupby("aligner").tail(1).set_index("aligner")["abs_mean_rho"]
lin.loc["best single feature |rho|"] = [best1[a] for a in ALIGNERS]
lin.to_csv(OUT / "linear_within_aligner.csv")
print("\n=== Within-aligner Spearman: linear models (5-fold by family) vs Model 2 network ===")
print(lin.round(3).to_string())
