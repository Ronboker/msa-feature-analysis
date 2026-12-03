"""Build the training tables with SEQUENCE-WEIGHTED pair counts (31 Oct). New files only; refuses to overwrite.
Each table is an existing table with its pair-count columns replaced by the weighted ones (same names, same rows, same
order), so run_history.py treats them exactly like the unweighted sets:
  csv/weighted_pairs/Model_E_w.csv            <- csv/replace_unweighted_sop/Model_D_subst2pairs.csv  (E: D-NoSubSoP + 231)
  csv/weighted_pairs/Model_A_w.csv            <- csv/Model_A.csv                                   (A: 4 gap SoP + 231)
  csv/weighted_pairs/BAliBASE_Model_E_gap21_w.csv <- csv/balibase/BAliBASE_Model_E_gap21.csv        (21 gap pairs)
  csv/weighted_pairs/BAliBASE_Model_B_w.csv   <- csv/balibase/BAliBASE_Model_B.csv                (4 gap SoP + 21 gap pairs)
MSAs without a weighted value (missing/broken on the server) get the median of their family; they are listed.
Usage: python build_weighted_csvs.py orthomam|balibase"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; CSV = HERE.parents[2] / "csv"; OUT = CSV / "weighted_pairs"; OUT.mkdir(exist_ok=True)
JOBS = {"orthomam": [("replace_unweighted_sop/Model_D_subst2pairs.csv", "Model_E_w.csv"), ("Model_A.csv", "Model_A_w.csv")],
        "balibase": [("balibase/BAliBASE_Model_E_gap21.csv", "BAliBASE_Model_E_gap21_w.csv"),
                     ("balibase/BAliBASE_Model_B.csv", "BAliBASE_Model_B_w.csv")]}
ds = sys.argv[1]
w = pd.concat([pd.read_csv(f, dtype={"code1": str, "code": str}) for f in sorted((HERE / f"cache_{ds}").glob("*.csv"))])
w = w.drop_duplicates(["code1", "code"])
print(f"{ds}: {len(w)} weighted rows from {w.code1.nunique()} families")
for src, dst in JOBS[ds]:
    src, dst = CSV / src, OUT / dst
    if dst.exists(): print(dst.name, "exists - skipped"); continue
    cols = list(pd.read_csv(src, nrows=0).columns)
    pairs = [c for c in cols if c in w.columns and c not in ("code1", "code")]
    assert len(pairs) in (21, 231), (src.name, len(pairs))
    ww = w[["code1", "code"] + pairs]
    tmp, n, miss = dst.with_suffix(".tmp"), 0, []
    for i, ch in enumerate(pd.read_csv(src, chunksize=50_000, dtype={"code1": str, "code": str})):
        m = ch[["code1", "code"]].merge(ww, on=["code1", "code"], how="left")
        assert len(m) == len(ch) and (m.code.values == ch.code.values).all()
        lost = m[pairs[0]].isna()
        if lost.any():
            miss += m.loc[lost, ["code1", "code"]].values.tolist()
            med = ww.groupby("code1")[pairs].median()
            fill = med.reindex(m.loc[lost, "code1"]).values
            m.loc[lost, pairs] = fill
        ch[pairs] = m[pairs].values
        ch.to_csv(tmp, mode="w" if i == 0 else "a", header=(i == 0), index=False); n += len(ch)
    tmp.rename(dst)
    print(f"{dst.name}: {n} rows, {len(pairs)} pair columns replaced by weighted values, {len(miss)} filled by family median")
    if miss: pd.DataFrame(miss, columns=["code1", "code"]).to_csv(OUT / f"{dst.stem}_filled.csv", index=False)
