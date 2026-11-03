"""
Build the two full feature tables with the 3 consistency columns (new files, the sources are not changed):
  lab/csv/consistency/Model_D_cons.csv  = Model_D.csv (same rows, same order) + cons_respair, cons_respair_gap, cons_column
  lab/csv/consistency/Model_E_cons.csv  = replace_unweighted_sop/Model_D_subst2pairs.csv (= Model E) + the same 3
Reads cache/<code1>.csv from consistency_pilot.py --all. Chunked read/write (low memory).
Checks: every family cached, no duplicate keys, same row count/order as the source, NaN count per family.
MSAs without a score (e.g. missing alternative files, family 131540) get the median of their family x aligner
(reported; --fill none keeps NaN).
--dataset balibase builds BAliBASE_Model_D_cons.csv and BAliBASE_Model_E_cons.csv in lab/csv/balibase/ instead.
Usage: python build_consistency_csv.py [--out-dir DIR] [--allow-missing-families] [--fill median|none]
                                       [--dataset orthomam|balibase]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2]
SOURCES = {"Model_D_cons.csv": LAB / "csv" / "Model_D.csv",
           "Model_E_cons.csv": LAB / "csv" / "replace_unweighted_sop" / "Model_D_subst2pairs.csv"}
CONS = ["cons_respair", "cons_respair_gap", "cons_column"]
KEY = ["code1", "code"]

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(LAB / "csv" / "consistency"))
ap.add_argument("--allow-missing-families", action="store_true", help="only for testing")
ap.add_argument("--fill", choices=["median", "none"], default="median")
ap.add_argument("--dataset", choices=["orthomam", "balibase"], default="orthomam")
a = ap.parse_args()
CACHE_DIR = HERE / "cache"
if a.dataset == "balibase":     # BAliBASE D (lab table) and E (csv/balibase/BAliBASE_Model_E.csv) + consistency
    SOURCES = {"BAliBASE_Model_D_cons.csv": LAB / "the data" / "balibase_features_w_aligner_090426.csv",
               "BAliBASE_Model_E_cons.csv": LAB / "csv" / "balibase" / "BAliBASE_Model_E.csv"}
    CACHE_DIR = HERE / "cache_balibase"
    if a.out_dir == str(LAB / "csv" / "consistency"):
        a.out_dir = str(LAB / "csv" / "balibase")
out_dir = Path(a.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
REPORT = "consistency_missing_report.csv" if a.dataset == "orthomam" else "BAliBASE_consistency_missing_report.csv"

cons = pd.concat([pd.read_csv(f, dtype={"code1": str, "code": str}) for f in sorted(CACHE_DIR.glob("*.csv"))])
cons = cons[KEY + ["aligner"] + CONS]
if cons.duplicated(KEY).any():
    sys.exit(f"duplicate keys in cache: {cons[cons.duplicated(KEY)].head()}")
ids = pd.read_csv(list(SOURCES.values())[0], usecols=KEY + ["aligner"], dtype=str)
missing_fams = sorted(set(ids.code1) - set(cons.code1))
print(f"cache: {cons.code1.nunique()} families, {len(cons)} MSAs; source: {ids.code1.nunique()} families, {len(ids)} MSAs")
if missing_fams and not a.allow_missing_families:
    sys.exit(f"{len(missing_fams)} families not cached yet (e.g. {missing_fams[:5]}) - run consistency_pilot.py --all first")
med = cons.groupby(["code1", "aligner"])[CONS].median()

report = []
for out_name, src in SOURCES.items():
    out = out_dir / out_name
    if out.exists():
        sys.exit(f"{out} already exists - not overwriting (rename or delete it first)")
    tmp = out.with_suffix(".csv.tmp")
    n_in = n_out = 0
    first = True
    for chunk in pd.read_csv(src, chunksize=50_000, dtype={"code1": str, "code": str}):
        if a.allow_missing_families:
            chunk = chunk[~chunk.code1.isin(missing_fams)]
        n_in += len(chunk)
        m = chunk.merge(cons[KEY + CONS], on=KEY, how="left", validate="one_to_one")
        assert (m[KEY].to_numpy() == chunk[KEY].to_numpy()).all(), "row order changed"
        miss = m[CONS[0]].isna()
        if miss.any():
            al = m["aligner"] if "aligner" in m else ids.set_index(KEY).loc[list(zip(m.code1, m.code)), "aligner"].to_numpy()
            for fam, n in m.loc[miss, "code1"].value_counts().items():
                report.append({"file": out_name, "code1": fam, "n_missing": n})
            if a.fill == "median":
                fill = med.reindex(list(zip(m.loc[miss, "code1"], np.asarray(al)[miss.to_numpy()]))).to_numpy()
                m.loc[miss, CONS] = fill
        m.to_csv(tmp, mode="w" if first else "a", header=first, index=False)
        first = False
        n_out += len(m)
    assert n_in == n_out
    tmp.rename(out)
    print(f"{out_name}: {n_out} rows, {len(m.columns)} columns -> {out}")
rep = pd.DataFrame(report)
if len(rep):
    rep = rep.groupby(["file", "code1"]).n_missing.sum().reset_index()
    rep.to_csv(out_dir / REPORT, index=False)
    print(f"MSAs without a consistency score (filled with family x aligner median: {a.fill == 'median'}):")
    print(rep.groupby("file").n_missing.sum().to_string())
else:
    print("every MSA has a consistency score")
