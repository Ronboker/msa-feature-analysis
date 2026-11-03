"""
Build the BAliBASE feature tables with the 231 pair counts (new files; the source is not changed):
  lab/csv/balibase/BAliBASE_Merged.csv   = balibase_features_w_aligner_090426.csv (same rows, same order) + 231 pairs
  lab/csv/balibase/BAliBASE_Model_E.csv  = Merged without the 12 pure-substitution SoP (= Model E on BAliBASE)
  (Model D on BAliBASE = the source file itself; note it also has the 2 FoldMason structure scores MEAN_RES_PAIR_SCORE / MEAN_COL_SCORE,
   which the lab pipeline uses as features -> D has 155 features, E 155 - 12 + 231 = 374.)
Reads cache/<fam>.csv from stream_pairs_balibase.py. Checks: all families cached, one_to_one keys, same row
count/order; MSAs without pair counts (broken/missing file) get the family x aligner median (report written).
Usage: python build_balibase_csvs.py [--out-dir DIR] [--allow-missing-families]
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2]
sys.path.insert(0, str(HERE))
from pair_counts_fast import PAIR_KEYS

SRC = LAB / "the data" / "balibase_features_w_aligner_090426.csv"
SUBST12 = ["sp_match_count", "sp_match_count_norm", "sp_mismatch_count", "sp_mismatch_count_norm",
           "sp_match_BLOSUM62", "sp_match_norm_BLOSUM62", "sp_mismatch_BLOSUM62", "sp_mismatch_norm_BLOSUM62",
           "sp_match_PAM250", "sp_match_norm_PAM250", "sp_mismatch_PAM250", "sp_mismatch_norm_PAM250"]
KEY = ["code1", "code"]
ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(LAB / "csv" / "balibase"))
ap.add_argument("--allow-missing-families", action="store_true", help="only for testing")
a = ap.parse_args()
out_dir = Path(a.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
outs = {"merged": out_dir / "BAliBASE_Merged.csv", "e": out_dir / "BAliBASE_Model_E.csv"}
for p in outs.values():
    if p.exists():
        sys.exit(f"{p} already exists - not overwriting")

pairs = pd.concat([pd.read_csv(f, dtype={"code1": str, "code": str}) for f in sorted((HERE / "cache").glob("*.csv"))])
pairs[PAIR_KEYS] = pairs[PAIR_KEYS].astype(np.int64)
assert not pairs.duplicated(KEY).any(), "duplicate keys in cache"
ids = pd.read_csv(SRC, usecols=KEY + ["aligner"], dtype=str)
missing_fams = sorted(set(ids.code1) - set(pairs.code1))
print(f"cache: {pairs.code1.nunique()} families, {len(pairs)} MSAs | source: {ids.code1.nunique()} families, {len(ids)} MSAs")
if missing_fams and not a.allow_missing_families:
    sys.exit(f"{len(missing_fams)} families not streamed yet (e.g. {missing_fams[:5]}) - run stream_pairs_balibase.py again")
med = pairs.merge(ids, on=KEY).groupby(["code1", "aligner"])[PAIR_KEYS].median()

tmp = {k: p.with_suffix(".csv.tmp") for k, p in outs.items()}
first, n_in, n_fill, report = True, 0, 0, []
for chunk in pd.read_csv(SRC, chunksize=50_000, dtype={"code1": str, "code": str}):
    if a.allow_missing_families:
        chunk = chunk[~chunk.code1.isin(missing_fams)]
    n_in += len(chunk)
    m = chunk.merge(pairs, on=KEY, how="left", validate="one_to_one")
    assert (m[KEY].to_numpy() == chunk[KEY].to_numpy()).all(), "row order changed"
    miss = m[PAIR_KEYS[0]].isna()
    if miss.any():
        n_fill += int(miss.sum())
        report += m.loc[miss, KEY + ["aligner"]].to_dict("records")
        m.loc[miss, PAIR_KEYS] = med.reindex(list(zip(m.loc[miss, "code1"], m.loc[miss, "aligner"]))).to_numpy()
    m.to_csv(tmp["merged"], mode="w" if first else "a", header=first, index=False)
    m.drop(columns=SUBST12).to_csv(tmp["e"], mode="w" if first else "a", header=first, index=False)
    first = False
for k in outs:
    tmp[k].rename(outs[k])
cols_m = pd.read_csv(outs["merged"], nrows=0).shape[1]
cols_e = pd.read_csv(outs["e"], nrows=0).shape[1]
print(f"{outs['merged'].name}: {n_in} rows, {cols_m} columns | {outs['e'].name}: {n_in} rows, {cols_e} columns")
if report:
    pd.DataFrame(report).to_csv(out_dir / "pairs_missing_filled_report.csv", index=False)
print(f"MSAs without pair counts (filled with family x aligner median): {n_fill}")
