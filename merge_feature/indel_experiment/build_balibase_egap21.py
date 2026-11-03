"""BAliBASE E with only the 21 gap pairs: BAliBASE_Model_E.csv minus the 210 amino-acid pairs (= D - 12 subst SoP + 21 gap pairs).
The 210 columns = OrthoMaM Model_A minus Model_B columns (same definition as Model B). Writes ONE new file; skips if it exists.
Usage: python build_balibase_egap21.py"""
import os
import pandas as pd
CSV = "../../../csv"; OUT = f"{CSV}/balibase"
hdr = lambda f: list(pd.read_csv(f, nrows=0).columns)
B = set(hdr(f"{CSV}/Model_B.csv")); AA210 = [c for c in hdr(f"{CSV}/Model_A.csv") if c not in B]
assert len(AA210) == 210 and all("-" not in c for c in AA210)
src, dst = f"{OUT}/BAliBASE_Model_E.csv", f"{OUT}/BAliBASE_Model_E_gap21.csv"
if os.path.exists(dst): print("exists - skipped"); raise SystemExit
cols = hdr(src); assert all(c in cols for c in AA210)
keep = [c for c in cols if c not in AA210]; tmp = dst + ".tmp"; n = 0
for i, ch in enumerate(pd.read_csv(src, usecols=keep, chunksize=50_000, dtype=str, engine="c")):
    ch[keep].to_csv(tmp, mode="w" if i == 0 else "a", header=(i == 0), index=False); n += len(ch)
os.replace(tmp, dst); print(f"BAliBASE_Model_E_gap21.csv: {n} rows, {len(keep)} columns (dropped 210; gap pairs kept: {sum('-' in c and len(c)==3 for c in keep)})")
