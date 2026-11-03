"""
Gap-position features for every MSA in Model D, computed ON THE MAC while READING the raw MSAs
from the lab server. SERVER IS READ-ONLY: uses the same fetch() as the GNN run (rsync server -> Mac only,
no --delete, BatchMode SSH over the persistent connection). Temp copies are deleted ON THE MAC only.
Resumable: finished families are cached in gappos_cache/<code1>.csv.
Then builds csv/gap_position/Model_D_gappos.csv = Model_D.csv (same rows/order) + 14 gp_* columns.
"""
import argparse, os, shutil, sys, time
from multiprocessing import Pool
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gnn_poc"))
from stream_gnn_from_server import fetch, DEFAULT_DIRS          # read-only rsync server -> Mac
from gap_position_features import features, NAMES

LAB = HERE.parents[2]
MODEL_D = LAB / "csv" / "Model_D.csv"
OUT_DIR = LAB / "csv" / "gap_position"
CACHE = HERE / "gappos_cache"
DT = {"code": str, "code1": str}


def family(task):
    fam, codes, tmp = task
    rows, missing = [], 0
    for c in codes:
        p = Path(tmp) / fam / fam / c
        f = features(p) if p.is_file() else None
        if f is None:
            missing += 1; f = [0.0] * len(NAMES)
        rows.append([c, fam] + f)
    df = pd.DataFrame(rows, columns=["code", "code1"] + NAMES)
    df.to_csv(CACHE / f"{fam}.tmp", index=False)
    (CACHE / f"{fam}.tmp").rename(CACHE / f"{fam}.csv")
    return fam, len(codes), missing


def build():
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "Model_D_gappos.csv"
    emb = pd.concat(pd.read_csv(f, dtype=DT) for f in CACHE.glob("*.csv"))
    assert not emb.duplicated(["code", "code1"]).any()
    written = 0
    for i, ch in enumerate(pd.read_csv(MODEL_D, dtype=DT, chunksize=100_000)):
        m = ch.merge(emb, on=["code", "code1"], how="left")
        assert len(m) == len(ch) and not m[NAMES].isna().any().any(), "missing gap-position rows"
        m.to_csv(out, mode="w" if i == 0 else "a", header=i == 0, index=False)
        written += len(m)
    print(f"DONE - {written} rows, {len(NAMES)} new features -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="all")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--tmp", default=os.path.expanduser("~/msa_stream_tmp_gappos"))
    a = ap.parse_args()
    tmp = Path(a.tmp); tmp.mkdir(exist_ok=True); CACHE.mkdir(exist_ok=True)
    ids = pd.read_csv(MODEL_D, usecols=["code", "code1"], dtype=DT)
    fams = sorted(ids.code1.unique()) if a.families == "all" else a.families.split(",")
    todo = [f for f in fams if not (CACHE / f"{f}.csv").is_file()]
    print(f"{len(fams)} families | {len(fams)-len(todo)} done | {len(todo)} to read", flush=True)
    t0 = time.time()
    for i in range(0, len(todo), a.batch):
        batch = todo[i:i + a.batch]; ok = []
        for f in batch:
            good, err = fetch(f, DEFAULT_DIRS["orthomam"], tmp)
            ok.append(f) if good else print(f"  {f}: could not read from server ({err})", flush=True)
        with Pool(a.workers) as pool:
            for fam, n, miss in pool.imap_unordered(family, [(f, ids.code[ids.code1 == f].tolist(), str(tmp)) for f in ok]):
                print(f"  {fam}: {n - miss}/{n} MSAs, {miss} missing", flush=True)
        for f in batch:
            shutil.rmtree(tmp / f, ignore_errors=True)        # temp copy ON THE MAC only
        done = i + len(batch)
        print(f"  ... {done}/{len(todo)}, ~{(time.time()-t0)/done*(len(todo)-done)/60:.0f} min left", flush=True)
    left = [f for f in fams if not (CACHE / f"{f}.csv").is_file()]
    if left:
        sys.exit(f"{len(left)} families still missing (e.g. {left[:5]}) - run again")
    if a.families == "all":
        build()


if __name__ == "__main__":
    main()
