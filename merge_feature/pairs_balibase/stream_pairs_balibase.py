"""
The 231 pair-count features for every BAliBASE MSA (294 families, ~470k MSAs), computed on the Mac while
reading the raw MSAs from the lab server (read-only: rsync server -> Mac temp folder, nothing written there).
In the same pass (one read per family) it also computes the 3 consistency scores (consistency/consistency_scores.py)
-> consistency/cache_balibase/<fam>.csv (skipped if that family is already there from the pilot).

Per family: fetch -> pair counts for every MSA listed in the BAliBASE feature file (pair_counts_fast.py, identical
to my_new_feature.py) -> cache/<fam>.csv (code1, code + 231) -> delete the temp copy on the Mac. Resumable.
Broken / missing MSA files are listed in report_missing.csv (they get no row; the builder reports them).
The lab server is read-only for us.
Needs the SSH master (TAU VPN):
  ssh -fN -o ControlMaster=yes -o ControlPersist=yes -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il
Usage:  python stream_pairs_balibase.py                 # all 294 families (several hours, mostly transfer)
        python stream_pairs_balibase.py --families BBA0106,BBS20008   # quick test
        python stream_pairs_balibase.py --no-consistency
Then:   python build_balibase_csvs.py
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2]
sys.path.insert(0, str(HERE))
CONS_DIR = HERE.parents[1] / "analysis" / "05_consistency"
sys.path.insert(0, str(CONS_DIR))
import pair_counts_fast as F
import consistency_scores as C

FEATS = LAB / "the data" / "balibase_features_w_aligner_090426.csv"
CACHE = HERE / "cache"
CONS_CACHE = CONS_DIR / "cache_balibase"
REMOTE = "ronboker1@slurmlogin.tau.ac.il"
DIRS = {"BBA": "/groups/pupko/kseniap/BaliBase4/RV10/ALL_MSAs_BaliBase",
        "BBS": "/groups/pupko/kseniap/BaliBase4/RV11-50/ALL_MSAs_BaliBase11-50"}
SSH = "ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPersist=15m -o ControlPath=~/.ssh/cm_%r@%h_%p"
ALIGNERS = ["mafft", "prank", "muscle", "baliphy"]


def fetch(fam, tmp):
    assert ":" not in str(tmp), "destination must be a folder on the Mac"
    r = subprocess.run(["rsync", "-a", "--partial", "-e", SSH, f"{REMOTE}:{DIRS[fam[:3]]}/{fam}", f"{tmp}/"],
                       capture_output=True, text=True)
    return r.returncode == 0, r.stderr.strip()[-300:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="all")
    ap.add_argument("--no-consistency", action="store_true")
    ap.add_argument("--tmp", default=os.path.expanduser("~/msa_stream_tmp_balibase"))
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    CONS_CACHE.mkdir(exist_ok=True)
    ids = pd.read_csv(FEATS, usecols=["code1", "code", "aligner"], dtype=str)
    fams = sorted(ids.code1.unique()) if a.families == "all" else a.families.split(",")
    todo = [f for f in fams if not (CACHE / f"{f}.csv").is_file()]
    print(f"{len(fams)} families | {len(fams) - len(todo)} already done | {len(todo)} to stream", flush=True)
    tmp = Path(a.tmp)
    tmp.mkdir(exist_ok=True)
    rep = HERE / "report_missing.csv"
    t0 = time.time()
    for i, fam in enumerate(todo, 1):
        t = time.time()
        ok, err = fetch(fam, tmp)
        if not ok:
            print(f"  {fam}: could not read from server ({err}) - is the SSH master open?", flush=True)
            if i == 1:
                sys.exit(1)
            continue
        files = {p.name: p for p in (tmp / fam).rglob("*") if p.is_file()}
        rows, missing, mats = [], [], {}
        g = ids[ids.code1 == fam]
        for code in g.code:
            try:
                if code not in files:
                    raise FileNotFoundError("file not on server")
                m = F.read_fasta_matrix(files[code])
                rows.append({"code1": fam, "code": code, **F.pair_counts(m)})
            except Exception as e:
                missing.append({"code1": fam, "code": code, "reason": str(e)[-120:]})
        out = CACHE / f"{fam}.csv.tmp"
        pd.DataFrame(rows).to_csv(out, index=False)
        out.rename(CACHE / f"{fam}.csv")
        if missing:
            pd.DataFrame(missing).to_csv(rep, mode="a", header=not rep.exists(), index=False)
        # consistency scores in the same pass (only if not already computed by the pilot)
        if not a.no_consistency and not (CONS_CACHE / f"{fam}.csv").is_file():
            parts = []
            for al in ALIGNERS:
                ga = g[(g.aligner == al) & g.code.isin(files)]
                msas, codes = [], []
                for code in ga.code:
                    try:
                        msas.append(C.read_fasta(files[code]))
                        codes.append(code)
                    except Exception:
                        pass
                msas_ok = [(c, m) for c, m in zip(codes, msas) if len(m) >= 2]
                if len(msas_ok) < 3:
                    continue
                try:
                    s = C.family_scores([m for _, m in msas_ok])
                except ValueError as e:
                    print(f"  {fam} {al}: consistency skipped ({e})", flush=True)
                    continue
                parts.append(pd.DataFrame({"code1": fam, "code": [c for c, _ in msas_ok], "aligner": al,
                                           "cons_respair": s[:, 0], "cons_respair_gap": s[:, 1], "cons_column": s[:, 2]}))
            if parts:
                o = CONS_CACHE / f"{fam}.csv.tmp"
                pd.concat(parts).to_csv(o, index=False)
                o.rename(CONS_CACHE / f"{fam}.csv")
        shutil.rmtree(tmp / fam, ignore_errors=True)          # deletes the temporary copy on the Mac only
        rate = (time.time() - t0) / i
        print(f"  [{i}/{len(todo)}] {fam}: {len(rows)} MSAs counted, {len(missing)} missing/broken, {time.time()-t:.0f}s"
              f" | ~{rate * (len(todo) - i) / 60:.0f} min left", flush=True)
    left = [f for f in fams if not (CACHE / f"{f}.csv").is_file()]
    print(f"done. {len(fams) - len(left)}/{len(fams)} families cached" + (f"; missing e.g. {left[:5]} - run again" if left else ""))


if __name__ == "__main__":
    main()
