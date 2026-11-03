"""
GUIDANCE-type consistency scores (report 3.2.3 and 4.5) for N families, computed on the Mac while reading
the raw alternative MSAs from the lab server (read-only, same pattern as gnn_poc/stream_gnn_from_server.py).

For each family: rsync server -> Mac temp folder (the server side only reads), compute the 3 consistency
scores per MSA inside each aligner (consistency_scores.py), save cache/<code1>.csv, delete the temp copy on
the Mac. Resumable (families already in cache/ are skipped). Then runs consistency_evaluate.py.

The lab server is read-only for us: nothing is created, changed or deleted there.
Needs the SSH master first (TAU VPN off campus):
  ssh -fN -o ControlMaster=yes -o ControlPersist=yes -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il
Usage:
  python consistency_pilot.py                      # 20 random families (seed 0) + the 2 local example families
  python consistency_pilot.py --n 40               # more families
  python consistency_pilot.py --local-only         # only the 2 families in sp_alternative/example_data (no server)
  python consistency_pilot.py --dataset balibase   # BAliBASE (empirical, 294 families: BBA* in RV10, BBS* in RV11-50)
  python consistency_pilot.py --all                # all 340 families (full run, several hours), then
                                                   # python build_consistency_csv.py  (Model_D_cons.csv, Model_E_cons.csv)
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import consistency_scores as C

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2]
FEATS = LAB / "csv" / "Model_D.csv"
FEATS_BALIBASE = LAB / "the data" / "balibase_features_w_aligner_090426.csv"
BALIBASE_DIRS = {"BBA": "/groups/pupko/kseniap/BaliBase4/RV10/ALL_MSAs_BaliBase",
                 "BBS": "/groups/pupko/kseniap/BaliBase4/RV11-50/ALL_MSAs_BaliBase11-50"}
DATASET = "orthomam"
LOCAL = LAB / "sp_alternative" / "example_data" / "alternative_msas"
CACHE = HERE / "cache"
REMOTE = "ronboker1@slurmlogin.tau.ac.il"
REMOTE_DIR = "/groups/pupko/kseniap/DataSets/OrthoMaM_v12a_new/SIM_DISTANT/ALL_MSAs"
SSH = "ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPersist=15m -o ControlPath=~/.ssh/cm_%r@%h_%p"
ALIGNERS = ["mafft", "prank", "muscle", "baliphy"]
SUB = 100        # stability check: scores also from only 100 alternatives (pilot); 0 = off (set by --no-sub)


def fetch(fam, tmp):
    """server -> Mac only (rsync source = server, destination = local temp folder)"""
    assert ":" not in str(tmp), "destination must be a folder on the Mac"
    src_dir = BALIBASE_DIRS[fam[:3]] if DATASET == "balibase" else REMOTE_DIR
    r = subprocess.run(["rsync", "-a", "--partial", "-e", SSH, f"{REMOTE}:{src_dir}/{fam}", f"{tmp}/"],
                       capture_output=True, text=True)
    return r.returncode == 0, r.stderr.strip()[-300:]


GUIDANCE_DIR = "/groups/pupko/kseniap/DataSets/OrthoMaM_v12a_new/SIM_DISTANT"
DEFAULT_CODE = {"mafft": "MSA.MAFFT.aln.With_Names", "prank": "MSA.PRANK.aln.With_Names"}
DEFAULT_SCORES = {}   # (family, aligner) -> our (res-pair, column) score of the default MSA


def guidance_check(fam, tmp, scored):
    """Validation: GUIDANCE's own saved score for the default MAFFT / PRANK MSA (MAFFT_GUIDANCE/<fam>/
    MSA.MAFFT.Guidance2_msa.scr, read-only) vs our score for the same MSA. Only one small file per aligner."""
    rows = []
    for al, tag in (("mafft", "MAFFT"), ("prank", "PRANK")):
        dst = Path(tmp) / f"{fam}_{tag}_msa.scr"
        r = subprocess.run(["rsync", "-a", "-e", SSH, f"{REMOTE}:{GUIDANCE_DIR}/{tag}_GUIDANCE/{fam}/MSA.{tag}.Guidance2_msa.scr",
                            str(dst)], capture_output=True, text=True)
        if r.returncode != 0 or not dst.is_file():
            continue
        txt = dst.read_text()
        dst.unlink()   # temp copy on the Mac only
        g = {k: float(v) for k, v in re.findall(r"#(MEAN_RES_PAIR_SCORE|MEAN_COL_SCORE)\s+([0-9.eE+-]+)", txt)}
        n_alt = re.search(r"#N_ALT\s+(\d+)", txt)
        ours = DEFAULT_SCORES.get((fam, al), (None, None))
        rows.append({"code1": fam, "aligner": al, "guidance_res_pair": g.get("MEAN_RES_PAIR_SCORE"),
                     "guidance_col": g.get("MEAN_COL_SCORE"), "guidance_n_alt": int(n_alt.group(1)) if n_alt else None,
                     "ours_respair": ours[0], "ours_column": ours[1]})
    if rows:
        out = HERE / "results" / "guidance_check.csv"
        out.parent.mkdir(exist_ok=True)
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)


def find_files(root):
    return {p.name: p for p in Path(root).rglob("*") if p.is_file()}


def score_family(fam, rows, root):
    files = find_files(root)
    out = []
    for al in ALIGNERS:
        g = rows[(rows["aligner"] == al) & rows["code"].isin(files)]
        if len(g) < 3:
            print(f"  {fam} {al}: only {len(g)} files found - skipped", flush=True)
            continue
        msas = [C.read_fasta(files[c]) for c in g["code"]]
        s = C.family_scores(msas)
        d = pd.DataFrame({"code1": fam, "code": g["code"].to_numpy(), "aligner": al,
                          "cons_respair": s[:, 0], "cons_respair_gap": s[:, 1], "cons_column": s[:, 2]})
        # stability check (does the score depend on how many alternatives were generated?): the same scores
        # computed from a random subset of SUB alternatives only (NaN for MSAs outside the subset)
        if SUB and len(msas) > SUB:
            rng = np.random.default_rng(int(fam) if fam.isdigit() else 0)
            pick = np.sort(rng.choice(len(msas), SUB, replace=False))
            ss = C.family_scores([msas[i] for i in pick])
            for j, c in enumerate(["cons_respair", "cons_respair_gap", "cons_column"]):
                d[f"{c}_sub{SUB}"] = np.nan
                d.loc[d.index[pick], f"{c}_sub{SUB}"] = ss[:, j]
        out.append(d)
        # GUIDANCE check: score the default MSA (not a row in the CSV) against this aligner's alternatives,
        # i.e. exactly what GUIDANCE's MEAN_RES_PAIR_SCORE / MEAN_COL_SCORE measure
        if al in DEFAULT_CODE and DEFAULT_CODE[al] in files:
            sd = C.family_scores([C.read_fasta(files[DEFAULT_CODE[al]])] + msas)
            DEFAULT_SCORES[(fam, al)] = (sd[0, 0], sd[0, 2])
    return pd.concat(out) if out else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--all", action="store_true", help="all 340 families (full run)")
    ap.add_argument("--tmp", default=os.path.expanduser("~/msa_stream_tmp_consistency"))
    ap.add_argument("--no-sub", action="store_true", help="skip the 100-alternative stability check")
    ap.add_argument("--dataset", choices=["orthomam", "balibase"], default="orthomam")
    a = ap.parse_args()
    global SUB, DATASET, CACHE
    DATASET = a.dataset
    if DATASET == "balibase":
        CACHE = HERE / "cache_balibase"
    if a.no_sub or a.all:
        SUB = 0
    CACHE.mkdir(exist_ok=True)
    ids = pd.read_csv(FEATS_BALIBASE if DATASET == "balibase" else FEATS, usecols=["code1", "code", "aligner"], dtype=str)
    local = [f for f in ("23410", "348262") if (LOCAL / f).is_dir()] if DATASET == "orthomam" else []
    for f in local:                                         # local example families: no server needed
        if not (CACHE / f"{f}.csv").is_file():
            t = time.time()
            r = score_family(f, ids[ids.code1 == f], LOCAL / f)
            r.to_csv(CACHE / f"{f}.csv", index=False)
            print(f"  {f} (local): {len(r)} MSAs, {time.time() - t:.0f}s", flush=True)
    if not a.local_only:
        rng = np.random.default_rng(a.seed)
        pool = sorted(set(ids.code1) - set(local) - {"131540"})     # 131540 has missing alternatives
        if a.all:
            fams = sorted(set(ids.code1) - set(local))
        else:
            fams = list(rng.choice(pool, size=min(a.n, len(pool)), replace=False))
        todo = [f for f in fams if not (CACHE / f"{f}.csv").is_file()]
        print(f"{len(fams)} server families, {len(fams) - len(todo)} already cached, {len(todo)} to stream", flush=True)
        tmp = Path(a.tmp)
        tmp.mkdir(exist_ok=True)
        for i, f in enumerate(todo, 1):
            t = time.time()
            ok, err = fetch(f, tmp)
            if not ok:
                print(f"  {f}: could not read from server ({err}) - is the SSH master open?", flush=True)
                if i == 1:
                    sys.exit(1)
                continue
            r = score_family(f, ids[ids.code1 == f], tmp / f)
            if r is not None:
                tmp_out = CACHE / f"{f}.csv.tmp"
                r.to_csv(tmp_out, index=False)
                tmp_out.rename(CACHE / f"{f}.csv")
            shutil.rmtree(tmp / f, ignore_errors=True)   # deletes the temporary copy on the Mac only
            if DATASET == "orthomam":
                guidance_check(f, tmp, r)
            print(f"  [{i}/{len(todo)}] {f}: {0 if r is None else len(r)} MSAs scored, {time.time()-t:.0f}s", flush=True)
    subprocess.run([sys.executable, str(HERE / "consistency_evaluate.py"), "--dataset", DATASET], check=False)


if __name__ == "__main__":
    main()
