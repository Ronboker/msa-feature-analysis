"""
GNN embeddings for every MSA, computed ON THE MAC while READING the raw MSAs from the cluster - without
copying the dataset to the Mac and without writing anything on the server.

For each batch of families (default 6 = 6 CPU cores):
  1. read the batch's MSA files from the server into a small temporary folder (rsync, read-only on the server)
  2. compute the embeddings in parallel (embed_family from build_gnn_features.py) -> gnn_cache/<code1>.csv
     (only the small result is kept: code, code1 + 32 gnn_* numbers per MSA)
  3. delete the temporary MSA files, go to the next batch
At any moment only ~one batch of raw MSAs is on the disk. Resumable: families already in gnn_cache are skipped.
When every family is cached, the full table is built on the Mac (build_gnn_features.py, no server access).

Usage (on the Mac, TAU VPN if off campus):
  python stream_gnn_from_server.py --tag orthomam                       # OrthoMaM, Ksenia's folder
  python stream_gnn_from_server.py --tag orthomam --families 23410,348262   # quick test
  python stream_gnn_from_server.py --tag balibase --remote-dir <server path> \
         --features "../../../the data/balibase_features_w_aligner_090426.csv" --out ../../../csv/balibase_features_gnn.csv
"""
import argparse, os, shutil, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
import build_gnn_features as B

REMOTE = "ronboker1@slurmlogin.tau.ac.il"
DEFAULT_DIRS = {"orthomam": "/groups/pupko/kseniap/DataSets/OrthoMaM_v12a_new/SIM_DISTANT/ALL_MSAs"}
SSH = ("ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPersist=15m "   # BatchMode: never wait for a password at night - fail fast instead
       
       "-o ControlPath=~/.ssh/cm_%r@%h_%p")   # one SSH connection reused for all families

def fetch(fam, remote_dir, tmp):
    """read one family folder from the server into tmp/<fam> (read-only on the server side).
    LAB RULE: the lab server is READ-ONLY - nothing is ever created, changed or deleted there.
    rsync here always copies server -> Mac (the server side only reads); the destination must be local."""
    assert ":" not in str(tmp), "destination must be a folder on the Mac"
    r = subprocess.run(["rsync", "-a", "--partial", "--bwlimit=30000", "-e", SSH,
                        f"{REMOTE}:{remote_dir}/{fam}", f"{tmp}/"], capture_output=True, text=True)
    return r.returncode == 0, r.stderr.strip()[-300:]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True, choices=["orthomam", "balibase"])
    p.add_argument("--remote-dir")
    p.add_argument("--features", default=str(B.MERGED))
    p.add_argument("--out", default=str(B.DEFAULT_OUT))
    p.add_argument("--families", default="all")
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--tmp", default=os.path.expanduser("~/msa_stream_tmp"))
    a = p.parse_args()
    remote_dir = a.remote_dir or DEFAULT_DIRS.get(a.tag) or sys.exit("give --remote-dir for " + a.tag)
    tmp = Path(a.tmp); tmp.mkdir(exist_ok=True); B.CACHE.mkdir(exist_ok=True)
    ids = pd.read_csv(a.features, usecols=["code", "code1"], dtype=B.DTYPES)
    fams = sorted(ids["code1"].unique()) if a.families == "all" else a.families.split(",")
    todo = [f for f in fams if not (B.CACHE / f"{f}.csv").is_file()]
    print(f"{len(fams)} families | {len(fams) - len(todo)} already done | {len(todo)} to stream, {a.batch} at a time", flush=True)
    log = Path(f"stream_report_{a.tag}.csv"); t0 = time.time()
    for i in range(0, len(todo), a.batch):
        batch = todo[i:i + a.batch]; ok = []
        for f in batch:
            good, err = fetch(f, remote_dir, tmp)
            (ok.append(f) if good else print(f"  {f}: could not read from server ({err})", flush=True))
        tasks = [(f, ids[ids["code1"] == f], str(tmp)) for f in ok]
        with Pool(min(a.batch, max(len(tasks), 1))) as pool:
            for r in pool.imap_unordered(B.embed_family, tasks):
                pd.DataFrame([r]).to_csv(log, mode="a", header=not log.exists(), index=False)
                print(f"  [{len(fams) - len(todo) + i + len(ok)}/{len(fams)}] {r['code1']}: {r['embedded']}/{r['msas']} embedded, "
                      f"{r['missing']} missing ({r['seconds']}s)", flush=True)
        for f in batch:
            shutil.rmtree(tmp / f, ignore_errors=True)   # deletes the temporary copy ON THE MAC only
        done = i + len(batch); rate = (time.time() - t0) / done
        print(f"  ... {done}/{len(todo)} streamed, ~{rate * (len(todo) - done) / 60:.0f} min left", flush=True)
    left = [f for f in fams if not (B.CACHE / f"{f}.csv").is_file()]
    if left:
        sys.exit(f"{len(left)} families still missing (e.g. {left[:5]}) - run again to retry them")   # exit code 1 -> the night script retries
    if a.families == "all":
        print("all families embedded -> building the full table on the Mac", flush=True)
        subprocess.run([sys.executable, "build_gnn_features.py", "--msa-dir", str(tmp), "--features", a.features,
                        "--out", a.out, "--workers", "1"], check=True)

if __name__ == "__main__":
    main()
