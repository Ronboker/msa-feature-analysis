"""Sequence-weighted pair counts (31 Oct). New folder, new files only. LAB RULE: the lab server is READ-ONLY
(rsync server -> Mac temp folder; nothing is written on the server; the temp copy is deleted on the Mac).

Same 231 pair types as pairs_balibase/pair_counts_fast.py, but each pair of sequences (i, j) counts w_i * w_j instead
of 1, with Henikoff position-based weights WITH gaps (Henikoff and Henikoff 1994), computed exactly as in the lab's
SoP code (sp_alternative/classes/w_sop_stats.py, compute_seq_w_henikoff_vars; weights sum to 1). Per column, with
S_k = sum of the weights of the sequences that have symbol k, and Q_k = sum of their squared weights:
    same pair k_k : (S_k^2 - Q_k) / 2          different pair k_l : S_k * S_l
(the same formula as compute_w_sp_s_and_sp_ge). With all weights = 1 this gives the ordinary counts.
Output: cache_<dataset>/<fam>.csv (code1, code + 231 columns, same names as the ordinary counts). Resumable.
Needs the SSH master (TAU VPN):
  ssh -fN -o ControlMaster=yes -o ControlPersist=yes -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il
Usage: python stream_weighted_pairs.py --dataset orthomam|balibase [--families F1,F2] [--selftest]
"""
import argparse, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "pairs_balibase"))
import pair_counts_fast as F

REMOTE = "ronboker1@slurmlogin.tau.ac.il"
SSH = "ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPersist=15m -o ControlPath=~/.ssh/cm_%r@%h_%p"
SETS = {"orthomam": dict(ids=LAB / "csv" / "Model_D.csv",
                         dirs=lambda fam: "/groups/pupko/kseniap/DataSets/OrthoMaM_v12a_new/SIM_DISTANT/ALL_MSAs"),
        "balibase": dict(ids=next(p for p in (LAB / "the data" / "balibase_features_w_aligner_090426.csv",
                                               LAB / "csv" / "the data" / "balibase_features_w_aligner_090426.csv") if p.exists()),
                         dirs=lambda fam: {"BBA": "/groups/pupko/kseniap/BaliBase4/RV10/ALL_MSAs_BaliBase",
                                           "BBS": "/groups/pupko/kseniap/BaliBase4/RV11-50/ALL_MSAs_BaliBase11-50"}[fam[:3]])}


def henikoff_with_gaps(matrix):
    """sequence weights as in w_sop_stats.compute_seq_w_henikoff_vars (with gaps), normalized to sum 1"""
    n, L = matrix.shape
    w = np.zeros(n)
    for k in range(L):
        col = matrix[:, k]
        vals, inv, cnt = np.unique(col, return_inverse=True, return_counts=True)
        w += 1.0 / cnt[inv]
    return w / w.sum()


def weighted_pair_counts(matrix, w):
    n, L = matrix.shape
    valid = matrix != 255
    S = np.zeros((L, 21)); Q = np.zeros((L, 21))
    rows, cols = np.nonzero(valid)
    np.add.at(S, (cols, matrix[rows, cols]), w[rows])
    np.add.at(Q, (cols, matrix[rows, cols]), w[rows] ** 2)
    M = S.T @ S
    out = np.zeros(len(F.PAIR_KEYS))
    for a in range(21):
        out[F._PAIR_INDEX[(a, a)]] += (M[a, a] - Q[:, a].sum()) / 2
        for b in range(a + 1, 21):
            out[F._PAIR_INDEX[(a, b)]] += M[a, b]
    return dict(zip(F.PAIR_KEYS, out))


def selftest():
    rng = np.random.default_rng(1)
    for _ in range(20):
        m = rng.integers(0, 21, size=(rng.integers(2, 9), rng.integers(1, 30))).astype(np.uint8)
        ones = weighted_pair_counts(m, np.ones(m.shape[0]))
        plain = F.pair_counts(m)
        assert all(abs(ones[k] - plain[k]) < 1e-9 for k in F.PAIR_KEYS), "w=1 must equal the ordinary counts"
        w = henikoff_with_gaps(m)
        brute = dict.fromkeys(F.PAIR_KEYS, 0.0)            # explicit loop over pairs of sequences
        for c in range(m.shape[1]):
            for i in range(m.shape[0]):
                for j in range(i + 1, m.shape[0]):
                    brute[F._key(F.ALPHABET[m[i, c]], F.ALPHABET[m[j, c]])] += w[i] * w[j]
        fast = weighted_pair_counts(m, w)
        assert all(abs(fast[k] - brute[k]) < 1e-9 for k in F.PAIR_KEYS), "weighted != explicit pair loop"
    print("selftest OK: w=1 equals the ordinary counts; weighted counts equal an explicit loop over sequence pairs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(SETS))
    ap.add_argument("--families", default="all")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    cfg = SETS[a.dataset]; cache = HERE / f"cache_{a.dataset}"; cache.mkdir(exist_ok=True)
    ids = pd.read_csv(cfg["ids"], usecols=["code1", "code"], dtype=str)
    fams = sorted(ids.code1.unique()) if a.families == "all" else a.families.split(",")
    todo = [f for f in fams if not (cache / f"{f}.csv").is_file()]
    print(f"{a.dataset}: {len(fams)} families | {len(fams) - len(todo)} done | {len(todo)} to stream", flush=True)
    tmp = Path(os.path.expanduser(f"~/msa_stream_tmp_weighted_{a.dataset}")); tmp.mkdir(exist_ok=True)
    t0 = time.time()
    for i, fam in enumerate(todo, 1):
        t = time.time()
        r = subprocess.run(["rsync", "-a", "--partial", "-e", SSH, f"{REMOTE}:{cfg['dirs'](fam)}/{fam}", f"{tmp}/"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  {fam}: could not read from server ({r.stderr.strip()[-200:]}) - is the SSH master open?", flush=True)
            if i == 1: sys.exit(1)
            continue
        files = {p.name: p for p in (tmp / fam).rglob("*") if p.is_file()}
        rows, bad = [], 0
        for code in ids.code[ids.code1 == fam]:
            try:
                m = F.read_fasta_matrix(files[code])
                rows.append({"code1": fam, "code": code, **weighted_pair_counts(m, henikoff_with_gaps(m))})
            except Exception:
                bad += 1
        o = cache / f"{fam}.csv.tmp"; pd.DataFrame(rows).to_csv(o, index=False); o.rename(cache / f"{fam}.csv")
        shutil.rmtree(tmp / fam, ignore_errors=True)              # temp copy ON THE MAC only
        rate = (time.time() - t0) / i
        print(f"  [{i}/{len(todo)}] {fam}: {len(rows)} MSAs, {bad} missing/broken, {time.time()-t:.0f}s | ~{rate*(len(todo)-i)/60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
