"""
Resumable version: builds three feature files restricted to the SAME rows
(same code1+code MSAs -> same families), for a fair comparison:

  1. baseline_only.csv   - the original ~155 handcrafted features (no ron pair-count cols)
  2. ron_only.csv        - ONLY the 231 pair-count columns (+ code1, code, taxa_num, target
                            which the training pipeline needs regardless of feature set)
  3. combined_same_rows.csv - everything together (baseline + ron pair-count cols)

Source: orthomam_features_with_pair_counts.csv (produced by merge_ksenia_features.py).
Rows where the ron/pair-count feature could not be computed (NaN) are dropped from
all three outputs, so all three end up with the identical set of MSAs/families.

Resumable: writes progress.json after each fully-completed chunk (all 3 files
flushed), and skips already-done source rows on the next run. Stops itself
after TIME_BUDGET_SEC so it never gets killed mid-chunk (which would corrupt
a file). Just re-run this script again to continue; run until it prints DONE.
"""
import json
import os
import time
import pandas as pd

SRC = "../orthomam_features_with_pair_counts.csv"
TARGET_COL = "dseq_from_true"
NEEDED_FOR_PIPELINE = ["code1", "code", "taxa_num", TARGET_COL]
CHUNKSIZE = 100_000
TIME_BUDGET_SEC = 150

OUT_BASELINE = "baseline_only.csv"
OUT_RON = "ron_only.csv"
OUT_COMBINED = "combined_same_rows.csv"
PROGRESS_FILE = "progress.json"

ALPHABET = sorted(
    ["A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
     "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y", "-"],
    key=lambda c: (c == "-", c)
)

def _key(a, b):
    a, b = a.lower(), b.lower()
    return f"{a}_{b}" if a <= b else f"{b}_{a}"

def _all_pair_keys():
    seen, keys = set(), []
    for a in ALPHABET:
        for b in ALPHABET:
            k = _key(a, b)
            if k not in seen:
                seen.add(k)
                keys.append(k)
    return keys

RON_COLS = _all_pair_keys()
assert len(RON_COLS) == 231

def load_progress():
    if os.path.isfile(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"chunks_done": 0, "rows_read": 0, "rows_kept": 0, "families": []}

def save_progress(p):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(p, f)

def main():
    header = pd.read_csv(SRC, nrows=0).columns.tolist()
    baseline_cols = [c for c in header if c not in RON_COLS]
    missing_ron = [c for c in RON_COLS if c not in header]
    if missing_ron:
        raise SystemExit(f"Expected ron columns missing: {missing_ron}")

    progress = load_progress()
    chunks_done = progress["chunks_done"]
    families = set(progress["families"])
    fresh_start = chunks_done == 0

    print(f"resuming from chunk {chunks_done} "
          f"(rows_read so far: {progress['rows_read']}, rows_kept so far: {progress['rows_kept']})")

    skiprows = None if fresh_start else range(1, 1 + chunks_done * CHUNKSIZE)
    mode = "w" if fresh_start else "a"
    write_header = fresh_start

    start = time.time()
    reader = pd.read_csv(SRC, dtype={"code1": str, "code": str}, chunksize=CHUNKSIZE,
                          skiprows=skiprows, header=0 if fresh_start else None,
                          names=header if not fresh_start else None)

    n_this_run = 0
    for chunk in reader:
        if time.time() - start > TIME_BUDGET_SEC:
            print(f"time budget ({TIME_BUDGET_SEC}s) reached - stopping cleanly, re-run to continue.")
            break

        progress["rows_read"] += len(chunk)
        kept = chunk[chunk[RON_COLS[0]].notna()].copy()
        progress["rows_kept"] += len(kept)
        families.update(kept["code1"].unique())

        kept[baseline_cols].to_csv(OUT_BASELINE, mode=mode, header=write_header, index=False)
        kept[NEEDED_FOR_PIPELINE + RON_COLS].to_csv(OUT_RON, mode=mode, header=write_header, index=False)
        kept.to_csv(OUT_COMBINED, mode=mode, header=write_header, index=False)

        mode = "a"
        write_header = False
        chunks_done += 1
        n_this_run += 1

        progress["chunks_done"] = chunks_done
        progress["families"] = sorted(families)
        save_progress(progress)

    # known ahead of time (counted once separately) - avoids re-scanning the 1.3GB file just to count lines
    TOTAL_SOURCE_ROWS = 545700
    print(f"chunks completed this run: {n_this_run} (total so far: {chunks_done})")
    print(f"rows_read total: {progress['rows_read']}  rows_kept total: {progress['rows_kept']}")
    print(f"distinct families so far: {len(families)}")
    if progress["rows_read"] >= TOTAL_SOURCE_ROWS:
        print("DONE")
    else:
        print(f"NOT DONE YET - ~{TOTAL_SOURCE_ROWS - progress['rows_read']} source rows remaining. Re-run this script.")

if __name__ == "__main__":
    main()
