"""
Builds no_sop_plus_ron.csv: same 340 families / same rows as merged_features.csv,
but with ALL 88 SoP-related columns (everything starting with "sp_" - substitution
matrix x gap-open x gap-extend grids, incl. sp_match/sp_mismatch/sp_go/sp_ge and
their HENIKOFF/CLUSTAL-weighted variants) removed. Your 231 pair-count columns
and all other baseline features (entropy, gaps, k-mer, branch-length, parsimony,
taxa_num, msa_length) are kept.

This tests the original hypothesis: can the pair-count feature stand in for the
whole SoP feature family, not just add to it?

Resumable (same pattern as prepare_comparison_datasets.py): writes progress.json,
self-limits to TIME_BUDGET_SEC per call. Re-run until it prints DONE.
"""
import json
import os
import time
import pandas as pd

SRC = "../merged_features.csv"
OUT = "no_sop_plus_ron.csv"
PROGRESS_FILE = "progress.json"
CHUNKSIZE = 100_000
TIME_BUDGET_SEC = 150
TOTAL_SOURCE_ROWS = 544637  # known from earlier full pass over the same source rows


def load_progress():
    if os.path.isfile(PROGRESS_FILE):
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"chunks_done": 0, "rows_read": 0}


def save_progress(p):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(p, f)


def main():
    header = pd.read_csv(SRC, nrows=0).columns.tolist()
    sp_cols = [c for c in header if c.startswith("sp_")]
    keep_cols = [c for c in header if c not in sp_cols]
    print(f"total cols: {len(header)}  sp_ cols removed: {len(sp_cols)}  kept: {len(keep_cols)}")

    progress = load_progress()
    chunks_done = progress["chunks_done"]
    fresh_start = chunks_done == 0

    print(f"resuming from chunk {chunks_done} (rows_read so far: {progress['rows_read']})")

    skiprows = None if fresh_start else range(1, 1 + chunks_done * CHUNKSIZE)
    mode = "w" if fresh_start else "a"
    write_header = fresh_start

    start = time.time()
    reader = pd.read_csv(
        SRC, dtype={"code1": str, "code": str}, usecols=keep_cols,
        chunksize=CHUNKSIZE, skiprows=skiprows,
        header=0 if fresh_start else None,
        names=keep_cols if not fresh_start else None,
    )

    n_this_run = 0
    for chunk in reader:
        if time.time() - start > TIME_BUDGET_SEC:
            print(f"time budget ({TIME_BUDGET_SEC}s) reached - stopping cleanly, re-run to continue.")
            break
        # reorder columns to match keep_cols exactly (usecols doesn't guarantee order on resumed reads)
        chunk = chunk[keep_cols]
        chunk.to_csv(OUT, mode=mode, header=write_header, index=False)
        mode = "a"
        write_header = False
        progress["rows_read"] += len(chunk)
        chunks_done += 1
        progress["chunks_done"] = chunks_done
        save_progress(progress)
        n_this_run += 1

    print(f"chunks completed this run: {n_this_run} (total so far: {chunks_done})")
    print(f"rows_read total: {progress['rows_read']}")
    if progress["rows_read"] >= TOTAL_SOURCE_ROWS:
        print("DONE")
    else:
        print(f"NOT DONE YET - ~{TOTAL_SOURCE_ROWS - progress['rows_read']} rows remaining. Re-run this script.")


if __name__ == "__main__":
    main()
