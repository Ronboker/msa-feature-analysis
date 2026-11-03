"""
Full GNN feature extraction: 16 MSA-GNN + 16 Tree-GNN embedding columns for
every MSA in merged_features, then merged onto it.

- One family at a time, in parallel (--workers); every finished family is cached
  in gnn_cache/<code1>.csv, so an interrupted run resumes where it stopped.
- The extractors are untrained, seeded networks (LAB2/classes), so every worker
  and every run produce the same embeddings.
- MSAs whose FASTA is missing get zeros (counted in the report) - run
  check_msa_dir.py first.

Output (default): lab/csv/merged_features_gnn.csv = merged_features_ordered.csv
(same rows, same order) + 32 gnn_* columns. With --families, only those families.

Usage:
    python build_gnn_features.py --msa-dir /path/to/alternative_msas [--workers 6]
    python build_gnn_features.py --msa-dir ... --families 23410,348262 --out test.csv
"""
import argparse
import contextlib
import io
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

LAB = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(LAB.parent / "LAB2"))  # lab/LAB2: a copy of sp_alternative with classes/ from this folder

MERGED = LAB / "csv" / "merged_features_ordered.csv"
DEFAULT_OUT = LAB / "csv" / "merged_features_gnn.csv"
CACHE = Path(__file__).resolve().parent / "gnn_cache"
DTYPES = {"code": str, "code1": str}
EMBEDDING_DIM = 16


def embed_family(task: tuple[str, pd.DataFrame, str]) -> dict:
    """Embeds one family's MSAs and caches the result; returns its counts."""
    from classes.msa_gnn_service import MSAGNNService
    from classes.tree_gnn_service import TreeGNNService

    fam, rows, msa_dir = task
    start = time.time()
    tmp = CACHE / f"{fam}.tmp"
    counts, parts = {}, []
    for name, service in [("msa", MSAGNNService(EMBEDDING_DIM, msa_dir)),
                          ("tree", TreeGNNService(EMBEDDING_DIM, msa_dir))]:
        # the NJ tree code prints every distance matrix - swallow it, keep the counts line
        with contextlib.redirect_stdout(io.StringIO()) as out:
            parts.append(service.generate_csv(rows, str(tmp)))
        m = re.search(r"(\d+)/\d+ MSAs embedded, (\d+) FASTA files not found, (\d+) failed", out.getvalue())
        counts[name] = tuple(int(x) for x in m.groups())
    emb = parts[0].merge(parts[1], on=["code", "code1"])
    emb.to_csv(tmp, index=False)
    tmp.rename(CACHE / f"{fam}.csv")  # atomic: a family is cached only once complete
    return {"code1": fam, "msas": len(rows), "embedded": min(c[0] for c in counts.values()),
            "missing": max(c[1] for c in counts.values()), "failed": max(c[2] for c in counts.values()),
            "seconds": round(time.time() - start, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--msa-dir", required=True)
    parser.add_argument("--families", default="all", help="'all' or comma-separated code1 values")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--features", default=str(MERGED),
                        help="feature table whose rows get embeddings (default: OrthoMaM merged_features_ordered.csv; for BAliBASE pass balibase_features_w_aligner_090426.csv)")
    args = parser.parse_args()

    ids = pd.read_csv(args.features, usecols=["code", "code1"], dtype=DTYPES)
    families = sorted(ids["code1"].unique()) if args.families == "all" else args.families.split(",")
    CACHE.mkdir(exist_ok=True)
    todo = [f for f in families if not (CACHE / f"{f}.csv").is_file()]
    print(f"{len(families)} families | {len(families) - len(todo)} already cached | {len(todo)} to embed "
          f"with {args.workers} workers")

    tasks = [(f, ids[ids["code1"] == f], args.msa_dir) for f in todo]
    report = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(embed_family, tasks), 1):
            report.append(r)
            print(f"  [{i}/{len(tasks)}] {r['code1']}: {r['embedded']}/{r['msas']} embedded, "
                  f"{r['missing']} missing, {r['failed']} failed ({r['seconds']}s)", flush=True)
    if report:
        pd.DataFrame(report).to_csv("gnn_extraction_report.csv", index=False)

    emb = pd.concat(pd.read_csv(CACHE / f"{f}.csv", dtype=DTYPES) for f in families)
    n_zero = int((emb.filter(like="gnn_").abs().sum(axis=1) == 0).sum())
    gcols = [c for c in emb.columns if c.startswith("gnn_")]
    nan_rows = emb[emb[gcols].isna().any(axis=1)]
    if len(nan_rows):   # a GNN pass returned NaN for these MSAs -> same policy as missing FASTA: zeros
        print(f"{len(nan_rows)} MSAs had NaN embeddings -> set to 0: {nan_rows[['code1','code']].values.tolist()[:10]}")
        emb[gcols] = emb[gcols].fillna(0.0)
    print(f"embeddings: {len(emb)} MSAs, {n_zero} all-zero (missing or failed)")

    written = 0
    for i, chunk in enumerate(pd.read_csv(args.features, dtype=DTYPES, chunksize=100_000)):
        chunk = chunk[chunk["code1"].isin(families)]
        merged = chunk.merge(emb, on=["code", "code1"], how="left")
        assert len(merged) == len(chunk) and not merged.filter(like="gnn_").isna().any().any()
        merged.to_csv(args.out, mode="w" if written == 0 else "a", header=written == 0, index=False)
        written += len(merged)
    print(f"DONE - {written} rows -> {args.out}")


if __name__ == "__main__":
    main()
