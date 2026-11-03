"""
Checks that an MSA folder (e.g. the one on the lab server) has the FASTA file
of every MSA in merged_features, before running the full GNN extraction.

Expected layout: <msa-dir>/<code1>/<code>  (code is the file name, e.g.
MAFFT_b0#0051_..._Split_51.fasta). <msa-dir>/<code1>/<code>.fasta also works.

Exit code 0 if every family has all its files, 1 otherwise.

Usage:
    python check_msa_dir.py --msa-dir /path/to/alternative_msas
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

LAB = Path(__file__).resolve().parents[3]
MERGED = LAB / "csv" / "merged_features_ordered.csv"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--msa-dir", required=True)
    parser.add_argument("--features", default=str(MERGED))
    args = parser.parse_args()
    msa_dir = Path(args.msa_dir)
    if not msa_dir.is_dir():
        sys.exit(f"not a folder: {msa_dir}")

    df = pd.read_csv(args.features, usecols=["code", "code1"], dtype=str)
    rows = []
    for fam, g in df.groupby("code1"):
        fam_dir = msa_dir / fam
        if (fam_dir / fam).is_dir():   # Ksenia's cluster layout: <msa-dir>/<code1>/<code1>/<code>
            fam_dir = fam_dir / fam
        files = set(os.listdir(fam_dir)) if fam_dir.is_dir() else set()
        found = sum(c in files or f"{c}.fasta" in files for c in g["code"])
        rows.append({"code1": fam, "msas": len(g), "found": found, "folder_exists": fam_dir.is_dir()})
    report = pd.DataFrame(rows)

    complete = (report["found"] == report["msas"]).sum()
    print(f"families: {len(report)} | complete: {complete} | partial: "
          f"{((report['found'] > 0) & (report['found'] < report['msas'])).sum()} | "
          f"no folder: {(~report['folder_exists']).sum()}")
    print(f"MSAs found: {report['found'].sum()} / {report['msas'].sum()}")
    incomplete = report[report["found"] < report["msas"]]
    if len(incomplete):
        incomplete.to_csv("msa_dir_missing.csv", index=False)
        print(f"{len(incomplete)} incomplete families listed in msa_dir_missing.csv")
    sys.exit(0 if complete == len(report) else 1)


if __name__ == "__main__":
    main()
