#!/usr/bin/env python3
"""
run_all_families.py — Run generate_alternatives.py for every .tfa file in family_seq/.

Output structure:
    example_data/alternative_msas/<family_id>/   (one directory per family)

Usage:
    python run_all_families.py [--dry-run] [--skip-existing]
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT  = Path(__file__).resolve().parent
FAMILY_SEQ    = PROJECT_ROOT / "family_seq"
OUTPUT_BASE   = PROJECT_ROOT / "example_data" / "alternative_msas"
GENERATE_SCRIPT = PROJECT_ROOT / "generate_alternatives.py"

# Sub-directories to exclude (scoring tool source, not sequence families)
EXCLUDE_DIRS  = {"bali_score_src"}


def find_families() -> list[tuple[Path, str]]:
    """Return (tfa_path, family_id) for every .tfa file under family_seq/."""
    families = []
    for tfa in sorted(FAMILY_SEQ.rglob("*.tfa")):
        if any(part in EXCLUDE_DIRS for part in tfa.parts):
            continue
        family_id = tfa.stem
        families.append((tfa, family_id))
    return families


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run",      action="store_true",
                        help="Print commands without running them")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip families whose output directory already exists")
    args = parser.parse_args()

    families = find_families()
    print(f"Found {len(families)} families in {FAMILY_SEQ}")

    skipped = 0
    for i, (tfa_path, family_id) in enumerate(families, start=1):
        out_dir = OUTPUT_BASE / family_id
        if args.skip_existing and out_dir.exists():
            skipped += 1
            continue

        print(f"\n[{i}/{len(families)}] {family_id}  ({tfa_path.relative_to(PROJECT_ROOT)})")

        cmd = [sys.executable, str(GENERATE_SCRIPT),
               str(tfa_path), family_id, str(out_dir)]

        if args.dry_run:
            print(f"  DRY RUN: {' '.join(cmd)}")
            continue

        result = subprocess.run(cmd)
        if result.returncode != 0:
            print(f"  ERROR: generate_alternatives.py failed for {family_id} — continuing")

    if skipped:
        print(f"\nSkipped {skipped} already-processed families (--skip-existing).")
    print("\nAll done.")


if __name__ == "__main__":
    main()
