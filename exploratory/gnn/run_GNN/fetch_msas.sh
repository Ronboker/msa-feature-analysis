#!/bin/bash
# Copies the alternative-MSA folders of the 340 OrthoMaM families (families.txt)
# from the university server to this computer. Everything is computed locally
# afterwards - on the server this only reads files (no installs, no jobs).
#
# The source is either an ssh path or a folder where the server share is mounted:
#   ./fetch_msas.sh user@server.university.ac.il:/path/to/alternative_msas
#   ./fetch_msas.sh /Volumes/lab_share/path/to/alternative_msas
# Destination (default): lab/the data/alternative_msas/<code1>/...
#
# rsync is resumable: if the copy stops, run the same command again and it
# continues from where it stopped. About 50 MB per family, ~17 GB in total.
set -e
SRC="${1%/}"
DEST="${2:-$(cd "$(dirname "$0")/../.." && pwd)/the data/alternative_msas}"
[ -z "$SRC" ] && { echo "usage: $0 <user@host:/path/to/alternative_msas | /mounted/path> [destination]"; exit 1; }
cd "$(dirname "$0")"
mkdir -p "$DEST" logs

echo "copying $(wc -l < families.txt | tr -d ' ') families"
echo "  from: $SRC"
echo "  to:   $DEST"
# --files-from lists the family folders; -r copies each one with its contents.
# (only options that macOS's built-in openrsync also supports)
rsync -a -r --partial --files-from=families.txt "$SRC/" "$DEST/" 2>&1 | tee logs/fetch_msas.log
echo "copied: $(find "$DEST" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ') family folders, $(du -sh "$DEST" | cut -f1)"

echo "copy finished - checking coverage:"
python check_msa_dir.py --msa-dir "$DEST" || echo "some MSAs are missing - see msa_dir_missing.csv"
