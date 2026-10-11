#!/bin/bash
# Helps find the MSA folder on the server when its path isn't known: lists the
# folders named after a known family (23410) and the ones holding a known MSA
# file. Read-only - it runs `find` over ssh, nothing is written, installed or
# started on the server. Skip it if you already have the path (ask the lab).
#
# Usage: ./locate_msa_dir.sh user@server.university.ac.il [search_root]
#        search_root defaults to your home folder on the server (~)
set -e
HOST="$1"; ROOT="${2:-~}"
[ -z "$HOST" ] && { echo "usage: $0 user@host [search_root]"; exit 1; }
KNOWN_FILE="MAFFT_b0#0051_hhH_tree_47_OP_1.2558167082838578_Split_51.fasta"  # an MSA of family 23410

ssh "$HOST" "find $ROOT -maxdepth 8 \( -type d -name 23410 -o -type f -name '$KNOWN_FILE' \) 2>/dev/null | head -20"
echo
echo "The MSA folder is the parent of the '23410' folder that holds the .fasta files,"
echo "e.g. /x/y/alternative_msas/23410/...fasta  ->  use /x/y/alternative_msas"
