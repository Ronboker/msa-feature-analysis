#!/bin/bash
# Run this after run_msa_pipeline.sh finishes to fix any families with missing MSAs.
# Handles: unextracted GUIDANCE2 archives, missing BaliPhy runs.

BASE_OUT_DIR="$HOME/sp_alt/example_data/alternative_msas"
GUIDANCE_PL="$HOME/guidance2/www/Guidance/guidance.pl"
SP_ALT="$HOME/sp_alt"

extract_archive() {
    local archive="$1"
    local prefix="$2"
    local dest="$3"

    local already
    already=$(find "$dest" -maxdepth 1 -name "${prefix}_*.fasta" 2>/dev/null | wc -l | tr -d ' ')
    if [ "$already" -ge 400 ]; then
        echo "  $prefix: already have $already files — skipping"
        return
    fi

    if [ -f "$archive" ]; then
        local tmpdir
        tmpdir=$(mktemp -d)
        tar -xzf "$archive" -C "$tmpdir"
        find "$tmpdir" -name "*.fasta" | while IFS= read -r f; do
            cp "$f" "$dest/${prefix}_$(basename "$f")"
        done
        local count
        count=$(find "$tmpdir" -name "*.fasta" | wc -l | tr -d ' ')
        rm -rf "$tmpdir"
        echo "  $prefix: extracted $count files from archive"
    else
        echo "  $prefix: no archive found — GUIDANCE2 may have failed"
    fi
}

extract_baliphy() {
    local work_dir="$1"
    local dest="$2"
    conda run -n sp_env python3 - "$work_dir" "$dest" <<'PYEOF'
import sys, pathlib
work = pathlib.Path(sys.argv[1])
dest = pathlib.Path(sys.argv[2])
fastas_files = sorted(work.rglob("*.P1.fastas"))
if not fastas_files:
    print("  WARNING: no .P1.fastas file found")
    sys.exit(0)
raw = fastas_files[0].read_text()
blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]
burnin = len(blocks) // 2
usable = blocks[burnin:]
step = max(1, len(usable) // 400)
sampled = usable[::step][:400]
for i, block in enumerate(sampled, start=1):
    (dest / f"bali_phy_msa.{i}.fas").write_text(block + "\n")
print(f"  Extracted {len(sampled)} BaliPhy samples")
PYEOF
}

for family_dir in "$BASE_OUT_DIR"/*/; do
    family_name=$(basename "$family_dir")
    echo "=================================================="
    echo "Checking $family_name"

    # --- MAFFT ---
    extract_archive \
        "$family_dir/_guidance_mafft/MSA.MAFFT.Guidance2_AlternativeMSA.tar.gz" \
        "MAFFT" "$family_dir"

    # --- PRANK ---
    extract_archive \
        "$family_dir/_guidance_prank/MSA.PRANK.Guidance2_AlternativeMSA.tar.gz" \
        "PRANK" "$family_dir"

    # --- BaliPhy ---
    baliphy_count=$(find "$family_dir" -maxdepth 1 -name "bali_phy_msa.*.fas" 2>/dev/null | wc -l | tr -d ' ')
    if [ "$baliphy_count" -lt 400 ]; then
        unaligned="$family_dir/${family_name}_unaligned.fasta"
        baliphy_work="$family_dir/baliphy"
        if [ -d "$baliphy_work" ] && find "$baliphy_work" -name "*.P1.fastas" | grep -q .; then
            echo "  BaliPhy: extracting samples from existing run..."
            extract_baliphy "$baliphy_work" "$family_dir"
        elif [ -f "$unaligned" ]; then
            echo "  BaliPhy: running from scratch..."
            mkdir -p "$baliphy_work"
            (cd "$baliphy_work" && conda run -n baliphy_env bali-phy "$unaligned" --iter=4000 -n "$family_name")
            extract_baliphy "$baliphy_work" "$family_dir"
        else
            echo "  BaliPhy: unaligned fasta not found — skipping"
        fi
    else
        echo "  BaliPhy: already have $baliphy_count files — skipping"
    fi

    # --- Summary ---
    mafft=$(find "$family_dir" -maxdepth 1 -name "MAFFT_*.fasta" 2>/dev/null | wc -l | tr -d ' ')
    prank=$(find "$family_dir" -maxdepth 1 -name "PRANK_*.fasta" 2>/dev/null | wc -l | tr -d ' ')
    muscle=$(find "$family_dir" -maxdepth 1 -name "diversified_replicate.*.afa" 2>/dev/null | wc -l | tr -d ' ')
    baliphy=$(find "$family_dir" -maxdepth 1 -name "bali_phy_msa.*.fas" 2>/dev/null | wc -l | tr -d ' ')
    total=$((mafft + prank + muscle + baliphy))
    echo "  Result: MAFFT=$mafft PRANK=$prank MUSCLE=$muscle BaliPhy=$baliphy → total=$total"
done

echo ""
echo "Recovery complete!"
