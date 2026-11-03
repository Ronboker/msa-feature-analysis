#!/bin/bash

INPUT_DIR="./family_seq"
BASE_OUT_DIR="./example_data/alternative_msas"
GUIDANCE_PL="$HOME/guidance2/www/Guidance/guidance.pl"
MUSCLE_BIN="/opt/homebrew/Caskroom/miniforge/base/envs/muscle5_env/bin/muscle"
SP_ALT="$HOME/sp_alt"   # symlink — no spaces in path

mkdir -p "$BASE_OUT_DIR"

# Remove gap characters from aligned .tfa → unaligned .fasta
degap() {
    perl -pe 'unless (/^>/) { s/-//g }' "$1" > "$2"
}

# Copy GUIDANCE2 bootstrap MSAs to flat output folder.
# GUIDANCE2 always archives and deletes BP/ on completion, so we extract from the tar.gz.
collect_guidance() {
    local guidance_dir="$1"
    local prefix="$2"
    local dest="$3"
    local archive="$guidance_dir/MSA.${prefix}.Guidance2_AlternativeMSA.tar.gz"

    local already
    already=$(find "$dest" -maxdepth 1 -name "${prefix}_*.fasta" 2>/dev/null | wc -l | tr -d ' ')
    if [ "$already" -ge 400 ]; then
        echo "  Already have $already ${prefix} MSAs — skipping"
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
        echo "  Collected $count ${prefix} MSAs (from archive)"
    else
        echo "  WARNING: no archive found at $archive"
    fi
}

# Extract 400 BaliPhy samples from .P1.fastas (discard first 50% as burn-in)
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

find "$INPUT_DIR" -name "*.tfa" -not -path "*/bali_score_src/*" | sort | while IFS= read -r fasta_file; do

    family_name=$(basename "$fasta_file" .tfa)

    echo "=================================================="
    echo "Processing Family: $family_name"
    echo "=================================================="

    family_out_dir="$BASE_OUT_DIR/$family_name"

    # Skip if already complete
    msa_count=$(find "$family_out_dir" -maxdepth 1 \( -name "*.fas" -o -name "*.fasta" -o -name "*.afa" \) 2>/dev/null | wc -l | tr -d ' ')
    if [ "$msa_count" -ge 1600 ]; then
        echo "  Already done ($msa_count files) — skipping"
        continue
    fi

    mkdir -p "$family_out_dir/guidance_mafft"
    mkdir -p "$family_out_dir/guidance_prank"
    mkdir -p "$family_out_dir/baliphy"

    # De-gap input alignment → unaligned fasta
    UNALIGNED="$(pwd)/$family_out_dir/${family_name}_unaligned.fasta"
    if [ ! -f "$UNALIGNED" ]; then
        degap "$fasta_file" "$UNALIGNED"
        cp "$fasta_file" "$family_out_dir/${family_name}_TRUE.fas"
    fi

    # sp_alt path for GUIDANCE2 (no spaces)
    UNALIGNED_SP="$SP_ALT/example_data/alternative_msas/$family_name/${family_name}_unaligned.fasta"

    # --------------------------------------------------
    # 1. GUIDANCE2 + MAFFT
    # --------------------------------------------------
    echo "Running GUIDANCE2 with MAFFT..."
    G_MAFFT="$SP_ALT/example_data/alternative_msas/$family_name/_guidance_mafft"
    if [ ! -f "$G_MAFFT/MSA.MAFFT.Guidance2_AlternativeMSA.tar.gz" ]; then
        conda run -n sp_env perl "$GUIDANCE_PL" \
            --seqFile "$UNALIGNED_SP" \
            --msaProgram MAFFT \
            --seqType aa \
            --outDir "$G_MAFFT" \
            --program GUIDANCE2 \
            --bootstraps 100
    fi
    collect_guidance "$G_MAFFT" "MAFFT" "$family_out_dir"

    # --------------------------------------------------
    # 2. GUIDANCE2 + PRANK
    # --------------------------------------------------
    echo "Running GUIDANCE2 with PRANK..."
    G_PRANK="$SP_ALT/example_data/alternative_msas/$family_name/_guidance_prank"
    if [ ! -f "$G_PRANK/MSA.PRANK.Guidance2_AlternativeMSA.tar.gz" ]; then
        conda run -n sp_env perl "$GUIDANCE_PL" \
            --seqFile "$UNALIGNED_SP" \
            --msaProgram PRANK \
            --seqType aa \
            --outDir "$G_PRANK" \
            --program GUIDANCE2 \
            --bootstraps 100
    fi
    collect_guidance "$G_PRANK" "PRANK" "$family_out_dir"

    # --------------------------------------------------
    # 3. MUSCLE (Diversified Replicates)
    # --------------------------------------------------
    echo "Running MUSCLE..."
    muscle_count=$(find "$family_out_dir" -maxdepth 1 -name "diversified_replicate.*.afa" 2>/dev/null | wc -l | tr -d ' ')
    if [ "$muscle_count" -lt 400 ]; then
        "$MUSCLE_BIN" \
            -align "$UNALIGNED" \
            -output "$family_out_dir/diversified_replicate.@.afa" \
            -diversified \
            -replicates 400 \
            -threads 8
    else
        echo "  Already have $muscle_count MUSCLE replicates — skipping"
    fi

    # --------------------------------------------------
    # 4. BaliPhy (MCMC sampling)
    # --------------------------------------------------
    echo "Running BaliPhy..."
    baliphy_count=$(find "$family_out_dir" -maxdepth 1 -name "bali_phy_msa.*.fas" 2>/dev/null | wc -l | tr -d ' ')
    if [ "$baliphy_count" -lt 400 ]; then
        (cd "$family_out_dir/baliphy" && conda run -n baliphy_env bali-phy "$UNALIGNED" --iter=4000 -n "$family_name")
        extract_baliphy "$family_out_dir/baliphy" "$family_out_dir"
    else
        echo "  Already have $baliphy_count BaliPhy samples — skipping"
    fi

    total=$(find "$family_out_dir" -maxdepth 1 \( -name "*.fas" -o -name "*.fasta" -o -name "*.afa" \) | wc -l | tr -d ' ')
    echo "Finished $family_name — $total MSA files"
    echo "--------------------------------------------------"
done

echo "All families processed!"
