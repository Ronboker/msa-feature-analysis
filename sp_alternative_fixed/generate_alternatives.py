
import os
import sys
import shutil
import subprocess
from pathlib import Path
## check_tools()
# ── Tool paths (edit if tools are not on PATH) ─────────────────────────────────
GUIDANCE_CMD  = ["perl", "/Users/ronboker/guidance2/www/Guidance/guidance.pl"]
MUSCLE_CMD    = "/opt/homebrew/Caskroom/miniforge/base/envs/muscle5_env/bin/muscle"
BALIPHY_CMD   = ["conda", "run", "-n", "baliphy_env", "bali-phy"]
MAFFT_CMD     = "mafft"

N_BOOTSTRAPS      = 100   # GUIDANCE2 bootstraps per run (MAFFT and PRANK)
N_MUSCLE_REPS     = 400   # MUSCLE diversified replicates
N_BALIPHY_ITER    = 4000  # BaliPhy MCMC iterations
N_BALIPHY_SAMPLES = 400   # MSA samples to extract from BaliPhy output
N_THREADS         = 8


# check_tools()
def check_tools():
    missing = []
    for name, cmd in [
        ("GUIDANCE2", GUIDANCE_CMD if isinstance(GUIDANCE_CMD, str) else GUIDANCE_CMD[0]),
        ("muscle",    MUSCLE_CMD),
        ("bali-phy",  BALIPHY_CMD),
        ("mafft",     MAFFT_CMD),
    ]:
        if not shutil.which(cmd):
            missing.append(f"  {name} ({cmd})")
    if missing:
        print("ERROR: missing tools:")
        print("\n".join(missing))
        print("\nInstall instructions:")
        print("  GUIDANCE2: http://guidance.tau.ac.il/ver2/")
        print("  MUSCLE v5: https://github.com/rcedgar/muscle/releases")
        print("  BaliPhy:   https://www.baliphy.org/")
        sys.exit(1)


def degap_fasta(input_path: Path, output_path: Path):
    """Write a copy of a FASTA file with all gap characters removed."""
    with open(input_path) as fin, open(output_path, "w") as fout:
        for line in fin:
            if line.startswith(">"):
                fout.write(line)
            else:
                fout.write(line.replace("-", "").replace(" ", "").strip() + "\n")


def run(cmd, cwd=None, env=None):
    cmd = [str(c) for c in cmd]
    print(f"    $ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=cwd, env=env)


# ── GUIDANCE2 ──────────────────────────────────────────────────────────────────

_SP_ALT = Path("/Users/ronboker/sp_alt")  # symlink — no spaces in path

def _no_space_path(p: Path) -> str:
    """Route path through ~/sp_alt so guidance shell calls see no spaces."""
    try:
        return str(_SP_ALT / p.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(p.resolve())

def run_guidance(unaligned: Path, msa_program: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cmd = GUIDANCE_CMD if isinstance(GUIDANCE_CMD, list) else [GUIDANCE_CMD]
    run(base_cmd + [
        "--seqFile",    _no_space_path(unaligned),
        "--msaProgram", msa_program,
        "--seqType",    "aa",
        "--outDir",     _no_space_path(out_dir),
        "--program",    "GUIDANCE2",
        "--bootstraps", str(N_BOOTSTRAPS),
    ])


def collect_guidance_msas(guidance_out: Path, msa_program: str, dest_dir: Path):
    """Copy all bootstrap MSAs and the best alignment from a GUIDANCE2 output dir."""
    copied = 0
    # Best alignment (e.g. MSA.MAFFT.aln.With_Names)
    for pattern in [f"MSA.{msa_program}.aln.With*", f"MSA.{msa_program}.aln.best*"]:
        for f in sorted(guidance_out.glob(pattern)):
            shutil.copy(f, dest_dir / f.name)
            copied += 1
    # Bootstrap MSAs (e.g. MAFFT_b0#0051_hhH_tree_47_OP_1.25_Split_51.fasta)
    for f in sorted(guidance_out.glob(f"{msa_program}_b0#*.fasta")):
        shutil.copy(f, dest_dir / f.name)
        copied += 1
    print(f"    collected {copied} {msa_program} MSAs")


# ── MUSCLE ─────────────────────────────────────────────────────────────────────

def run_muscle(unaligned: Path, dest_dir: Path, family_id: str):
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_pattern = str(dest_dir / "diversified_replicate.@.afa")
    run([MUSCLE_CMD,
         "-align", str(unaligned),
         "-output", out_pattern,
         "-diversified",
         "-replicates", str(N_MUSCLE_REPS),
         "-threads", str(N_THREADS),
    ])
    n = len(list(dest_dir.glob("diversified_replicate.*.afa")))
    print(f"    generated {n} MUSCLE replicates")


# ── BaliPhy ────────────────────────────────────────────────────────────────────

def run_baliphy(unaligned: Path, work_dir: Path, family_id: str):
    work_dir.mkdir(parents=True, exist_ok=True)
    base_cmd = BALIPHY_CMD if isinstance(BALIPHY_CMD, list) else [BALIPHY_CMD]
    run(base_cmd + [str(unaligned.resolve()), f"--iter={N_BALIPHY_ITER}", "-n", family_id],
        cwd=work_dir)


def extract_baliphy_msas(work_dir: Path, dest_dir: Path):
    """
    BaliPhy writes all MCMC MSA samples to a single .P1.fastas file.
    Each sample is a FASTA block separated by a blank line.
    We discard the first 50 % (burn-in) and take N_BALIPHY_SAMPLES evenly spaced.
    """
    fastas_files = sorted(work_dir.rglob("*.P1.fastas"))
    if not fastas_files:
        print("    WARNING: no BaliPhy .P1.fastas file found — skipping")
        return 0

    with open(fastas_files[0]) as f:
        raw = f.read()

    # Split into blocks (each block = one MCMC iteration MSA)
    blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]
    burnin = len(blocks) // 2
    usable = blocks[burnin:]

    step = max(1, len(usable) // N_BALIPHY_SAMPLES)
    sampled = usable[::step][:N_BALIPHY_SAMPLES]

    for i, block in enumerate(sampled, start=1):
        out_path = dest_dir / f"bali_phy_msa.{i}.fas"
        out_path.write_text(block + "\n")

    print(f"    extracted {len(sampled)} BaliPhy MSA samples")
    return len(sampled)


# ── Main ───────────────────────────────────────────────────────────────────────

def generate_alternatives(tfa_file: Path, family_id: str, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # De-gap input sequences
    unaligned = output_dir / f"{family_id}_unaligned.fasta"
    degap_fasta(tfa_file, unaligned)

    # Copy true alignment
    shutil.copy(tfa_file, output_dir / f"{family_id}_TRUE.fas")

    # GUIDANCE2 + MAFFT
    print("  [1/4] GUIDANCE2 + MAFFT")
    guidance_mafft_dir = output_dir / "_guidance_mafft"
    run_guidance(unaligned, "MAFFT", guidance_mafft_dir)
    collect_guidance_msas(guidance_mafft_dir, "MAFFT", output_dir)

    # GUIDANCE2 + PRANK
    print("  [2/4] GUIDANCE2 + PRANK")
    guidance_prank_dir = output_dir / "_guidance_prank"
    run_guidance(unaligned, "PRANK", guidance_prank_dir)
    collect_guidance_msas(guidance_prank_dir, "PRANK", output_dir)

    # MUSCLE diversified
    print("  [3/4] MUSCLE diversified")
    run_muscle(unaligned, output_dir, family_id)

    # BaliPhy
    print("  [4/4] BaliPhy")
    baliphy_work = output_dir / "_baliphy"
    run_baliphy(unaligned, baliphy_work, family_id)
    extract_baliphy_msas(baliphy_work, output_dir)

    # Summary
    total = len([f for f in output_dir.iterdir()
                 if f.is_file() and f.suffix in {".fas", ".fasta", ".afa"}])
    print(f"\n  Done — {total} MSA files in {output_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)

# check_tools()
    generate_alternatives(
        tfa_file   = Path(sys.argv[1]),
        family_id  = sys.argv[2],
        output_dir = Path(sys.argv[3]),
    )
