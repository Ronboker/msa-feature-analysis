"""Rebuilds every feature table of the project, in order, from the original tables of Serok et al. and the pair counts.

All tables are written into LAB1/csv (the folder next to the repository); every input is only read.
Steps marked SERVER read the alternative MSAs from the lab server and need server access; their outputs come with the
data bundle (csv/), so a normal reproduction runs steps 2-8 and 11. The table each step writes is listed in
data/README.md ("How every table is built").

Usage:
  python data/build_all_tables.py                 # steps 2-8 and 11 (no server)
  python data/build_all_tables.py --steps 3 5     # only these steps
  python data/build_all_tables.py --all           # all 11 steps, including the SERVER steps 1, 9, 10
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # msa-feature-analysis
CSV = ROOT.parent / "csv"                           # LAB1/csv
B = ROOT / "data" / "builders"
IE = ROOT / "merge_feature" / "indel_experiment"
PY = sys.executable


def run(cwd, *args):
    """python <args> in folder cwd; stops everything if the script fails"""
    cwd = Path(cwd)
    cwd.mkdir(parents=True, exist_ok=True)
    print(f"\n$ (cd {cwd}) python {' '.join(map(str, args))}", flush=True)
    subprocess.run([PY, *map(str, args)], cwd=cwd, check=True)


def run_until_done(cwd, progress_file, *args):
    """the scripts that stop after ~150 s (time/memory limits) and continue where they stopped: run them again until
    their progress file says -1"""
    prog = Path(cwd) / progress_file
    while not (prog.exists() and prog.read_text().strip() == "-1"):
        print(f"\n$ (cd {cwd}) python {' '.join(map(str, args))}", flush=True)
        subprocess.run([PY, *map(str, args)], cwd=cwd)


def step1():
    """SERVER - join the pair counts of every OrthoMaM MSA (the data/combined.csv computed on the lab cluster with
    my_new_feature.py) with the original table -> csv/the data/orthomam_features_with_pair_counts.csv"""
    run(CSV / "the data", ROOT / "analysis" / "04_pair_counts" / "merge_ksenia_features.py")
    link = ROOT / "merge_feature" / "orthomam_features_with_pair_counts.csv"
    if not link.exists():
        link.symlink_to(CSV / "the data" / "orthomam_features_with_pair_counts.csv")


def step2():
    """the OrthoMaM table with the pair counts, rows without pair counts dropped (544,637 MSAs, 340 MSA-batches)
    -> csv/the data/merged_features.csv"""
    d = ROOT / "merge_feature" / "ron_feature_experiment_full"
    while True:                                     # resumable, prints DONE at the end
        print(f"\n$ (cd {d}) python prepare_comparison_datasets.py", flush=True)
        r = subprocess.run([PY, "prepare_comparison_datasets.py"], cwd=d, capture_output=True, text=True)
        print(r.stdout[-2000:], r.stderr[-2000:])
        if "DONE" in r.stdout:
            break
        if r.returncode != 0:
            sys.exit("prepare_comparison_datasets.py failed")
    run(B, B / "make_merged_features.py")


def step3():
    """Model D (153 features) = orthomam_first_model, merged_features_ordered (153 + 231), Model A, B, C
    (column order from the 1,000-row samples in csv/samples_1000_rows, part of the data bundle)"""
    run(IE, "export_full_csvs.py")
    shutil.copyfile(CSV / "orthomam_first_model.csv", CSV / "Model_D.csv")


def step4():
    """amino-acid group counts (Dayhoff, hydrophobic/polar) instead of / on top of the pair counts"""
    d = CSV / "aa_groups_A"
    d.mkdir(exist_ok=True)
    for g in ("dayhoff", "hp"):
        run_until_done(d, f"Model_A_{g}.progress", B / "aa_groups_A" / "build_aa_groups_A.py", g)
        run_until_done(d, f"Model_D_{g}.progress", B / "aa_groups_A" / "build_aa_groups_D.py", g)


def step5():
    """E (D without the 12 substitution SoP, plus 231 pairs), D-NoSubSoP, D-NoSubSoP + Dayhoff; E-NoGapSoP and D - 16"""
    for sub, script in (("replace_unweighted_sop", "build_replace_sop.py"), ("replace_unw16_sop", "build_replace_unw16.py")):
        d = CSV / sub
        d.mkdir(exist_ok=True)
        run_until_done(d, "build.progress", B / sub / script)


def step6():
    """Model A reduced to one column per feature cluster (cluster mean / cluster representative)"""
    d = CSV / "clustered_A"
    run(d, B / "clustered_A" / "build_clusters_A.py", "cluster")
    for k in ("mean", "rep"):
        run_until_done(d, f"Model_A_cluster_{k}.progress", B / "clustered_A" / "build_clusters_A.py", "write", k)


def step7():
    """B_total (simulated): the 20 residue-gap counts merged into one column"""
    run(IE, "build_b_total.py", "sim")


def step8():
    """forward selection with Ridge, then the tables with its first 10/20/40/60 features"""
    d = ROOT / "analysis" / "03_linear_models" / "forward_selection"
    for s in ("fs_prep.py", "fs_run.py", "fs_make_csvs.py"):
        run(d, s)


def step9():
    """SERVER - BAliBASE pair counts -> csv/balibase/BAliBASE_Merged.csv, BAliBASE_Model_E.csv"""
    d = ROOT / "merge_feature" / "pairs_balibase"
    run(d, "stream_pairs_balibase.py")
    run(d, "build_balibase_csvs.py")


def step10():
    """SERVER - consistency scores, then Model_D_cons / Model_E_cons (simulated and BAliBASE)"""
    d = ROOT / "analysis" / "05_consistency"
    run(d, "consistency_pilot.py", "--all")
    run(d, "consistency_pilot.py", "--all", "--dataset", "balibase")
    run(d, "build_consistency_csv.py")
    run(d, "build_consistency_csv.py", "--dataset", "balibase")


def step11():
    """every other BAliBASE feature set (A, B, C, D-NoSubSoP, E-NoGapSoP, E_gap21, C_gap21, *_noguid, D_cons_nostruct, B_total)"""
    run(IE, "build_balibase_tables.py")
    run(IE, "build_b_total.py", "emp")


STEPS = {i: f for i, f in enumerate([step1, step2, step3, step4, step5, step6, step7, step8, step9, step10, step11], 1)}
SERVER = {1, 9, 10}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, nargs="*", help="run only these steps")
    ap.add_argument("--all", action="store_true", help="also the SERVER steps 1, 9, 10")
    a = ap.parse_args()
    steps = a.steps or [i for i in STEPS if a.all or i not in SERVER]
    for i in steps:
        print(f"\n===== step {i}: {STEPS[i].__doc__.strip().splitlines()[0]}", flush=True)
        STEPS[i]()
    print(f"\nDone. The tables are in {CSV} (see data/README.md).")


if __name__ == "__main__":
    main()
