"""Report 3.5 (submitted report), "Alternative MSAs are structured by aligner" + Fig. 8.

Result: in all 60 MSA-batches (30 simulated, 30 empirical) the alternatives group by aligner (PERMANOVA, q < 0.003);
the aligner explains a median of 34% of the distances; the dispersion differs among aligners (PERMDISP); the reference
MSA is closest to BAli-Phy (simulated) / Muscle5 (empirical) but lies inside the Muscle5 cloud in only 1 of 60.

By default this re-makes the summary and the figures from the saved per-batch rows (no server needed).
With --rerun it first recomputes the 60 MSA-batches: this reads the alternative MSA files from the lab server
(read-only) and needs the VPN and the SSH master connection described in pcoa_check.py (hours).

Reads: analysis/01_eda_overlap_aligner/results/pcoa_many/per_family.csv (and, with --rerun, the MSA files on the server)
Writes: results/pcoa_many/summary.txt, summary.png, truth_position_all.png; with --rerun also pcoa_<family>.png

Run: python r4_1_4_pcoa_permanova.py [--rerun]
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *
EDA = ROOT / "analysis" / "01_eda_overlap_aligner"
if "--rerun" in sys.argv:
    run(["pcoa_check.py", "--families", "23765,26086,BBA0016,BBS30030"], cwd=EDA)   # the example PCoA panels (Fig. 8a, b)
    run(["pcoa_many.py", "--n", "30", "--seed", "1"], cwd=EDA)                        # the 60 MSA-batches
run(["pcoa_many.py", "--summarize"], cwd=EDA)
run(["pcoa_truth_position.py"], cwd=EDA)
