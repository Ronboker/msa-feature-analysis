"""Report 4.6.2 + Table 5 + Figure 11.

Result: Model 2 picks the aligner, then that aligner's model picks the MSA: better than Model 2 alone; with consistency only the full pipeline helps (22% of the gap closed).

Reads: saved predictions
Writes: results/ (printed table)
Note: Earlier variants: two_part_pick.py (D, E, empirical E).
Run: python r4_6_2_two_stage_pipeline.py            (analysis only, uses the saved runs)
     python r4_6_2_two_stage_pipeline.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['run_history.py', 'model_d_cons', '--within-aligner', '--aligner', 'mafft', '--loss', 'hybrid_weighted_ranknet_loss', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_cons', '--within-aligner', '--aligner', 'prank', '--loss', 'hybrid_weighted_ranknet_loss', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_cons', '--within-aligner', '--aligner', 'muscle', '--loss', 'hybrid_weighted_ranknet_loss', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_cons', '--within-aligner', '--aligner', 'baliphy', '--loss', 'hybrid_weighted_ranknet_loss', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
)
run(['two_part_pick_al.py', 'model_d_cons_hist', 'model_d_cons_wa_mafftonly_hybrid_weighted_ranknet_hist', 'model_d_cons_wa_prankonly_hybrid_weighted_ranknet_hist', 'model_d_cons_wa_muscleonly_hybrid_weighted_ranknet_hist', 'model_d_cons_wa_baliphyonly_hybrid_weighted_ranknet_hist'])
