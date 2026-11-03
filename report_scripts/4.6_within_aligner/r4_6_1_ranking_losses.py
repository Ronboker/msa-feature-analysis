"""Report 4.6.1 + Table 4 step 4 rows.

Result: Kendall: best order (BAli-Phy rho 0.618 to 0.633); approximate NDCG: better pick (regret 0.398 to 0.377); weighted and hybrid weighted RankNet (BAli-Phy-only model): best pick (regret 0.386 to 0.324 and 0.311).

Reads: results/paper_metrics/per_batch_* (BAli-Phy MSAs)
Writes: -
Note: Losses: model/sp_alternative/dl_model/modeling/losses.py (RankNet sign and NDCG/ListNet direction fixed by us; see model/CHANGES.md).
Run: python r4_6_1_ranking_losses.py            (analysis only, uses the saved runs)
     python r4_6_1_ranking_losses.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['run_history.py', 'model_d_cons', '--within-aligner', '--loss', 'kendall_loss', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_cons', '--within-aligner', '--loss', 'approx_ndcg_loss', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_cons', '--within-aligner', '--aligner', 'baliphy', '--loss', 'weighted_ranknet_loss', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_cons', '--within-aligner', '--aligner', 'baliphy', '--loss', 'hybrid_weighted_ranknet_loss', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
)
run(['eval_baliphy.py', 'model_d_cons_wa_hist', 'model_d_cons_wa_kendall_hist'])
run(['eval_baliphy.py', 'model_d_cons_wa_hist', 'model_d_cons_wa_approx_ndcg_hist'])
run(['within_aligner_compare.py', 'model_d_cons_wa_hist', 'model_d_cons_wa_kendall_hist'])
run(['eval_baliphy.py', 'model_d_cons_wa_baliphyonly_hist', 'model_d_cons_wa_baliphyonly_weighted_ranknet_hist'])
run(['eval_baliphy.py', 'model_d_cons_wa_baliphyonly_hist', 'model_d_cons_wa_baliphyonly_hybrid_weighted_ranknet_hist'])
