"""Report 4.4.3 + Table 3 Model 1 rows.

Result: Model 1: raw counts 0.903 vs D 0.917 (t = -3.38), shares 0.912 vs 0.917 (n.s.).
Added 3 Dec 2026 (Ksenia's question, which divisor), 10 seeds: counts / C(N,2) (number of sequence pairs) 0.910 (n.s.);
counts / MSA length only 0.880 (t = -5.04, P = 0.001). Removing the number of sequences is what matters.

Reads: results/paper_metrics/per_batch_*model1*
Writes: -

Run: python r4_4_3_model1_counts_vs_shares.py            (analysis only, uses the saved runs)
     python r4_4_3_model1_counts_vs_shares.py --retrain  (also repeats the trainings; hours)
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *

train(
    ['run_history.py', 'model_d', '--config', 'model1', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_d_subst2pairs', '--config', 'model1', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_e_pairnorm', '--config', 'model1', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_e_pairseq', '--config', 'model1', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
    ['run_history.py', 'model_e_pairlen', '--config', 'model1', '--seeds', '12345,1,2,3,4,5,6,7,8,9'],
)
run(['paper_metrics.py', '--compare', 'model_d_model1_hist', 'model_d_subst2pairs_model1_hist'])
run(['paper_metrics.py', '--compare', 'model_d_model1_hist', 'model_e_pairnorm_model1_hist'])
run(['paper_metrics.py', '--compare', 'model_d_model1_hist', 'model_e_pairseq_model1_hist'])
run(['paper_metrics.py', '--compare', 'model_d_model1_hist', 'model_e_pairlen_model1_hist'])
