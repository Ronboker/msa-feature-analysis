"""Report 4.2 (forward selection, the heuristic run of the features).

Result: Greedy forward selection with Ridge over all 384 features: test within-family Spearman 0.912 with the
first 10 features, 0.897 with all of them; best CV R2 at k=118, within 0.002 of it from k=59.
The first 10/20/40/60 features were then trained with Model 2 (5 seeds each, Model_fs_top{K}.csv).

Reads: LAB1/csv/merged_features_ordered.csv, Model_A.csv, Model_D.csv
Writes: report_scripts/results/forward_selection/ (the originals in analysis/03_linear_models/forward_selection/
are not touched), and the test-set cache $HOME/fs_cache.

Run: python r4_2_forward_selection.py   (Ridge only, about 15 minutes; the network results use the saved runs)
"""
import sys, pathlib, json; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # for _run.py
from _run import *
FS = RIDGE / 'forward_selection'
OUT = HERE / 'results' / 'forward_selection'
OUT.mkdir(parents=True, exist_ok=True)
run([FS / 'fs_prep.py'], cwd=OUT)
for s in ('all', 'A'):
    while 'test_spearman' not in json.loads((OUT / f'fs_{s}_order.json').read_text() if (OUT / f'fs_{s}_order.json').exists() else '{}'):
        run([FS / 'fs_run.py', s], cwd=OUT)      # works for 150 s per call and continues where it stopped
run([FS / 'replace_subst_linear.py'], cwd=OUT)

train([FS / 'fs_make_csvs.py'], cwd=FS)         # LAB1/csv/forward_selection/Model_fs_top{10,20,40,60}.csv, from the saved order
train(*[['run_fair.py', f'model_fs_top{k}', '--config', 'model2', '--n', '5'] for k in (10, 20, 40, 60)])
for k in (10, 20, 40, 60):
    r = json.loads((IE / 'results' / f'model_fs_top{k}_fair.json').read_text())['runs']
    print(f'Model 2 on the first {k:2d} features: within-family Pearson {sum(x["avg_per_msa_corr"] for x in r) / len(r):.4f}, '
          f'top-50 {sum(x["top50_percentage"] for x in r) / len(r):.1f}%  ({len(r)} seeds)')
