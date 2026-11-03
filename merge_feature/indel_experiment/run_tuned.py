"""
Train a feature set with the hyper-parameters Optuna found (results/optuna/<name>_best.json),
on the same 10 paired seeds as run_fair.py (12345, 1..9), and evaluate on the test families.
Output has the run_fair.py format, so the usual tools work:
  results/<name>_tuned_fair.json, models/<name>_tuned_seed<seed>/prediction_*.csv
  python compare_10seeds.py model_d_tuned model_a_tuned
  python paper_metrics.py --compare model_d_tuned model_a_tuned
Resumable (finished seeds are skipped). Usage: python run_tuned.py <name>
"""
import gc
import json
import sys
from pathlib import Path

import tensorflow as tf

from tuning_common import DATASETS, data_cfg, feat_cfg, train_cfg, out_cfg
from dl_model.config.config import ShapExplainConfig
from dl_model.pipeline.experiment import RegressionExperiment

NAME = sys.argv[1] if len(sys.argv) > 1 else ""
best_file = Path(f"results/optuna/{NAME}_best.json")
if NAME not in DATASETS or not best_file.exists():
    sys.exit(f"Usage: python run_tuned.py <name>  (needs {best_file} from run_optuna.py)")
hp = json.loads(best_file.read_text())["hp"]
TAG = f"{NAME}_tuned"
SEEDS = [12345, 1, 2, 3, 4, 5, 6, 7, 8, 9]
out_json = Path(f"results/{TAG}_fair.json")
res = json.loads(out_json.read_text()) if out_json.exists() else {"features_file": DATASETS[NAME], "config": "model2_tuned",
                                                                     "hp": hp, "seeds": SEEDS, "runs": []}
done = {r["random_state"] for r in res["runs"]}
print(f"{TAG}: hyper-parameters {hp}", flush=True)
for seed in SEEDS:
    if seed in done:
        continue
    print(f"\n{'=' * 60}\n{TAG} - random_state={seed}\n{'=' * 60}", flush=True)
    exp = RegressionExperiment(data_cfg(NAME, seed), feat_cfg(), train_cfg(hp), out_cfg(TAG, seed),
                               ShapExplainConfig(enabled=False))
    m = exp.run()["metrics"]
    m["random_state"] = seed
    res["runs"].append(m)
    out_json.write_text(json.dumps(res, indent=2, default=str))
    print(f"-> pearson_r={m['pearson_r']:.4f}  top50%={m['top50_percentage']:.2f}  val_loss={m['val_loss']:.4f}", flush=True)
    del exp
    tf.keras.backend.clear_session()
    gc.collect()
print(f"Saved to {out_json}")
