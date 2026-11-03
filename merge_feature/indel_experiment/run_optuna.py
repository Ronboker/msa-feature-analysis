"""
Optuna hyper-parameter search for one feature set (report 4.3.3: does re-tuning close the overfitting gap?).

Why: the network's hyper-parameters (run_fair.py) were tuned for the original 153 features (Model D).
Replacement models have more features (A: 300, D-12+pairs: 372) and may need e.g. stronger
regularization (L1 = Lasso-type, L2 = Ridge-type), more dropout or another network size.

Fair and without leakage:
  - one fixed split (random_state 12345); the score Optuna optimizes is the Keras validation loss
    = the validation families inside the training set (model_train.py split). Test families are
    never used for choosing hyper-parameters.
  - every feature set (incl. D) gets the same search space, the same number of trials and the same sampler seed.
Search space (same ranges as dl_model/scripts/optuna_tune.py): 4 layer sizes, dropout 0.1-0.4,
learning rate 1e-5..1e-2, batch size, regularizer l1 / l2 / l1_l2 with strength 1e-7..1e-4.
(batch size 8 left out - 4x slower.) The loss (custom_mse, top_k 8, ranking_weight 1.33) stays as in run_fair.py.

Resumable: the study is stored in results/optuna/<name>.journal; trials already done are kept.
The current run_fair.py defaults are queued as trial 0, so the search can only match or beat them.
Writes results/optuna/ (<name>_best.json is read by run_history.py --tuned).

Usage:  python run_optuna.py <name> [--trials 25] [--max-new 4] [--cv] [--quick]
"""
import gc
import json
from dataclasses import replace
import sys
from pathlib import Path

import optuna
import tensorflow as tf

from tuning_common import DATASETS, DEFAULT_HP, data_cfg, feat_cfg, train_cfg, out_cfg
from dl_model.config.config import ShapExplainConfig
from dl_model.pipeline.experiment import RegressionExperiment

if len(sys.argv) < 2 or sys.argv[1] not in DATASETS:
    sys.exit(f"Usage: python run_optuna.py <{'|'.join(DATASETS)}> [--trials 25] [--quick]")
NAME = sys.argv[1]
QUICK = "--quick" in sys.argv
N_TRIALS = 2 if QUICK else int(sys.argv[sys.argv.index("--trials") + 1]) if "--trials" in sys.argv else 25
EPOCHS = 2 if QUICK else 50
TUNE_SEED = 12345
# --cv: score every trial on 3 different splits (seeds 12345, 1, 2) and average the best validation losses.
# More robust than one split (the single-split search over-fitted Model E's settings). Study name <name>_cv.
CV = "--cv" in sys.argv
CV_SEEDS = [12345, 1, 2] if CV else [TUNE_SEED]
OUT = Path("results/optuna")
OUT.mkdir(parents=True, exist_ok=True)
STUDY = (f"{NAME}_quick" if QUICK else NAME) + ("_cv" if CV else "")
LAYER = [8, 16, 32, 64, 128, 256, 512]


def storage(path):
    try:   # optuna >= 4
        from optuna.storages.journal import JournalFileBackend
        return optuna.storages.JournalStorage(JournalFileBackend(str(path)))
    except ImportError:
        return optuna.storages.JournalStorage(optuna.storages.JournalFileStorage(str(path)))


def suggest(trial):
    reg = trial.suggest_categorical("regularizer", ["l1", "l2", "l1_l2"])
    return dict(
        neurons=(trial.suggest_categorical("neurons_1", LAYER), trial.suggest_categorical("neurons_2", LAYER),
                 trial.suggest_categorical("neurons_3", [0] + LAYER), trial.suggest_categorical("neurons_4", [0] + LAYER)),
        dropout_rate=trial.suggest_float("dropout", 0.1, 0.4),
        learning_rate=trial.suggest_float("lr", 1e-5, 1e-2, log=True),
        batch_size=trial.suggest_categorical("batch_size", [32, 64, 128, 256]),
        regularizer_name=reg,
        l1=trial.suggest_float("l1", 1e-7, 1e-4, log=True) if reg in ("l1", "l1_l2") else 0.0,
        l2=trial.suggest_float("l2", 1e-7, 1e-4, log=True) if reg in ("l2", "l1_l2") else 0.0,
    )


def objective(trial):
    hp = suggest(trial)
    print(f"\n=== {NAME} trial {trial.number}: {hp}", flush=True)
    vals = [one_split(trial, hp, s) for s in CV_SEEDS]
    trial.set_user_attr("val_per_split", vals)
    return float(sum(vals) / len(vals))


def one_split(trial, hp, seed):
    exp = RegressionExperiment(data_cfg(NAME, seed), feat_cfg(), train_cfg(hp, EPOCHS),
                               replace(out_cfg(f"{STUDY}_trial{trial.number}", seed, save_predictions=False),
                                       out_dir=str(OUT / "trials")),
                               ShapExplainConfig(enabled=False))
    try:
        out = exp.run()
        h = out["results"]["history"].history
        best_val = float(min(h["val_loss"]))          # EarlyStopping restores these weights
        trial.set_user_attr("epochs_run", len(h["val_loss"]))
        # test scores are only logged for information, they are not used to choose
        for k in ("pearson_r", "avg_per_msa_corr", "top50_percentage"):
            trial.set_user_attr(f"test_{k}_seed{seed}_info_only", float(out["metrics"][k]))
        print(f"-> best val_loss {best_val:.5f} ({len(h['val_loss'])} epochs)", flush=True)
        return best_val
    finally:
        del exp
        tf.keras.backend.clear_session()
        gc.collect()


study = optuna.create_study(study_name=STUDY, storage=storage(OUT / f"{STUDY}.journal"), direction="minimize",
                            sampler=optuna.samplers.TPESampler(seed=42), load_if_exists=True)
if len(study.trials) == 0:   # trial 0 = the current defaults (run_fair.py)
    d = DEFAULT_HP
    study.enqueue_trial({"regularizer": d["regularizer_name"], "neurons_1": d["neurons"][0], "neurons_2": d["neurons"][1],
                         "neurons_3": d["neurons"][2], "neurons_4": d["neurons"][3], "dropout": d["dropout_rate"],
                         "lr": d["learning_rate"], "batch_size": d["batch_size"], "l2": d["l2"]})
done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
left = max(0, N_TRIALS - done)
# --max-new K: run at most K trials in this process, then exit. A fresh process every few trials keeps
# memory from piling up (the Mac killed long runs with "Killed: 9"); run the script again to continue.
if "--max-new" in sys.argv:
    left = min(left, int(sys.argv[sys.argv.index("--max-new") + 1]))
print(f"{STUDY}: {done} trials done, running {left} more", flush=True)
if left:
    study.optimize(objective, n_trials=left, n_jobs=1, catch=(Exception,))

df = study.trials_dataframe()
df.to_csv(OUT / f"{STUDY}_trials.csv", index=False)
best = study.best_trial
p = best.params
hp = dict(neurons=[p["neurons_1"], p["neurons_2"], p["neurons_3"], p["neurons_4"]], dropout_rate=p["dropout"],
          learning_rate=p["lr"], batch_size=p["batch_size"], regularizer_name=p["regularizer"],
          l1=p.get("l1", 0.0), l2=p.get("l2", 0.0))
default_val = study.trials[0].value if study.trials and study.trials[0].value is not None else None
(OUT / f"{STUDY}_best.json").write_text(json.dumps(
    {"name": NAME, "best_trial": best.number, "best_val_loss": best.value, "default_trial_val_loss": default_val,
     "n_trials": len(study.trials), "hp": hp}, indent=1))
print(f"\nbest trial {best.number}: val_loss {best.value:.5f} (defaults: {default_val})\n{hp}")
print(f"written: {OUT}/{STUDY}_best.json, {STUDY}_trials.csv")
