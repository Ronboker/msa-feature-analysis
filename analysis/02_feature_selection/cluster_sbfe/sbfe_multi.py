"""Backward feature elimination with retraining (Model 2), one run per (dataset, aligner, split seed).

Fixes vs results_analyzer/sequential_elimination_full.py (the run behind Fig. 8):
  * 3-way family split: train 64% / validation 16% / test 20%. Permutation importance and the choice of the
    best round use the VALIDATION families only; the test metric is only recorded (no selection on test).
  * Any split seed (--seed) and one aligner at a time (--aligner), so runs can be repeated and averaged.
  * Round 0 = all features on the same split = the baseline every round is compared with.
  * Network weights seeded (--seed) so a run can be reproduced; resumable after a time limit.
Usage:
  python sbfe_multi.py --dataset orthomam --variant D_cons --aligner baliphy --seed 1234 --data-dir data --out results
  (--dataset orthomam = simulated, balibase = empirical: chooses the hyper-parameters of Serok et al.)
"""
from __future__ import annotations
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# the model code: next to this script on the cluster (sp_alternative/dl_model), else the repository copy (model/sp_alternative)
for _p in (HERE / "sp_alternative", HERE.parents[2] / "model" / "sp_alternative"):
    if (_p / "dl_model").is_dir():
        sys.path.insert(0, str(_p))
        break
import tensorflow as tf  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from dl_model.config.config import FeatureConfig, TrainConfig, OutputConfig, DataConfig  # noqa: E402
from dl_model.data_processing.io import read_features  # noqa: E402
from dl_model.data_processing.preprocess import DatasetPreprocessor  # noqa: E402
from dl_model.data_processing.scaling import FeatureScaler  # noqa: E402
from dl_model.modeling.model_train import Trainer  # noqa: E402

TARGET, GROUP, ALIGNER = "dseq_from_true", "code1", "aligner"
# feature sets (report names) -> table, in --data-dir (the same files as LAB1/csv; see data/README.md)
TABLES = {("orthomam", "D"): "orthomam_features_w_aligner_090426.csv",      # 153 features (Fig. 8)
          ("orthomam", "D_cons"): "Model_D_cons.csv",                      # 153 + 3 consistency
          ("orthomam", "E_cons"): "Model_E_cons.csv",                      # D-NoSubSoP + 231 pairs + 3 consistency = 375
          ("balibase", "D"): "balibase_features_w_aligner_090426.csv",      # 155 (incl. the 2 structure scores)
          ("balibase", "D_cons"): "BAliBASE_Model_D_cons.csv",             # 158
          ("balibase", "E_cons"): "BAliBASE_Model_E_cons.csv"}             # 377
PRED_BS = 8192   # prediction batch size: the default (32) made the 150 permutation predictions per round slow
NON_FEATURES = {TARGET, GROUP, ALIGNER, "code", "ssp_from_true", "dpos_from_true"}
# same hyper-parameters as sequential_elimination_full.py (Fig. 8)
TRAIN_CFGS = {
    ("balibase", "model2"): dict(epochs=50, batch_size=64, learning_rate=0.0022, neurons=(190, 180, 256, 0),
                                 dropout_rate=0.32, regularizer_name="l1_l2", l1=2.83e-5, l2=4.16e-7,
                                 loss_fn="custom_mse", top_k=8, mse_weight=1.0, ranking_weight=0.28,
                                 batch_generation="custom"),
    ("orthomam", "model2"): dict(epochs=50, batch_size=32, learning_rate=0.0022, neurons=(64, 128, 64, 512),
                                 dropout_rate=0.24, regularizer_name="l2", l2=1.65e-5,
                                 loss_fn="custom_mse", top_k=8, mse_weight=1.0, ranking_weight=1.33,
                                 batch_generation="custom"),
}
FEAT_CFG = FeatureConfig(mode=1, remove_correlated_features=False,
                         scaler_type_features="rank", scaler_type_labels="rank")
SILENT = OutputConfig(out_dir="/tmp/sbfe_tmp", verbose=False, save_model=False, save_scaled_csv=False,
                      save_predictions_csv=False, save_plots=False, save_features_csv=False, save_scaler=False)


def load(data, aligner, seed):
    df = DatasetPreprocessor(DataConfig(features_file=str(data), true_score_name=TARGET, test_size=0.0,
                                        predict_mode=True)).preprocess(read_features(str(data)))
    df[GROUP] = df[GROUP].astype(str)
    if aligner != "all":
        df = df[df[ALIGNER].astype(str).str.lower() == aligner].reset_index(drop=True)
    fams = np.unique(df[GROUP].values)
    trval, test = train_test_split(fams, test_size=0.20, random_state=seed)
    train, val = train_test_split(trval, test_size=0.20, random_state=seed + 1)
    part = lambda f: df[df[GROUP].isin(set(f))].reset_index(drop=True)
    feats = [c for c in df.columns if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(df[c])]
    feats = [c for c in feats if df[c].nunique() > 1]          # constant within the subset -> no information
    return part(train), part(val), part(test), feats


def per_family_spearman(y, yhat, fam):
    v = []
    for f in np.unique(fam):
        m = fam == f
        if m.sum() >= 3:
            r = spearmanr(y[m], yhat[m])[0]
            if not np.isnan(r):
                v.append(r)
    return float(np.mean(v)) if v else float("nan")


def train_eval(tr, va, te, feats, cfg, seed):
    tf.keras.utils.set_random_seed(seed)
    fs = FeatureScaler(FEAT_CFG)
    Xtr, Xva = fs.fit_transform_X(tr, va, tr[feats].fillna(0), va[feats].fillna(0))
    fs2 = FeatureScaler(FEAT_CFG)
    _, Xte = fs2.fit_transform_X(tr, te, tr[feats].fillna(0), te[feats].fillna(0))
    ytr, yva = fs.transform_y(tr[TARGET], va[TARGET], tr[GROUP], va[GROUP])
    res = Trainer(SILENT).fit_predict(X_train=Xtr, y_train=ytr, X_test=Xva, y_test=yva, train_cfg=cfg,
                                      train_df=tr, groups_train=tr[GROUP], aligners_train=tr[ALIGNER])
    model = res["model"]
    Xva, Xte = np.asarray(Xva), np.asarray(Xte)
    m_va = per_family_spearman(va[TARGET].values, model.predict(Xva, batch_size=PRED_BS, verbose=0).ravel(), va[GROUP].values)
    m_te = per_family_spearman(te[TARGET].values, model.predict(Xte, batch_size=PRED_BS, verbose=0).ravel(), te[GROUP].values)
    return model, Xva, m_va, m_te


def importance(model, Xva, va, units, cols, base, rng, repeats):
    """permutation importance of every unit (one feature, or a group of columns shuffled together with the same row
    permutation, so the counts of one MSA stay together); units = {name: [column names]}, cols = active columns"""
    imp = {}
    y, fam = va[TARGET].values, va[GROUP].values
    pos = {c: i for i, c in enumerate(cols)}
    for name, members in units.items():
        idx = [pos[c] for c in members]
        d = []
        for _ in range(repeats):
            Xp = Xva.copy()
            Xp[:, idx] = Xp[rng.permutation(len(Xp))][:, idx]
            d.append(base - per_family_spearman(y, model.predict(Xp, batch_size=PRED_BS, verbose=0).ravel(), fam))
        imp[name] = float(np.mean(d))
    return imp


def make_units(feats, group_pairs):
    """elimination units: each feature alone, or with --group-pairs the 210 amino-acid pair counts as one unit
    ("pairs_aa210") and the 21 gap pair counts as another ("pairs_gap21")"""
    pairs = [f for f in feats if len(f) == 3 and f[1] == "_"]
    if not group_pairs or not pairs:
        return {f: [f] for f in feats}
    units = {f: [f] for f in feats if f not in pairs}
    units["pairs_aa210"] = [p for p in pairs if "-" not in p]
    units["pairs_gap21"] = [p for p in pairs if "-" in p]
    return units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["orthomam", "balibase"], required=True)
    ap.add_argument("--variant", choices=["D", "D_cons", "E_cons"], default="D")
    ap.add_argument("--data-dir", default="data", help="folder with the tables of TABLES")
    ap.add_argument("--data", help="a table path instead of --variant/--data-dir")
    ap.add_argument("--aligner", choices=["all", "mafft", "prank", "muscle", "baliphy"], default="all")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--name", help="name in the output folder (default: --variant)")
    ap.add_argument("--drop", type=int, default=1, help="features removed per round (1 = as in Fig. 8)")
    ap.add_argument("--drop-frac", type=float, default=0.0,
                    help="if > 0: remove this fraction of the remaining features per round (at least 1), e.g. 0.05")
    ap.add_argument("--perm-repeats", type=int, default=1)
    ap.add_argument("--group-pairs", action="store_true",
                    help="treat the 210 amino-acid pair counts as one unit and the 21 gap pairs as another")
    ap.add_argument("--min-features", type=int, default=1)
    ap.add_argument("--floor", type=float, default=0.85,
                    help="stop when the validation Spearman falls below this value (as in Fig. 8)")
    ap.add_argument("--floor-frac", type=float, default=None,
                    help="instead: stop when it falls below this fraction of the full set (round 0), e.g. 0.8 = "
                         "a drop of 20%%; used for the per-aligner runs, whose full value is already below 0.85")
    ap.add_argument("--floor-drop", type=float, default=None,
                    help="instead: stop when it falls more than this below the full set (round 0), "
                         "for the per-aligner runs whose full value is already below 0.85")
    ap.add_argument("--max-rounds", type=int, default=10**6, help="stop after this many rounds (for a quick test)")
    a = ap.parse_args()

    cfg = TrainConfig(**TRAIN_CFGS[(a.dataset, "model2")])
    out = Path(a.out) / f"{a.dataset}_{a.name or a.variant}_{a.aligner}_seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    hist_path = out / "history.csv"
    data = Path(a.data) if a.data else Path(a.data_dir) / TABLES[(a.dataset, a.variant)]
    tr, va, te, feats = load(data, a.aligner, a.seed)
    print(f"{a.dataset} {a.variant} {a.aligner} seed {a.seed} ({Path(data).name}): train {tr[GROUP].nunique()} / val {va[GROUP].nunique()} / "
          f"test {te[GROUP].nunique()} families, {len(feats)} features", flush=True)
    (out / "all_features.txt").write_text("\n".join(feats))

    hist = pd.read_csv(hist_path).to_dict("records") if hist_path.exists() else []
    all_units = make_units(feats, a.group_pairs)
    removed = [u for h in hist for u in str(h["removed"]).split("|") if u and u != "nan"]
    units = {u: m for u, m in all_units.items() if u not in removed}
    active = [c for m in units.values() for c in m]
    rng = np.random.default_rng(a.seed)
    rnd, done = len(hist), 0
    while len(units) >= a.min_features and done < a.max_rounds:
        t0 = time.time()
        model, Xva, m_va, m_te = train_eval(tr, va, te, active, cfg, a.seed)
        drop = []
        if len(units) > a.min_features:
            imp = importance(model, Xva, va, units, active, m_va, rng, a.perm_repeats)
            k = max(1, int(a.drop_frac * len(units))) if a.drop_frac > 0 else a.drop
            drop = sorted(imp, key=imp.get)[:min(k, len(units) - a.min_features)]
        hist.append(dict(round=rnd, n_units=len(units), n_features=len(active), val_spearman=m_va, test_spearman=m_te,
                         removed="|".join(drop), minutes=round((time.time() - t0) / 60, 2)))
        pd.DataFrame(hist).to_csv(hist_path, index=False)
        print(f"round {rnd}: {len(units)} units / {len(active)} columns  val {m_va:.4f}  test {m_te:.4f}  drop {drop}  "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        del model
        tf.keras.backend.clear_session()
        gc.collect()
        if a.floor_frac is not None:
            floor = hist[0]["val_spearman"] * a.floor_frac
        elif a.floor_drop is not None:
            floor = hist[0]["val_spearman"] - a.floor_drop
        else:
            floor = a.floor
        if m_va < floor:
            print(f"stop: validation {m_va:.4f} < floor {floor:.4f}", flush=True)
            break
        if not drop:
            break
        units = {u: m for u, m in units.items() if u not in drop}
        active = [c for m in units.values() for c in m]
        rnd += 1
        done += 1

    if len(units) > a.min_features and done >= a.max_rounds:
        print("stopped after --max-rounds; run again (without it) to continue", flush=True)
        return
    h = pd.DataFrame(hist)
    best = h.loc[h.val_spearman.idxmax()]
    gone = [u for r in h[h["round"] < best["round"]]["removed"].dropna() for u in str(r).split("|") if u]
    keep = [c for u, m in all_units.items() if u not in gone for c in m]
    (out / "best_by_validation_features.txt").write_text("\n".join(keep))
    json.dump(dict(dataset=a.dataset, variant=a.name or a.variant, aligner=a.aligner, seed=a.seed, rounds=len(h),
                   full_val=float(h.val_spearman.iloc[0]), full_test=float(h.test_spearman.iloc[0]),
                   best_n=int(best.n_features), best_val=float(best.val_spearman),
                   best_test=float(best.test_spearman)), open(out / "summary.json", "w"), indent=1)
    print("done", out, flush=True)


if __name__ == "__main__":
    main()
