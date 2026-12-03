"""
Main training script of the report: trains Model 2 (or Model 1) on one feature table, over several seeds,
and saves train / validation / test scores for every run.

It uses the same data, family split and network as run_fair.py, but for every run it also saves
  - the training curve per epoch (Keras loss / val_loss / learning rate),
  - "clean" scores (no dropout, final weights) on the three family sets the network used:
    train families, validation families (watched by EarlyStopping / ReduceLROnPlateau) and test families.
A model that overfits scores much better on its train families than on validation / test (report 3.4.4).

The lab code in dl_model is not edited. The options below are added by wrapping some of its functions
at runtime (Trainer.fit_predict, FeatureScaler, make_loss, build_model, DatasetPreprocessor.preprocess).

Writes: models/<tag>_seed<seed>/ (predictions) and results/<tag>.json (one entry per seed; resumable).

Usage:  python run_history.py <name> [--seeds 12345,1,2] [--config model1|model2] [options] [--quick]

Options (Model 2 only, each adds a part to the tag):
  --within-aligner   rank inside one aligner (report 4.6, step 1). Every training batch holds the MSAs of
                     one family x one aligner (dl_model's per_aligner option), and the rank scaling of the
                     features and of d_seq is done per family x aligner. The split stays by family.   tag _wa
  --aligner-onehot   with --within-aligner: add 4 aligner 0/1 columns after scaling. Inside a batch they
                     are constant, so they only let the network read a feature differently per aligner. tag _oh
  --aligner X        train and test only on aligner X's MSAs (mafft|prank|muscle|baliphy), i.e. one model
                     per aligner (step 2). Same train/validation/test families as the full run.     tag _<X>only
  --loss L           a ranking loss from the lab's losses.py instead of the Model 2 loss (step 4)    tag _<L>
  --mix-rank W       the usual Model 2 loss + W x weighted RankNet                                   tag _mixrank<W>
  --tuned / --hp-file F   hyper-parameters found by Optuna (run_optuna.py)                            tag _tuned
  --frac F           train on a random fraction F of the training families (learning curve)          tag _frac<F%>
  --quick            3 epochs, 1 seed, separate files - only to test that the script runs
"""
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "sp_alternative"))

from dl_model.config.config import DataConfig, FeatureConfig, TrainConfig, OutputConfig, ShapExplainConfig
from dl_model.config.constants import CODE_COL
from dl_model.pipeline.experiment import RegressionExperiment
from dl_model.modeling import model_train
from dl_model.evaluation.metrics import per_msa_correlations, top50_percentage

# ---------------------------------------------------------------------------------------------
# Feature tables. Names in the report: model_d = D, model_d_nosubst = D-NoSubSoP, model_d_subst2pairs = E,
# model_d_unw2pairs = E-NoGapSoP, *_noguid = *_nostruct, *_cons = + consistency (see report_scripts/INDEX.md).
# ---------------------------------------------------------------------------------------------
CSV_DIR = "../../../csv"
DATASETS = {   # same files as run_fair.py
    "baseline_only": f"{CSV_DIR}/orthomam_first_model.csv",        # OrthoMaM
    "merged_features": f"{CSV_DIR}/merged_features_ordered.csv",   # Merged
    "model_b": f"{CSV_DIR}/Model_B.csv",
    "model_d": f"{CSV_DIR}/Model_D.csv",
    "model_a": f"{CSV_DIR}/Model_A.csv",
    "model_c": f"{CSV_DIR}/Model_C.csv",
    "model_a_dayhoff": f"{CSV_DIR}/aa_groups_A/Model_A_dayhoff.csv",
    "model_d_nosubst": f"{CSV_DIR}/replace_unweighted_sop/Model_D_noSubstSoP.csv",
    "model_d_subst2pairs": f"{CSV_DIR}/replace_unweighted_sop/Model_D_subst2pairs.csv",
    "model_d_unw2pairs": f"{CSV_DIR}/replace_unw16_sop/Model_D_unw2pairs.csv",
    "model_d_subst2dayhoff": f"{CSV_DIR}/replace_unweighted_sop/Model_D_subst2dayhoff.csv",
    # + the 3 consistency columns (analysis/05_consistency/build_consistency_csv.py)
    "model_d_cons": f"{CSV_DIR}/consistency/Model_D_cons.csv",     # Model D + consistency (156 features)
    "model_e_cons": f"{CSV_DIR}/consistency/Model_E_cons.csv",     # Model E + consistency (375 features)
    # BAliBASE (empirical, 294 families), trained separately as in the paper; empirical=True = no taxa balancing.
    # D = the lab's BAliBASE table (153 features + the 2 structure scores MEAN_RES_PAIR_SCORE / MEAN_COL_SCORE = 155)
    "balibase_d": "../../../the data/balibase_features_w_aligner_090426.csv",
    "balibase_e": f"{CSV_DIR}/balibase/BAliBASE_Model_E.csv",          # E: D-NoSubSoP + 231 pairs (374)
    "balibase_merged": f"{CSV_DIR}/balibase/BAliBASE_Merged.csv",     # D + 231 pairs (386)
    "balibase_d_cons": f"{CSV_DIR}/balibase/BAliBASE_Model_D_cons.csv",  # D + 3 consistency
    "balibase_e_cons": f"{CSV_DIR}/balibase/BAliBASE_Model_E_cons.csv",  # E + 3 consistency
    # controls (built by build_balibase_tables.py, like all BAliBASE tables below)
    "balibase_d_m12": f"{CSV_DIR}/balibase/BAliBASE_Model_D_minus12.csv",    # D-NoSubSoP: D without the 12 subst SoP, nothing added
    "balibase_e_unw": f"{CSV_DIR}/balibase/BAliBASE_Model_E_minus4gap.csv",  # E-NoGapSoP: E without the 4 gap-only SoP (= D - 16 + pairs)
    # Model A / B / C on BAliBASE
    "balibase_a": f"{CSV_DIR}/balibase/BAliBASE_Model_A.csv",            # no SoP except 4 gap-only + 231 pairs
    "balibase_a_cons": f"{CSV_DIR}/balibase/BAliBASE_Model_A_cons.csv",  # A + 3 consistency
    "balibase_b": f"{CSV_DIR}/balibase/BAliBASE_Model_B.csv",            # A with only the 21 gap pairs
    "balibase_c": f"{CSV_DIR}/balibase/BAliBASE_Model_C.csv",            # no SoP at all + 231 pairs
    "balibase_d_noguid": f"{CSV_DIR}/balibase/BAliBASE_Model_D_noguid.csv",  # D without the 2 structure scores
    "balibase_e_noguid": f"{CSV_DIR}/balibase/BAliBASE_Model_E_noguid.csv",  # E without the 2 structure scores
    "balibase_e_gap21": f"{CSV_DIR}/balibase/BAliBASE_Model_E_gap21.csv",  # E with only the 21 gap pairs (D-NoSubSoP + 21 gap pairs)
    # does BAliBASE need any SoP, and is that thanks to the 2 structure scores?
    "balibase_c_gap21": f"{CSV_DIR}/balibase/BAliBASE_Model_C_gap21.csv",              # no SoP at all + 21 gap pairs (+ structure)
    "balibase_c_gap21_noguid": f"{CSV_DIR}/balibase/BAliBASE_Model_C_gap21_noguid.csv",# the same without structure
    "balibase_b_noguid": f"{CSV_DIR}/balibase/BAliBASE_Model_B_noguid.csv",            # B (4 gap-only SoP + 21 gap pairs) without structure
    # B with the 20 residue-gap counts merged into one total, so the residue type is hidden (build_b_total.py)
    "model_b_total": f"{CSV_DIR}/Model_B_total.csv",
    "balibase_b_total": f"{CSV_DIR}/balibase/BAliBASE_Model_B_total.csv",
    # our consistency without the 2 structure scores
    "balibase_d_cons_nostruct": f"{CSV_DIR}/balibase/BAliBASE_Model_D_cons_nostruct.csv",
    # pair counts with Henikoff sequence weights (w_i*w_j per pair, weighted_pairs/); not in the report
    "model_e_w": f"{CSV_DIR}/weighted_pairs/Model_E_w.csv",                         # E with weighted counts
    "model_a_w": f"{CSV_DIR}/weighted_pairs/Model_A_w.csv",                         # A with weighted counts
    "balibase_e_gap21_w": f"{CSV_DIR}/weighted_pairs/BAliBASE_Model_E_gap21_w.csv", # E_gap21 with weighted gap pairs
    "balibase_b_w": f"{CSV_DIR}/weighted_pairs/BAliBASE_Model_B_w.csv",             # B with weighted gap pairs
}
# Model E variants: ways to reduce Model E's overfitting (report 4.3.3). Model E = model_d_subst2pairs.
# Each variant is (table, transform). The transforms are fitted inside each split on the training families
# only (transform_features below), so nothing leaks from validation / test.
VARIANTS = {
    "model_e_dayhoff": ("model_d_subst2dayhoff", None),   # 28 Dayhoff group pairs instead of 231 pairs (169 features)
    "model_e_210": ("model_d_subst2pairs", "aa210"),      # drop the 21 gap pairs, keep 210 amino-acid pairs (351)
    "model_e_learned": ("model_d_subst2pairs", "learned"),# E-LearnedSoP: 231 pairs -> one learned-SoP feature (Ridge on 210 aa pairs) (142)
    "model_e_learned231": ("model_d_subst2pairs", "learned231"),  # one learned-SoP feature from all 231 pairs (incl. gap pairs)
    "model_e_lasso": ("model_d_subst2pairs", "lasso"),    # keep only the pairs a Lasso keeps (train families only)
    "model_e_l1input": ("model_d_subst2pairs", "l1input"),# all 372 features, extra L1 on the input layer (Lasso inside the net)
    "model_e_pairnorm": ("model_d_subst2pairs", "pairnorm"),   # each pair count / total pairs of the MSA (shares, report 4.4.3)
    "model_e_pairlen": ("model_d_subst2pairs", "pairlen"),   # each pair count / msa_length (Ksenia)
    "model_e_pairseq": ("model_d_subst2pairs", "pairseq"),   # each pair count / C(N,2) sequence pairs
    "model_e_learnedgap": ("model_d_unw2pairs", "learnedgap"),# E without the 4 gap-only SoP + one learned gap score
                                                               # (Ridge on train families over the 25 gap features + 21 gap pairs)
    # the same variants on BAliBASE
    "balibase_e_learned": ("balibase_e", "learned"),
    "balibase_e_pairnorm": ("balibase_e", "pairnorm"),
    "balibase_e_learnedgap": ("balibase_e_unw", "learnedgap"),
}
for _v, (_base, _t) in VARIANTS.items():
    DATASETS[_v] = DATASETS[_base]

# ---------------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------------
if len(sys.argv) < 2 or sys.argv[1] not in DATASETS:
    sys.exit(f"Usage: python run_history.py <{'|'.join(DATASETS)}> [--config model1|model2] [--seeds 12345,1,2]")
NAME = sys.argv[1]
CONFIG = sys.argv[sys.argv.index("--config") + 1] if "--config" in sys.argv else "model2"
CFG = {"model2": dict(loss_fn="custom_mse", batch_generation="custom", scaler="rank"),     # same as run_fair.py
       "model1": dict(loss_fn="mse", batch_generation="standard", scaler="standard")}[CONFIG]
SEEDS = [int(x) for x in sys.argv[sys.argv.index("--seeds") + 1].split(",")] if "--seeds" in sys.argv else [12345, 1, 2]
QUICK = "--quick" in sys.argv
WITHIN_ALIGNER = "--within-aligner" in sys.argv
if WITHIN_ALIGNER and CONFIG != "model2":
    sys.exit("--within-aligner is for --config model2 only")
ALIGNER_ONEHOT = "--aligner-onehot" in sys.argv
ONLY_ALIGNER = sys.argv[sys.argv.index("--aligner") + 1] if "--aligner" in sys.argv else None

# ranking losses of the lab's losses.py (RankNet / ListNet / NDCG direction fixed by our patch), with their settings
LOSS = sys.argv[sys.argv.index("--loss") + 1] if "--loss" in sys.argv else None
LOSS_KW = {"weighted_ranknet_loss": dict(eps=1e-6), "hybrid_weighted_ranknet_loss": dict(alpha=0.5, margin=0.2, eps=1e-6),
           "ranknet_loss": dict(eps=1e-6), "listnet_loss": {}, "approx_ndcg_loss": dict(eps=1e-10),
           "hybrid_mse_ranknet_loss": dict(alpha=0.5, eps=1e-6), "kendall_loss": {},
           "hybrid_mse_approx_ndcg_loss": dict(alpha=0.5, eps=1e-10)}
if LOSS and (CONFIG != "model2" or LOSS not in LOSS_KW):
    sys.exit(f"--loss is for --config model2, one of {list(LOSS_KW)}")
MIX_RANK = float(sys.argv[sys.argv.index("--mix-rank") + 1]) if "--mix-rank" in sys.argv else None
if MIX_RANK is not None and (LOSS or CONFIG != "model2"):
    sys.exit("--mix-rank goes with the usual Model 2 loss only (not with --loss / model1)")
ALIGNER_LIST = ["mafft", "prank", "muscle", "baliphy"]
if ALIGNER_ONEHOT and not WITHIN_ALIGNER:
    sys.exit("--aligner-onehot needs --within-aligner")
if ONLY_ALIGNER and ONLY_ALIGNER not in ALIGNER_LIST:
    sys.exit(f"--aligner must be one of {ALIGNER_LIST}")

# network settings of run_fair.py (the paper's), or the ones Optuna found (results/optuna/<name>_best.json)
TUNED = "--tuned" in sys.argv
HP = dict(neurons=(64, 128, 64, 512), dropout_rate=0.24, learning_rate=0.0022, batch_size=32,
          regularizer_name="l2", l1=0.0, l2=1.65e-5)
HP_FILE = sys.argv[sys.argv.index("--hp-file") + 1] if "--hp-file" in sys.argv else None
if HP_FILE:
    TUNED = True
if TUNED:
    HP = json.loads(Path(HP_FILE or f"results/optuna/{NAME}_best.json").read_text())["hp"]
    print(f"tuned hyper-parameters: {HP}", flush=True)

# learning curve: validation and test families stay exactly as in the full run, only the training families shrink
FRAC = float(sys.argv[sys.argv.index("--frac") + 1]) if "--frac" in sys.argv else 1.0
if FRAC < 1.0 and (ALIGNER_ONEHOT or ONLY_ALIGNER):
    sys.exit("--frac cannot be combined with --aligner-onehot / --aligner")
if FRAC < 1.0 and CONFIG != "model2":
    sys.exit("--frac is implemented for --config model2 only")

# the tag names the result files, e.g. model_d_cons_wa_baliphyonly_hist
TAG = (f"{NAME}"
       + (("_tunedcv" if HP_FILE and "_cv" in HP_FILE else "_tuned") if TUNED else "")
       + (f"_frac{int(round(FRAC * 100))}" if FRAC < 1.0 else "")
       + ("_wa" if WITHIN_ALIGNER else "")
       + ("_oh" if ALIGNER_ONEHOT else "")
       + (f"_{ONLY_ALIGNER}only" if ONLY_ALIGNER else "")
       + (f"_{LOSS.replace('_loss', '')}" if LOSS else "")
       + (f"_mixrank{MIX_RANK:g}" if MIX_RANK is not None else "")
       + ("_hist" if CONFIG == "model2" else "_model1_hist")
       + ("_quick" if QUICK else ""))
if QUICK:
    SEEDS = SEEDS[:1]


def scores(model, X, y, groups, codes):
    """Plain scores without dropout: MSE on the scaled target, Pearson, per-MSA-batch Pearson, top50%."""
    pred = model.predict(X, verbose=0, batch_size=4096).reshape(-1).astype(np.float64)
    y = np.asarray(y, dtype=np.float64)
    g = pd.Series(np.asarray(groups))
    out = {"n_rows": int(len(y)), "n_batches": int(g.nunique()),
           "mse": float(np.mean((pred - y) ** 2)), "pearson_r": float(pearsonr(y, pred)[0])}
    out.update(per_msa_correlations(g, pd.Series(y), pred, top_k=8))
    out["top50_percentage"] = top50_percentage(g, pd.Series(np.asarray(codes)), pd.Series(y), pred, top_n=50)
    return out


# ---------------------------------------------------------------------------------------------
# Wrappers around the lab code. Each one is active only when its option is given.
# ---------------------------------------------------------------------------------------------
import re
from dl_model.data_processing import scaling as _scaling
_orig_fit_transform_X = _scaling.FeatureScaler.fit_transform_X
FEATURE_NAMES = {}


def _wa(df):
    """copy of df whose code1 = family|aligner, so per-group rank scaling is done inside one aligner"""
    return df.assign(code1=df["code1"].astype(str) + "|" + df["aligner"].astype(str))


def _pairnorm(df):
    """each pair count / sum of the 231 pair counts of that MSA (removes the n^2 * L size effect)"""
    cols = [c for c in df.columns if PAIR_RE.match(str(c))]
    if not cols:
        return df
    df = df.copy()
    tot = df[cols].sum(axis=1).replace(0, 1)
    df[cols] = df[cols].div(tot, axis=0)
    return df


def _pairdiv(df, how):
    """pairlen: each pair count / msa_length; pairseq: each pair count / C(N,2) (number of sequence pairs)"""
    cols = [c for c in df.columns if PAIR_RE.match(str(c))]
    if not cols:
        return df
    df = df.copy()
    if how == "pairlen":
        den = df["msa_length"]
    else:
        n = df["taxa_num"]
        den = n * (n - 1) / 2
    df[cols] = df[cols].div(den.replace(0, 1), axis=0)
    return df


def fit_transform_X_capture(self, *a, **k):
    """the lab's feature scaling, plus: pair shares (pairnorm), per-aligner groups, and remembering the column names"""
    if VARIANTS.get(NAME, (None, None))[1] == "pairnorm":
        a = tuple(_pairnorm(x) for x in a[:4]) + tuple(a[4:])
    if VARIANTS.get(NAME, (None, None))[1] in ("pairlen", "pairseq"):
        a = tuple(_pairdiv(x, VARIANTS[NAME][1]) for x in a[:4]) + tuple(a[4:])
    if WITHIN_ALIGNER:
        a = (_wa(a[0]), _wa(a[1])) + tuple(a[2:])
    out = _orig_fit_transform_X(self, *a, **k)
    FEATURE_NAMES["names"] = [str(n) for n in self.feature_names_out]
    return out


_scaling.FeatureScaler.fit_transform_X = fit_transform_X_capture

if MIX_RANK is not None:   # Model 2 loss (custom_mse of the paper) + W x weighted RankNet
    from dl_model.modeling import losses as _L

    class MixedRankLoss(tf.keras.losses.Loss):
        def __init__(self, top_k=8, ranking_weight=1.33, w=0.1, decay=0.3, name="custom_mse_mixrank"):
            super().__init__(name=name)
            self.top_k, self.ranking_weight, self.w, self.decay = top_k, ranking_weight, w, decay

        def call(self, y_true, y_pred):
            y_true, y_pred = _L._flatten(y_true, y_pred)
            base = tf.reduce_mean(tf.square(y_true - y_pred)) + self.ranking_weight * _L._rank_loss_topk(y_true, y_pred, self.top_k)
            return base + self.w * _L._weighted_ranknet(y_true, y_pred, self.decay, 1e-6)

    _orig_make_loss = model_train.make_loss

    def _make_loss_mixed(loss_fn, **kw):
        if loss_fn == "custom_mse":
            return MixedRankLoss(top_k=kw.get("top_k", 8), ranking_weight=kw.get("ranking_weight", 1.33), w=MIX_RANK,
                                 decay=kw.get("topk_weight_decay", 0.3))
        return _orig_make_loss(loss_fn, **kw)

    model_train.make_loss = _make_loss_mixed

if ONLY_ALIGNER:   # one model per aligner: keep only that aligner's MSAs after the lab's preprocessing
    from dl_model.data_processing import preprocess as _prep
    _orig_preprocess = _prep.DatasetPreprocessor.preprocess

    def preprocess_one_aligner(self, df):
        df = _orig_preprocess(self, df)
        out = df[df["aligner"] == ONLY_ALIGNER].copy()
        print(f"--aligner {ONLY_ALIGNER}: {len(out)} of {len(df)} MSAs, {out['code1'].nunique()} families", flush=True)
        return out

    _prep.DatasetPreprocessor.preprocess = preprocess_one_aligner

if WITHIN_ALIGNER:   # rank-scale d_seq per family x aligner (the features are handled in fit_transform_X_capture)
    from dl_model.config.constants import ALIGNER_COL
    _orig_transform_y = _scaling.FeatureScaler.transform_y
    WA_GROUPS = {}   # train/test family|aligner labels, set from the data frames before transform_y

    def transform_y_wa(self, y_train, y_test, groups_train, groups_test):
        gtr = groups_train.astype(str) + "|" + WA_GROUPS["train"].reindex(groups_train.index).astype(str)
        gte = groups_test.astype(str) + "|" + WA_GROUPS["test"].reindex(groups_test.index).astype(str)
        return _orig_transform_y(self, y_train, y_test, gtr, gte)

    _scaling.FeatureScaler.transform_y = transform_y_wa
    _orig_fit_X_wa = _scaling.FeatureScaler.fit_transform_X

    def fit_X_remember_aligner(self, train_df, test_df, *a, **k):
        WA_GROUPS["train"], WA_GROUPS["test"] = train_df[ALIGNER_COL], test_df[ALIGNER_COL]
        return _orig_fit_X_wa(self, train_df, test_df, *a, **k)

    _scaling.FeatureScaler.fit_transform_X = fit_X_remember_aligner

    # per_aligner=True needs the aligner-mask fix in dl_model/batching/batch_generator.py (in our patch)

# ---------------------------------------------------------------------------------------------
# Model E variants (VARIANTS above): transforms of the pair columns, fitted on the training families only
# ---------------------------------------------------------------------------------------------
PAIR_RE = re.compile(r"^([a-z\-])_([a-z\-])$")
GAP_FEATURES = {"num_gap_segments_norm", "av_gap_segment_length", "gaps_len_one", "gaps_len_two", "gaps_len_three",
                "gaps_len_four_plus", "num_unique_gaps", "num_unique_gaps_norm", "avg_unique_gap_length",
                "gaps_1seq_len1", "gaps_2seq_len1", "gaps_1seq_len2", "gaps_2seq_len2", "gaps_1seq_len3", "gaps_2seq_len3",
                "gaps_1seq_len4plus", "gaps_2seq_len4plus", "gaps_all_except_1_len1", "gaps_all_except_1_len2",
                "gaps_all_except_1_len3", "gaps_all_except_1_len4plus", "num_cols_no_gaps", "num_cols_1_gap",
                "num_cols_2_gaps", "num_cols_all_gaps_except1"}   # the 25 non-SoP gap features of Model D


def pair_columns():
    """indices of the 231 pair columns and of the 210 amino-acid ones (no gap) in the scaled matrix"""
    names = [re.sub(r"_(rank|zscore|scaled)$", "", n) for n in FEATURE_NAMES["names"]]
    pairs = [i for i, n in enumerate(names) if PAIR_RE.match(n)]
    aa = [i for i in pairs if "-" not in names[i]]
    return np.array(pairs), np.array(aa)


TRANSFORM = VARIANTS.get(NAME, (None, None))[1] if "VARIANTS" in globals() else None
L1_INPUT = 1e-4      # strength of the extra L1 on the input layer (model_e_l1input)


def transform_features(X_train, X_test, y_train, groups_train, tr_ids, fit_mask=None):
    """returns X_train, X_test after the variant's transform (fitted on training families only)"""
    if TRANSFORM not in ("aa210", "learned", "learned231", "lasso", "learnedgap"):
        return X_train, X_test
    Xtr, Xte = np.asarray(X_train, dtype=np.float64), np.asarray(X_test, dtype=np.float64)
    pairs, aa = pair_columns()
    others = np.setdiff1d(np.arange(Xtr.shape[1]), pairs)
    fit_rows = fit_mask if fit_mask is not None else np.isin(np.asarray(groups_train), tr_ids)
    y = np.asarray(y_train, dtype=np.float64)
    if TRANSFORM == "aa210":
        keep = np.sort(np.concatenate([others, aa]))
        EXTRA["n_pairs_kept"] = int(len(aa))
        return Xtr[:, keep], Xte[:, keep]
    if TRANSFORM in ("learned", "learned231"):
        # E-LearnedSoP: S = sum_ab w_ab * AA_ab, the SoP substitution formula with weights learned by Ridge (alpha = 10)
        from sklearn.linear_model import Ridge
        use = aa if TRANSFORM == "learned" else pairs     # 210 amino-acid pairs, or all 231 incl. gap pairs
        rg = Ridge(alpha=10.0).fit(Xtr[np.ix_(np.flatnonzero(fit_rows), use)], y[fit_rows])   # np.ix_: no full-width copy (memory)
        f_tr, f_te = Xtr[:, use] @ rg.coef_, Xte[:, use] @ rg.coef_
        sd = f_tr[fit_rows].std() or 1.0
        mu = f_tr[fit_rows].mean()
        EXTRA["n_pairs_kept"] = 0
        return (np.column_stack([Xtr[:, others], (f_tr - mu) / sd]),
                np.column_stack([Xte[:, others], (f_te - mu) / sd]))
    if TRANSFORM == "learnedgap":
        from sklearn.linear_model import Ridge
        names = [re.sub(r"_(rank|zscore|scaled)$", "", n) for n in FEATURE_NAMES["names"]]
        use = np.array([i for i, n in enumerate(names) if n in GAP_FEATURES or n.startswith("-_")])
        rg = Ridge(alpha=10.0).fit(Xtr[np.ix_(np.flatnonzero(fit_rows), use)], y[fit_rows])
        f_tr, f_te = Xtr[:, use] @ rg.coef_, Xte[:, use] @ rg.coef_
        sd = f_tr[fit_rows].std() or 1.0
        mu = f_tr[fit_rows].mean()
        EXTRA["n_pairs_kept"] = int(len(pairs))
        EXTRA["n_gap_inputs"] = int(len(use))
        EXTRA["learned_gap_weights"] = {names[i]: float(w) for i, w in zip(use, rg.coef_)}
        return (np.column_stack([Xtr, (f_tr - mu) / sd]), np.column_stack([Xte, (f_te - mu) / sd]))
    if TRANSFORM == "lasso":
        from sklearn.linear_model import LassoCV
        from sklearn.model_selection import GroupKFold
        rng = np.random.default_rng(0)
        idx = np.flatnonzero(fit_rows)
        idx = rng.choice(idx, size=min(120_000, len(idx)), replace=False)
        g = np.asarray(groups_train)[idx]
        Xp = Xtr[np.ix_(idx, pairs)]   # np.ix_: no full-width copy (memory)
        las = LassoCV(cv=GroupKFold(n_splits=3).split(Xp, y[idx], g), n_alphas=30,
                      max_iter=3000, n_jobs=2, random_state=0).fit(Xp, y[idx])
        sel = pairs[np.abs(las.coef_) > 1e-8]
        EXTRA["n_pairs_kept"] = int(len(sel))
        EXTRA["lasso_alpha"] = float(las.alpha_)
        keep = np.sort(np.concatenate([others, sel]))
        return Xtr[:, keep], Xte[:, keep]


if TRANSFORM == "l1input":
    from tensorflow.keras import regularizers as _reg
    from tensorflow.keras.layers import Dense as _Dense
    _orig_build = model_train.build_model

    def build_with_input_l1(input_dim, cfg):
        m = _orig_build(input_dim, cfg)
        first = next(l for l in m.layers if isinstance(l, _Dense))
        base = cfg.l2 if cfg.regularizer_name == "l2" else 0.0
        first.kernel_regularizer = _reg.l1_l2(l1=L1_INPUT, l2=base)
        # rebuild so Keras registers the new regularizer
        return tf.keras.models.clone_model(m)

    model_train.build_model = build_with_input_l1

# ---------------------------------------------------------------------------------------------
# Wrapper around Trainer.fit_predict: applies the options above, trains, then scores the
# train / validation / test families
# ---------------------------------------------------------------------------------------------
_orig_fit_predict = model_train.Trainer.fit_predict
_orig_split = model_train.train_test_split
SPLIT = {}   # the (train ids, validation ids) model_train.py must use for this run (learning curve)


def split_for_model_train(codes, test_size=0.2, random_state=42):
    return SPLIT["ids"] if "ids" in SPLIT else _orig_split(codes, test_size=test_size, random_state=random_state)


model_train.train_test_split = split_for_model_train
EXTRA = {}   # extra values of the current run, saved to the json


def fit_predict_with_scores(self, X_train, y_train, X_test, y_test, train_cfg, train_df=None,
                            groups_train=None, aligners_train=None, **kw):
    SPLIT.clear()
    if FRAC < 1.0:
        tr_full, va_ids = _orig_split(groups_train.unique(), test_size=0.2, random_state=42)
        rng = np.random.default_rng(EXTRA["seed"])
        tr_sub = rng.choice(tr_full, size=max(2, int(round(FRAC * len(tr_full)))), replace=False)
        keep = np.isin(np.asarray(groups_train), np.concatenate([tr_sub, va_ids]))
        X_train = X_train[keep] if isinstance(X_train, np.ndarray) else X_train.iloc[keep]
        y_train = y_train[keep] if isinstance(y_train, np.ndarray) else y_train.iloc[keep]
        train_df, groups_train = train_df.iloc[keep], groups_train.iloc[keep]
        aligners_train = aligners_train.iloc[keep] if aligners_train is not None else None
        SPLIT["ids"] = (tr_sub, va_ids)
        EXTRA["n_train_families"] = int(len(tr_sub))
    else:
        EXTRA["n_train_families"] = int(round(len(groups_train.unique()) * 0.8))
    _tr_ids = SPLIT["ids"][0] if "ids" in SPLIT else _orig_split(groups_train.unique(), test_size=0.2, random_state=42)[0]
    _fit_mask = None
    if train_cfg.batch_generation != "custom":
        # Model 1: Keras validation = the last 20% of the training rows -> fit transforms on the first 80% only
        _n = len(np.asarray(y_train))
        _fit_mask = np.zeros(_n, dtype=bool)
        _fit_mask[: int(np.ceil(_n * (1 - train_cfg.validation_split)))] = True
    X_train, X_test = transform_features(X_train, X_test, y_train, groups_train, _tr_ids, _fit_mask)
    if ALIGNER_ONEHOT:
        a_tr = np.asarray(WA_GROUPS["train"]).astype(str)
        a_te = np.asarray(WA_GROUPS["test"]).astype(str)
        assert len(a_tr) == len(np.asarray(X_train)) and len(a_te) == len(np.asarray(X_test))
        oh = lambda a: (a[:, None] == np.array(ALIGNER_LIST)[None, :]).astype(np.float64)
        X_train = np.column_stack([np.asarray(X_train, dtype=np.float64), oh(a_tr)])
        X_test = np.column_stack([np.asarray(X_test, dtype=np.float64), oh(a_te)])
    EXTRA["n_features"] = int(np.asarray(X_train).shape[1])

    res = _orig_fit_predict(self, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
                            train_cfg=train_cfg, train_df=train_df, groups_train=groups_train,
                            aligners_train=aligners_train, **kw)

    gtr = np.asarray(groups_train)
    X_all = np.asarray(X_train, dtype=np.float64)
    codes = train_df[CODE_COL].to_numpy()
    y_tr = np.asarray(y_train)
    if train_cfg.batch_generation == "custom":
        # Model 2: the same train/validation family split model_train.py uses (custom batches)
        tr_ids, va_ids = SPLIT["ids"] if "ids" in SPLIT else train_test_split(groups_train.unique(), test_size=0.2, random_state=42)
        masks = {"train": np.isin(gtr, tr_ids), "validation": np.isin(gtr, va_ids)}
    else:
        # Model 1: Keras validation_split = the last 20% of the training rows (rows are sorted by family)
        split_at = int(np.ceil(len(y_tr) * (1 - train_cfg.validation_split)))
        va = np.zeros(len(y_tr), dtype=bool)
        va[split_at:] = True
        masks = {"train": ~va, "validation": va}
        EXTRA["families_in_both_train_and_val"] = int(len(set(gtr[~va]) & set(gtr[va])))
    for part, m in masks.items():
        EXTRA[part] = scores(res["model"], X_all[m], y_tr[m], gtr[m], codes[m])
    h = res["history"].history
    EXTRA["history"] = {k: [float(v) for v in vals] for k, vals in h.items()}
    EXTRA["epochs_run"] = len(h["loss"])
    EXTRA["best_epoch"] = int(np.argmin(h["val_loss"])) + 1
    return res


model_train.Trainer.fit_predict = fit_predict_with_scores

# ---------------------------------------------------------------------------------------------
# Training, one seed at a time. Seeds that are already in results/<tag>.json are skipped.
# ---------------------------------------------------------------------------------------------
Path("results").mkdir(exist_ok=True)
out_json = Path(f"results/{TAG}.json")
done = json.loads(out_json.read_text()) if out_json.exists() else {"name": NAME, "runs": {}}

for seed in SEEDS:
    if str(seed) in done["runs"]:
        print(f"{NAME} seed {seed}: already done, skipping", flush=True)
        continue
    print(f"\n{'=' * 60}\n{NAME} [{CONFIG}] - overfitting check - random_state={seed}\n{'=' * 60}", flush=True)
    data_cfg = DataConfig(features_file=DATASETS[NAME], true_score_name="dseq_from_true", test_size=0.2,
                          deduplicated=False, empirical=NAME.startswith("balibase"), min_rows_per_code_after_dedup=1,
                          number_of_msas_threshold_simulated=1, number_of_msas_threshold_empirical=1,
                          random_state=seed, split_by_family_id=True)
    feat_cfg = FeatureConfig(mode=1, remove_correlated_features=False,
                             scaler_type_features=CFG["scaler"], scaler_type_labels=CFG["scaler"])
    train_cfg = TrainConfig(epochs=3 if QUICK else 50, batch_size=HP["batch_size"], learning_rate=HP["learning_rate"],
                            neurons=tuple(HP["neurons"]), dropout_rate=HP["dropout_rate"],
                            regularizer_name=HP["regularizer_name"], l1=HP["l1"], l2=HP["l2"], loss_fn=LOSS or CFG["loss_fn"],
                            **{**dict(alpha=0, eps=0, top_k=8, ranking_weight=1.33, margin=0.0), **LOSS_KW.get(LOSS or "", {})},
                            batch_generation=CFG["batch_generation"], repeats=1, mixed_portion=0.0, per_aligner=WITHIN_ALIGNER)
    out_cfg = OutputConfig(out_dir=f"models/{TAG}_seed{seed}", run_id=f"{TAG}_seed{seed}", verbose=False,
                           save_model=False, save_scaled_csv=False, save_predictions_csv=True,
                           save_plots=False, save_scaler=False, save_features_csv=False)
    EXTRA.clear()
    EXTRA["seed"] = seed
    exp = RegressionExperiment(data_cfg, feat_cfg, train_cfg, out_cfg, ShapExplainConfig(enabled=False))
    out = exp.run()
    m = out["metrics"]
    test = {k: m[k] for k in ("mse", "pearson_r", "avg_per_msa_corr", "median_per_msa_corr", "top50_percentage")}
    run = {"train": EXTRA["train"], "validation": EXTRA["validation"], "test": test,
           "keras_val_loss_last": m["val_loss"], "keras_test_loss": m["test_loss"],
           "epochs_run": EXTRA["epochs_run"], "best_epoch": EXTRA["best_epoch"],
           "frac": FRAC, "n_train_families": EXTRA["n_train_families"], "n_features": EXTRA.get("n_features"),
           "n_pairs_kept": EXTRA.get("n_pairs_kept"), "lasso_alpha": EXTRA.get("lasso_alpha"),
           "learned_gap_weights": EXTRA.get("learned_gap_weights"), "history": EXTRA["history"]}
    done["runs"][str(seed)] = run
    out_json.write_text(json.dumps(done, indent=1))   # saved after every seed, so a stopped run can be resumed
    print(f"-> avg per-batch r  train={run['train']['avg_per_msa_corr']:.4f}  "
          f"val={run['validation']['avg_per_msa_corr']:.4f}  test={test['avg_per_msa_corr']:.4f}  "
          f"| epochs {run['epochs_run']} (best {run['best_epoch']})", flush=True)
    del exp, out
    tf.keras.backend.clear_session()
    gc.collect()

print(f"\nSaved to {out_json}")
