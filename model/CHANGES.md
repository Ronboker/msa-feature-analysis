# The model code and what we changed in it

`model/` holds the code of Serok *et al.* (2026), copied from the original repositories:

| Folder | Original repository | Commit |
|---|---|---|
| `sp_alternative/` | https://github.com/nimrodSerokTAU/sp_alternative (Python: features, Model 1 / Model 2) | 766a6a6 |
| `sp_alternative_cpp/` | https://github.com/nimrodSerokTAU/sp_alternative_cpp (C++: fast features and d_seq) | 13e3c53 |

The git history shows the changes in three steps:
1. the original code, unchanged;
2. the bug fixes;
3. our additions.

Anything not listed below is exactly as in the original repositories.

## 1. Bug fixes

| File | What was wrong | What we changed |
|---|---|---|
| `sp_alternative/dl_model/modeling/losses.py` (`_ranknet_pairwise`) | In this code a lower score means a better MSA, but the RankNet probability `sigmoid(diff_pred - margin)` rewarded the opposite order, so the loss trained the model to rank the worst MSAs first. | `sigmoid(-diff_pred - margin)` |
| `sp_alternative/dl_model/modeling/losses.py` (`_listnet`, `_approx_ndcg`) | The same direction problem: ListNet gave the top probability to the highest (worst) d_seq, and approximate NDCG gave the largest gain to the worst MSAs. | ListNet uses `softmax(-y)`; NDCG uses the relevance `max(y) - y` and ranks the lowest prediction first. |
| `sp_alternative/dl_model/batching/batch_generator.py` | With `per_aligner=True` the rows were filtered to the training (or validation) families, but the aligner labels were not, so every row could get the aligner label of another row. | The aligner labels are filtered with the same mask. Also, `Sequence` is imported from `keras.api.utils`, as needed by the Keras 3 version we used. |
| `sp_alternative/dl_model/evaluation/shap_explain.py` | SHAP crashed with more than about 249 features: its permutation explainer needs `max_evals >= 2 * features + 1`, and the default is 500. | `max_evals = max(500, 2 * n_features + 1)` |

The loss fixes matter for report section 4.6.1 (ranking losses); the aligner mask matters for the within-aligner runs (4.6).

## 2. Our additions

**An option for a fair family split** (`dl_model/config/config.py`, `dl_model/pipeline/experiment.py`).
- New: `DataConfig.split_by_family_id`. When it is True, the rows are sorted by family before the split, so a given seed puts the same families in train, validation and test for every feature table, whatever the row order of the CSV.
- The default is False, which keeps the original behaviour. All our comparisons between feature sets use True.

**The 231 pair-count features**, in both pipelines:
- `model/my_new_feature.py`: the counting itself.
- Python:
  - `classes/pair_stats.py`: wraps the counting.
  - `classes/msa.py`, `enums.py`: the new output `StatsOutput.PAIR_COUNTS`, computed with `ALL`.
  - `test_on_example_data.py`: runs it on the example data.
- C++:
  - `include/ron_feature_stats.h`, `src/ron_feature_stats.cpp`: the same counts.
  - `include/enums.h`, `src/enums.cpp`, `src/msa.cpp`: the new output `RON_FEATURE`, computed with `ALL`.
  - `src/main.cpp`: a small driver that computes only these counts on `demo_data/`.
  - `include/json.hpp`: a copy of the JSON header that is already in `features_for_msas/`.
- `CMakeLists.txt`: C++20, every `src/*.cpp` is compiled (the original list named a `src/main.cpp` that did not exist), and the `stdc++fs` link for old Linux compilers was removed.
- We removed the compiled files in `sp_alternative_cpp/build/`, because they were built before these changes. Build again with `cmake -S model/sp_alternative_cpp/sp_alternative_cpp -B build && cmake --build build`.

**SHAP for the pre-trained model** (`dl_model/pipeline/pretrained_predictor.py`, `dl_model/scripts/predict_pretrained_main.py`): the new options `--shap` and `--shap-sample-n`.

**`main.py`** (an empty file in the original): runs the whole pipeline on the example data. It extracts the features, merges them into one table and predicts with the pre-trained model and SHAP. Part 01 (feature importance) reads the SHAP values it writes (`example_data/predictions/shap_23410.csv`).

**`requirements.txt`**: numpy 2.2.6, pandas 2.2.3, scipy 1.15.3 and contourpy 1.3.2, the versions of the environment we ran.
