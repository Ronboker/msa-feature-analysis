# Ron Feature Ablation - Results Summary

## Setup
- Data: 2 local families (`23410`, `348262`) from `sp_alternative/example_data/alternative_msas`
- Total rows: 3210 MSAs
- Features computed via the C++ pipeline (`sp_alternative_cpp`), StatsOutput::ALL + RON_FEATURE, 2 evo models (Blosum62, go=-10/-6, ge=-0.5)
- True label: `dseq_from_true` (real, computed against each family's real TRUE alignment)
- Train/test split: by family (code1) - with only 2 families, train=1 family, test=1 family
- Model: same architecture family as production (RegressionExperiment), 20 epochs, standard batch generation, mse loss (simplified vs. production's custom_mse/ranking loss for speed)

## Results

| Variant | pearson_r | mse | val_loss |
|---|---|---|---|
| WITHOUT ron_feature (365 cols) | 0.828 | 0.0294 | 0.0226 |
| WITH ron_feature (596 cols, +231) | 0.813 | 0.0285 | 0.0204 |

## Honest interpretation

**Inconclusive.** pearson_r went slightly down, mse went slightly down too (mixed signal) - and the
difference (0.828 vs 0.813) is well within the noise you'd expect from a test set of literally
one family. This is NOT a reliable answer to "does ron_feature help the model."

## Why this can't be a real answer yet

The production dataset (`balibase_features_w_aligner_090426.csv`, 294 families, 471,573 rows) is what
the existing pretrained model (`balibase_model2`) was actually trained/evaluated on
(pearson_r=0.923 on that full dataset, without ron_feature). The raw MSA files behind that CSV are
NOT present on this machine, so ron_feature could not be computed for it, and no real comparison
at that scale is possible here.

## What a real answer needs
1. Access to the raw MSA files for the 294 production families (or regenerate them).
2. Run the C++ pipeline with StatsOutput::ALL (already includes RON_FEATURE) on all of them.
3. Retrain on the full merged dataset, with and without the 231 ron_feature columns.
4. Compare pearson_r/mse at that scale - only then is the result statistically meaningful.
