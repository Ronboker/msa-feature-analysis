"""Print full Model A (300 features) vs the two cluster-reduced versions (126 features), Model 2 config."""
import json, os
KEYS = ["pearson_r", "avg_per_msa_corr", "top50_percentage", "val_loss"]
rows = [("model_a (300 feat, full)", "results/model_a_fair.json"),
        ("model_a_rep (126, representative)", "results/model_a_rep_fair.json"),
        ("model_a_mean (126, cluster mean)", "results/model_a_mean_fair.json"),
        ("model_a_hp (75, hydrophobic/polar)", "results/model_a_hp_fair.json"),
        ("model_a_dayhoff (97, Dayhoff groups)", "results/model_a_dayhoff_fair.json"),
        ("model_d (153 feat, with SoP)", "results/model_d_fair.json"),
        ("model_d_hp (159, D + hydro/polar)", "results/model_d_hp_fair.json"),
        ("model_d_dayhoff (181, D + Dayhoff)", "results/model_d_dayhoff_fair.json")]
print(f"{'dataset':36s}" + "".join(f"{k:>24s}" for k in KEYS))
for name, path in rows:
    if not os.path.exists(path):
        print(f"{name:36s}  (missing {path})"); continue
    s = json.load(open(path))["summary"]
    print(f"{name:36s}" + "".join(f"{s[k]['mean']:>14.4f} ± {s[k]['std']:<7.4f}" for k in KEYS))
