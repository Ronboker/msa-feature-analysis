"""Build network datasets from the forward-selection order over ALL 384 features (fs_all_order.json):
csv/forward_selection/Model_fs_top{K}.csv = keys + labels + taxa_num (needed by the pipeline) + the first K features.
Source csv/merged_features_ordered.csv is only read."""
import json, os, pandas as pd
order = json.load(open("fs_all_order.json"))["order"]
KEYS = ["code1", "code", "aligner", "ssp_from_true", "dseq_from_true", "dpos_from_true"]
CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../csv")   # LAB1/csv, next to the repository
out_dir = f"{CSV}/forward_selection"; os.makedirs(out_dir, exist_ok=True)
Ks = [10, 20, 40, 60]
cols = {k: KEYS + (["taxa_num"] if "taxa_num" not in order[:k] else []) + order[:k] for k in Ks}
need = sorted(set(c for v in cols.values() for c in v))
first = True
for ch in pd.read_csv(f"{CSV}/merged_features_ordered.csv", usecols=need, chunksize=50_000, dtype={"code1": str, "code": str}):
    for k in Ks:
        ch[cols[k]].to_csv(f"{out_dir}/Model_fs_top{k}.csv", mode="w" if first else "a", header=first, index=False)
    first = False
for k in Ks: print(k, len(cols[k]) - 6, "features incl. taxa_num")
