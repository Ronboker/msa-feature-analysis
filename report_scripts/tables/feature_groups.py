"""The feature groups of the report (Table S1): group -> subgroups -> feature names, as in the column names of the
feature tables (Model_D.csv etc.). 65 other + 12 substitution-only SoP + 4 gap-only SoP + 72 combined SoP = the 153
features of model D; 231 pair counts (21 gap pairs + 210 amino-acid pairs); 2 FoldMason structure scores (empirical).
"""
COMBOS = [("-10", "-0.5"), ("-6", "-0.5"), ("-10", "-1"), ("-6", "-1"), ("-10", "-0.2"), ("-6", "-0.2")]
WEIGHTS = ["HENIKOFF_with_gaps", "HENIKOFF_without_gaps", "CLUSTAL_WEIGHTS_mid_root", "CLUSTAL_WEIGHTS_diff_sum"]
AA = list("acdefghiklmnpqrstvwy")


def _unweighted(m):
    return [x for go, ge in COMBOS for x in (f"sp_{m}_GO_{go}_GE_{ge}", f"sp_norm_{m}_GO_{go}_GE_{ge}")]


def _weighted(m):
    return [f"sp_{w}_{m}_GO_{go}_GE_{ge}" for go, ge in COMBOS for w in WEIGHTS]


KMER = [f"{p}_K{k}" for k in (5, 10, 20)
        for p in ("k_mer_max", "k_mer_average", "k_mer_95_pct", "k_mer_90_pct", "kmer_sum_of_top_10")]

GROUPS = [
    ("65 other features", [
        ("General / size", ["taxa_num", "msa_length", "seq_max_len", "seq_min_len", "constant_sites_pct",
                            "n_unique_sites", "single_char_count", "double_char_count"]),
        ("Entropy", ["entropy_mean", "entropy_25_pct", "entropy_75_pct", "entropy_sum", "entropy_max"]),
        ("Gaps", ["num_gap_segments_norm", "av_gap_segment_length", "gaps_len_one", "gaps_len_two", "gaps_len_three",
                  "gaps_len_four_plus", "num_unique_gaps", "num_unique_gaps_norm", "avg_unique_gap_length",
                  "gaps_1seq_len1", "gaps_2seq_len1", "gaps_1seq_len2", "gaps_2seq_len2", "gaps_1seq_len3",
                  "gaps_2seq_len3", "gaps_1seq_len4plus", "gaps_2seq_len4plus", "gaps_all_except_1_len1",
                  "gaps_all_except_1_len2", "gaps_all_except_1_len3", "gaps_all_except_1_len4plus",
                  "num_cols_no_gaps", "num_cols_1_gap", "num_cols_2_gaps", "num_cols_all_gaps_except1"]),
        ("k-mers", KMER),
        ("Tree branch lengths", ["bl_sum", "bl_mean", "bl_25_pct", "bl_75_pct", "bl_max", "bl_min"]),
        ("Parsimony", ["parsimony_mean", "parsimony_sum", "parsimony_max", "parsimony_min", "parsimony_25_pct",
                       "parsimony_75_pct"])]),
    ("12 subst. SoP", [
        ("Plain count", ["sp_match_count", "sp_match_count_norm", "sp_mismatch_count", "sp_mismatch_count_norm"]),
        ("BLOSUM62", ["sp_match_BLOSUM62", "sp_match_norm_BLOSUM62", "sp_mismatch_BLOSUM62", "sp_mismatch_norm_BLOSUM62"]),
        ("PAM250", ["sp_match_PAM250", "sp_match_norm_PAM250", "sp_mismatch_PAM250", "sp_mismatch_norm_PAM250"])]),
    ("4 gap SoP", [("Gap opening", ["sp_go", "sp_go_norm"]), ("Gap extension", ["sp_ge", "sp_ge_norm"])]),
    ("72 combined SoP", [("Unweighted, BLOSUM62", _unweighted("BLOSUM62")), ("Unweighted, PAM250", _unweighted("PAM250")),
                         ("Weighted, BLOSUM62", _weighted("BLOSUM62")), ("Weighted, PAM250", _weighted("PAM250"))]),
    ("231 pairs", [("21 gap pairs", ["-_-"] + [f"-_{a}" for a in AA]),
                   ("210 amino-acid pairs", [f"{a}_{b}" for i, a in enumerate(AA) for b in AA[i:]])]),
    ("2 structure features (empirical data only)", [("FoldMason", ["MEAN_RES_PAIR_SCORE", "MEAN_COL_SCORE"])]),
]
EXPECTED = {"65 other features": 65, "12 subst. SoP": 12, "4 gap SoP": 4, "72 combined SoP": 72, "231 pairs": 231}
for _g, _subs in GROUPS:
    assert EXPECTED.get(_g, sum(len(n) for _, n in _subs)) == sum(len(n) for _, n in _subs), _g
MODEL_D = [f for g, subs in GROUPS[:4] for _, names in subs for f in names]      # 153 features
