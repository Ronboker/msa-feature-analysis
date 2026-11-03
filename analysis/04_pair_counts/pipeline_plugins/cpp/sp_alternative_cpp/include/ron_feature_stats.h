#pragma once
#include "msa_basic_stats.h"
#include <vector>
#include <string>

// my new_feature(Ron)
// For every pair of alphabet symbols (20 amino acids + gap, so 231 canonical
// pairs including self-matches like a_a and gap pairs like a_-), counts how
// many sequence-pairs in the MSA share that pair of characters at the same
// alignment column, summed over all columns. Mirrors lab/my_new_feature.py,
// but accumulates per column via a histogram (same trick used by
// SubsMatrixCounterStats/compute_sp_s_and_sp_ge) instead of an O(n^2) loop
// over every sequence pair.
class RonFeatureStats : public BasicStats {
public:
    static const std::vector<char> ALPHABET;

    static std::string canonical_key(char a, char b);
    static std::vector<std::string> build_col_names();

    std::vector<int> values;

    RonFeatureStats(const std::string& code, int taxa_num, int msa_length);

    void calc_pair_counts(const std::vector<std::string>& aln);

    std::vector<StatValue> get_my_features_as_list() const override;
};
