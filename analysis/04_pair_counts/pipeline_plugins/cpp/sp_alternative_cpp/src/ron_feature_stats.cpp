#include "ron_feature_stats.h"
#include <unordered_map>
#include <set>
#include <cctype>

// my new_feature(Ron)

const std::vector<char> RonFeatureStats::ALPHABET = {
    'A','C','D','E','F','G','H','I','K','L',
    'M','N','P','Q','R','S','T','V','W','Y','-'   // letters A-Z first, '-' last
};

std::string RonFeatureStats::canonical_key(char a, char b) {
    char la = static_cast<char>(std::tolower(static_cast<unsigned char>(a)));
    char lb = static_cast<char>(std::tolower(static_cast<unsigned char>(b)));
    if (la <= lb) return std::string(1, la) + "_" + std::string(1, lb);
    return std::string(1, lb) + "_" + std::string(1, la);
}

std::vector<std::string> RonFeatureStats::build_col_names() {
    std::vector<std::string> cols = {"code"};
    std::set<std::string> seen;
    for (char a : ALPHABET) {
        for (char b : ALPHABET) {
            std::string key = canonical_key(a, b);
            if (seen.insert(key).second) {
                cols.push_back(key);
            }
        }
    }
    return cols;
}

RonFeatureStats::RonFeatureStats(const std::string& code, int taxa_num, int msa_length)
    : BasicStats(code, taxa_num, msa_length, build_col_names())
{
    values.assign(ordered_col_names.size() - 1, 0);
}

void RonFeatureStats::calc_pair_counts(const std::vector<std::string>& aln) {
    if (aln.empty()) return;

    std::unordered_map<char, int> alphabet_index;
    for (size_t i = 0; i < ALPHABET.size(); ++i) {
        alphabet_index[ALPHABET[i]] = static_cast<int>(i);
    }

    std::unordered_map<std::string, int> totals;
    int msa_len = static_cast<int>(aln[0].size());
    int n_alpha = static_cast<int>(ALPHABET.size());
    std::vector<int> histo(n_alpha, 0);

    for (int col = 0; col < msa_len; ++col) {
        std::fill(histo.begin(), histo.end(), 0);
        for (const auto& seq : aln) {
            auto it = alphabet_index.find(seq[col]);
            if (it != alphabet_index.end()) {
                histo[it->second]++;   // characters outside the alphabet are skipped
            }
        }
        for (int i = 0; i < n_alpha; ++i) {
            if (histo[i] == 0) continue;
            int same = histo[i] * (histo[i] - 1) / 2;
            if (same > 0) {
                totals[canonical_key(ALPHABET[i], ALPHABET[i])] += same;
            }
            for (int j = i + 1; j < n_alpha; ++j) {
                if (histo[j] == 0) continue;
                totals[canonical_key(ALPHABET[i], ALPHABET[j])] += histo[i] * histo[j];
            }
        }
    }

    for (size_t k = 1; k < ordered_col_names.size(); ++k) {
        auto it = totals.find(ordered_col_names[k]);
        values[k - 1] = (it != totals.end()) ? it->second : 0;
    }
}

std::vector<StatValue> RonFeatureStats::get_my_features_as_list() const {
    std::vector<StatValue> res;
    res.reserve(values.size() + 1);
    res.push_back(StatValue(code));
    for (int v : values) {
        res.push_back(StatValue(v));
    }
    return res;
}
