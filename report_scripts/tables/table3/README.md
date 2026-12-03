# Table 3 (Word): pairwise model comparisons with the head-to-head columns

`make_table3_word.py` builds `Table3_full_with_head_to_head_ties.docx` (landscape): the existing columns of Table 3
(`t3_existing.tsv`, copied from the report, one row per comparison in the order of `../../pvalues/head2head.py`) and the
head-to-head columns (X closer, Y closer, Ties, X − Y with its 95% CI, P, q) from `../../pvalues/head2head_table3.csv`.
Model names in italics; D − 12 and E − 4 are written D-NoSubSoP and E-NoGapSoP, as in the report.
Usage: `python ../../pvalues/head2head.py` (once), then `python make_table3_word.py`. See also `../README.md`.
