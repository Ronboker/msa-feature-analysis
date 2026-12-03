"""Table S1 of the report: every feature by group and subgroup (Word, python-docx).

Writes Table_S1_features.docx into the current folder. The groups are defined in feature_groups.py; with
--check-table the names are also checked against the header of a feature table (e.g. ../../../csv/Model_D.csv).
Usage: python make_table_s1_word.py [--check-table PATH] [--out Table_S1_features.docx]
"""
import argparse

import pandas as pd

from docx_util import caption, new_document, table
from feature_groups import GROUPS, MODEL_D

ap = argparse.ArgumentParser()
ap.add_argument("--check-table", help="a feature table whose header must contain the 153 features of model D")
ap.add_argument("--out", default="Table_S1_features.docx")
a = ap.parse_args()
if a.check_table:
    missing = set(MODEL_D) - set(pd.read_csv(a.check_table, nrows=0).columns)
    assert not missing, f"not in {a.check_table}: {sorted(missing)}"
doc = new_document()
caption(doc, "Table S1. ", "The features by group. Model *D* uses the 65 other features, the 12 subst. SoP, the 4 gap "
        "SoP and the 72 combined SoP (153 features); the 231 pairs are our new features. _norm = the score divided by "
        "the total number of pairs in the MSA. GO = gap opening, GE = gap extension.")
rows = [[g, f"{s} ({len(n)})", ", ".join(n)] for g, subs in GROUPS for s, n in subs]
table(doc, ["Feature group", "Subgroup", "Features"], rows, [3.0, 3.4, 9.6], font_pt=8, header_pt=10, merge_first_col=True)
doc.save(a.out)
print("saved", a.out)
