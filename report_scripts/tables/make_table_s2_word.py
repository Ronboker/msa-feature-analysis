"""Table S2 of the report: the features retained at the best point of the backward elimination (Word, python-docx).
S2a = simulated (73 features), S2b = empirical (59), grouped as in Table S1.

Reads results/02_feature_selection/sbfe_full/seed_1234/<DATASET>_MODEL2/retained_<DATASET>_MODEL2_<k>.txt (written by
analysis/02_feature_selection/retained_features.py). Writes Table_S2_retained_features.docx into the current folder.
Usage: python make_table_s2_word.py [--sim-k 73] [--emp-k 59] [--out Table_S2_retained_features.docx]
"""
import argparse
from pathlib import Path

from docx.enum.text import WD_BREAK

from docx_util import caption, new_document, table
from feature_groups import GROUPS

SBFE = Path(__file__).resolve().parents[2] / "results" / "02_feature_selection" / "sbfe_full" / "seed_1234"
ap = argparse.ArgumentParser()
ap.add_argument("--sim-k", type=int, default=73)
ap.add_argument("--emp-k", type=int, default=59)
ap.add_argument("--out", default="Table_S2_retained_features.docx")
a = ap.parse_args()


def retained(ds, k):
    return [x for x in (SBFE / f"{ds}_MODEL2" / f"retained_{ds}_MODEL2_{k}.txt").read_text().split() if x]


def rows_for(keep):
    keep = set(keep)
    rows = [[g, s, ", ".join(x for x in n if x in keep)] for g, subs in GROUPS for s, n in subs]
    rows = [r for r in rows if r[2]]
    assert sum(len(r[2].split(", ")) for r in rows) == len(keep), "a retained feature is not in feature_groups.py"
    return rows


doc = new_document()
for label, ds, k, data in [("Table S2a. ", "ORTHOMAM", a.sim_k, "Simulated"), ("Table S2b. ", "BALIBASE", a.emp_k, "Empirical")]:
    keep = retained(ds, k)
    caption(doc, label, f"{data} data: the {len(keep)} features retained at the best point of backward elimination "
            "with retraining (Model 2, Fig. 3).")
    table(doc, ["Feature group", "Subgroup", "Features"], rows_for(keep), [3.0, 3.4, 9.6], font_pt=8, header_pt=10,
          merge_first_col=True)
    if ds == "ORTHOMAM":
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
doc.save(a.out)
print("saved", a.out)
