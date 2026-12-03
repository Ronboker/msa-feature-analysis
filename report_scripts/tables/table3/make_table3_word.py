"""Table 3 of the report (Word, landscape): the pairwise model comparisons with the head-to-head columns.

Columns from the report (success rate, chosen dseq, Pearson, within-BAli-Phy rho, interpretation; t3_existing.tsv,
one row per comparison in the order below) plus the head-to-head columns computed by ../../pvalues/head2head.py
(X closer, Y closer, Ties, X - Y with its 95% CI over the 10 seeds, P, q over these 24 comparisons).
Model names in italics; D - 12 is written D-NoSubSoP and E - 4 E-NoGapSoP, as in the report.
Usage: python make_table3_word.py [--out Table3_full_with_head_to_head_ties.docx]
       (run ../../pvalues/head2head.py first if head2head_table3.csv is missing)
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from docx_util import add_runs, caption, new_document, set_widths, table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="Table3_full_with_head_to_head_ties.docx")
a = ap.parse_args()
H = pd.read_csv(HERE.parents[1] / "pvalues" / "head2head_table3.csv")
E = pd.read_csv(HERE / "t3_existing.tsv", sep="\t", header=None).fillna("")
assert len(H) == len(E) == 24, (len(H), len(E))
MODEL = re.compile(r"^(D-NoSubSoP|E-NoGapSoP|E-LearnedSoP|D_nostruct|E_gap21|C_gap21|[A-E])$")


def ren(t):
    return t.replace("D − 12", "D-NoSubSoP").replace("E − 4", "E-NoGapSoP")


def italic_models(t):
    return "".join(f"*{w}*" if MODEL.match(w) else w for w in re.split(r"(\s+)", ren(t)))


def sg(v):
    return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.1f}"


def fp(p, s="P"):
    return f"{s} < 0.001" if p < 0.001 else f"{s} = {p:.3f}" if p < 0.1 else f"{s} = {p:.2f}"


rows = []
for (_, h), (_, e) in zip(H.iterrows(), E.iterrows()):
    q, p = h.q_BH_24, h.paired_t_P_over_seeds
    d = f"{sg(h.diff_XminusY)} [{sg(h.ci_lo)}, {sg(h.ci_hi)}]{'' if q < 0.05 else ', n.s.'} ({fp(p)}, {fp(q, 'q')})"
    rows.append([italic_models(e[0]), e[1], e[2], e[3], e[4], f"{h.X_closer_pct:.1f}", f"{h.Y_closer_pct:.1f}",
                 f"{h.tie_pct:.1f}", d, e[5]])
doc = new_document(landscape=True)
caption(doc, "Table 3. ", "Pairwise comparisons of the models (X vs Y, 10 paired seeds). Success rate: % of MSA-batches "
        "in which the chosen MSA is closer to the true alignment than the one chosen by SoP. X closer / Y closer / Ties: "
        "% of MSA-batches in which the MSA chosen by X (or Y) has the lower dseq, or both chose the same MSA. X − Y: "
        "X closer minus Y closer, with its 95% CI. P: paired t-test over seeds; q: Benjamini–Hochberg; n.s.: q ≥ 0.05 "
        "(the CIs are not corrected).", size=10)
hdr = ["Comparison (X vs Y)", "Success rate (%)", "Chosen dseq", "Pearson", "Within-BAli-Phy ρ", "X closer (%)",
       "Y closer (%)", "Ties (%)", "X − Y [95% CI]", "Interpretation"]
widths = [2.7, 3.2, 2.7, 2.5, 2.3, 1.3, 1.3, 1.3, 3.9, 2.9]
n_sim = sum(H.comparison.str.startswith("Sim"))
all_rows = [["Simulated"] + [""] * 9] + rows[:n_sim] + [["Empirical"] + [""] * 9] + rows[n_sim:]
t = table(doc, hdr, all_rows, widths, font_pt=7.5, header_pt=8)
for r in (1, n_sim + 2):                      # the two section rows span the whole table
    c = t.cell(r, 0).merge(t.cell(r, len(hdr) - 1))
    for p in c.paragraphs:
        p._p.getparent().remove(p._p)
    add_runs(c.add_paragraph(), f"*{all_rows[r - 1][0]}*", size=8, bold=True)
set_widths(t, widths)
doc.save(a.out)
print("saved", a.out)
