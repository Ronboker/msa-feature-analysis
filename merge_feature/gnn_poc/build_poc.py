"""
GNN proof of concept on the only two OrthoMaM families whose MSA files are on
this machine (23410, 348262).

Builds, from the rows of these two families in lab/csv/merged_features_ordered.csv:
  poc_base.csv - all merged features (baseline for the comparison)
  poc_gnn.csv  - the same rows + 16 MSA-GNN + 16 Tree-GNN embedding columns
and keeps the raw embeddings in msa_gnn_features.csv / tree_gnn_features.csv.

The GNN extractors (LAB2/classes) are untrained, seeded networks - the
embeddings are a fixed random projection of each MSA / NJ tree.

Usage:
    python build_poc.py
"""
import contextlib
import io
import sys
from pathlib import Path

import pandas as pd

LAB = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(LAB.parent / "LAB2"))  # lab/LAB2: a copy of sp_alternative with classes/ from this folder

from classes.msa_gnn_service import MSAGNNService  # noqa: E402
from classes.tree_gnn_service import TreeGNNService  # noqa: E402

FAMILIES = ["23410", "348262"]
MERGED = LAB / "csv" / "merged_features_ordered.csv"
MSA_DIR = LAB / "sp_alternative" / "example_data" / "alternative_msas"  # has both families
DTYPES = {"code": str, "code1": str}


def main():
    df = pd.concat(c[c["code1"].isin(FAMILIES)] for c in pd.read_csv(MERGED, dtype=DTYPES, chunksize=100_000))
    print(f"{len(df)} rows from families {sorted(df['code1'].unique())}")
    df.to_csv("poc_base.csv", index=False)

    embeddings = []
    for name, service in [("msa", MSAGNNService(16, str(MSA_DIR))), ("tree", TreeGNNService(16, str(MSA_DIR)))]:
        # the NJ tree code prints every distance matrix - keep the output readable
        with contextlib.redirect_stdout(io.StringIO()) as noise:
            emb = service.generate_csv(df, f"{name}_gnn_features.csv")
        print(next(line for line in noise.getvalue().splitlines() if "MSAs embedded" in line))
        embeddings.append(emb)

    gnn = df
    for emb in embeddings:
        gnn = gnn.merge(emb, on=["code", "code1"], how="left")
    assert len(gnn) == len(df) and not gnn.filter(like="gnn_").isna().any().any()
    gnn.to_csv("poc_gnn.csv", index=False)
    print(f"poc_base.csv: {df.shape[1]} cols | poc_gnn.csv: {gnn.shape[1]} cols "
          f"(+{gnn.shape[1] - df.shape[1]} GNN features)")


if __name__ == "__main__":
    main()
