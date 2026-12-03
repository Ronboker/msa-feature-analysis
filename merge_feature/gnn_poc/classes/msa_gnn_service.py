"""Graph-neural-network proof of concept: embeds each MSA (residues as nodes) with an untrained (seeded) GNN and
writes the embedding as features. Used by build_gnn_features.py; not part of the report results.
"""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from classes.msa import MSA
from classes.msa_gnn import MSAGNNExtractor, msa_to_graph

logger = logging.getLogger(__name__)


class MSAGNNService:
    def __init__(self, embedding_dim: int = 16, msa_dir: str = "", seed: int = 0):
        self.embedding_dim = embedding_dim
        self.msa_dir = Path(msa_dir)
        # the extractor is not trained: fix the seed so its random weights - and therefore
        # the embeddings - are the same in every run
        torch.manual_seed(seed)
        self.extractor = MSAGNNExtractor(in_channels=23, hidden_dim=32, embedding_dim=embedding_dim)
        self.extractor.eval()

    def generate_csv(self, input_df: pd.DataFrame, output_csv_path: str) -> pd.DataFrame:
        records = []
        n_missing, n_failed = 0, 0

        for _, row in input_df.iterrows():
            code = str(row.get("code", ""))
            code1 = str(row.get("code1", row.get("group", "")))

            # `code` is usually the file name itself (already ending in .fasta); fall back to
            # appending the extension, with and without the family sub-folder
            candidates = [self.msa_dir / code1 / code, self.msa_dir / code1 / f"{code}.fasta",
                          self.msa_dir / code, self.msa_dir / f"{code}.fasta",
                          # layout on the lab server: ALL_MSAs/<code1>/<code1>/<code>
                          self.msa_dir / code1 / code1 / code, self.msa_dir / code1 / code1 / f"{code}.fasta"]
            fasta_path = next((p for p in candidates if p.is_file()), candidates[0])

            msa_emb = np.zeros(self.embedding_dim)

            if fasta_path.exists():
                try:
                    msa = MSA(dataset_name=code)
                    msa.read_me_from_fasta(fasta_path)
                    data = msa_to_graph(msa.sequences)
                    with torch.no_grad():
                        msa_emb = self.extractor(data.x, data.edge_index).squeeze(0).numpy()
                except Exception as e:
                    n_failed += 1
                    logger.warning(f"MSA-GNN failed for {code}: {e}")
            else:
                n_missing += 1

            record = {"code": code, "code1": code1}
            for i in range(self.embedding_dim):
                record[f"gnn_msa_{i}"] = msa_emb[i]

            records.append(record)

        n = len(records)
        print(f"MSA-GNN: {n - n_missing - n_failed}/{n} MSAs embedded, "
              f"{n_missing} FASTA files not found, {n_failed} failed (both filled with zeros)")
        df_out = pd.DataFrame(records)
        df_out.to_csv(output_csv_path, index=False)
        print(f"MSA-GNN features saved to: {output_csv_path}")
        return df_out