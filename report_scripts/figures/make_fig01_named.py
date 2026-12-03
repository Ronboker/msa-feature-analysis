"""Figure 1a with the feature names: which features correlate with which.

Same data and order as fig01 in make_figures.py: within-family Pearson correlation, simulated data,
average-linkage order. Big figure, small labels: readable when zoomed in.
Usage: python make_fig01_named.py   (writes fig01_correlation_heatmap_named.png into the current folder)
"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

from style import CLUSTER_CHECK, plt

C = pd.read_csv(CLUSTER_CHECK / "corr_orthomam_opt2_withinfamily_model2.csv", index_col=0)
D = np.clip(1 - C.abs().values, 0, 1)
np.fill_diagonal(D, 0)
D = (D + D.T) / 2
order = dendrogram(linkage(squareform(D, checks=False), "average"), no_plot=True)["leaves"]
names = C.index[order]
Co = C.values[np.ix_(order, order)]
fig, ax = plt.subplots(figsize=(15, 14))
im = ax.imshow(Co, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=90, fontsize=4.2)
ax.set_yticks(range(len(names)))
ax.set_yticklabels(names, fontsize=4.2)
cl = pd.read_csv(CLUSTER_CHECK / "clusters_orthomam_opt2_withinfamily_model2.csv", index_col=0)["cluster"]
cl = cl.reindex(names).values
s = 0
for i in range(1, len(cl) + 1):           # a box around every cluster of 4 or more features
    if i == len(cl) or cl[i] != cl[s]:
        if i - s >= 4:
            ax.add_patch(plt.Rectangle((s - .5, s - .5), i - s, i - s, fill=False, ec="black", lw=1.0))
        s = i
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
cb.set_label("Pearson r (within MSA-batches)")
fig.tight_layout()
fig.savefig("fig01_correlation_heatmap_named.png", dpi=220, bbox_inches="tight", facecolor="white")
print("saved fig01_correlation_heatmap_named.png", len(names), "features")
