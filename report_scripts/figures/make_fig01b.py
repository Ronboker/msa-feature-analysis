"""Figure 1b: correlation heatmaps for all four views (simulated / empirical, all MSAs / within MSA-batches).

Reads the cluster_check.py outputs.
Usage: python make_fig01b.py   (writes fig01b_correlation_all_views.png into the current folder)
"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

from style import CLUSTER_CHECK, plt

panels = [("orthomam_opt1_pooled_model1", "a. Simulated, all MSAs (Model 1 view)"),
          ("orthomam_opt2_withinfamily_model2", "b. Simulated, within MSA-batches (Model 2 view)"),
          ("balibase_opt1_pooled_model1", "c. Empirical, all MSAs (Model 1 view)"),
          ("balibase_opt2_withinfamily_model2", "d. Empirical, within MSA-batches (Model 2 view)")]
fig, axs = plt.subplots(2, 2, figsize=(11, 11))
for ax, (tag, title) in zip(axs.flat, panels):
    C = pd.read_csv(CLUSTER_CHECK / f"corr_{tag}.csv", index_col=0)
    D = np.clip(1 - C.abs().values, 0, 1)
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2
    order = dendrogram(linkage(squareform(D, checks=False), "average"), no_plot=True)["leaves"]
    im = ax.imshow(C.values[np.ix_(order, order)], cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    cl = pd.read_csv(CLUSTER_CHECK / f"clusters_{tag}.csv", index_col=0)["cluster"].reindex(C.index[order]).values
    s = 0
    for i in range(1, len(cl) + 1):       # a box around every cluster of 4 or more features
        if i == len(cl) or cl[i] != cl[s]:
            if i - s >= 4:
                ax.add_patch(plt.Rectangle((s - .5, s - .5), i - s, i - s, fill=False, ec="black", lw=.9))
            s = i
    ax.set_title(f"{title}\n{len(C)} features, {len(set(cl))} clusters", loc="left", fontsize=9.5, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
fig.colorbar(im, ax=axs, fraction=.025, pad=.02).set_label("Pearson r")
fig.suptitle("Feature correlations in every analysis: one large block of SoP features in all four",
             x=.02, y=.93, ha="left", fontsize=12, fontweight="bold")
fig.savefig("fig01b_correlation_all_views.png", dpi=170, bbox_inches="tight", facecolor="white")
print("saved")
