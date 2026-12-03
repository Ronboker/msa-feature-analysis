"""Report Fig. 8e-f: distance of the reference MSA from each aligner's cloud of alternatives (30 + 30 MSA-batches).

Reads results/pcoa_many/per_family.csv (made by pcoa_many.py); the distance is divided by the mean distance of the
cloud's own MSAs, so values below 1 mean the reference lies inside the cloud.
Writes results/pcoa_many/truth_position_all.png. Usage (in this folder): python pcoa_truth_position.py
"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
df=pd.read_csv("results/pcoa_many/per_family.csv")
AL=["mafft","prank","muscle","baliphy"]; NAMES=["MAFFT","PRANK","Muscle","BAli-Phy"]
COL={"mafft":"#1f77b4","prank":"#ff7f0e","muscle":"#2ca02c","baliphy":"#9467bd"}
fig,axes=plt.subplots(1,2,figsize=(10,4.2),sharey=True)
rng=np.random.default_rng(1)
for ax,(ds,title) in zip(axes,[("OrthoMaM","(g) simulated (OrthoMaM, 30 MSA-batches)"),("BAliBASE","(h) empirical (BAliBASE, 30 MSA-batches)")]):
    s=df[df.dataset==ds]
    for k,a in enumerate(AL):
        r=s[f"true_to_centroid_{a}"]/s[f"spread_{a}"]
        ax.scatter(k+rng.uniform(-.18,.18,len(r)),r,s=14,alpha=.7,color=COL[a])
        ax.hlines(r.median(),k-.3,k+.3,color="black",lw=2)
        ins=(s[f"true_inside_pct_{a}"]<=0.95).sum()
        ax.text(k,ax.get_ylim()[1] if False else 0,"",)
        ax.annotate(f"inside {ins}/30",(k,1.0),xytext=(0,-14),textcoords="offset points",ha="center",fontsize=8,color="dimgray") if False else None
    ax.axhline(1,ls="--",color="gray",lw=1)
    ax.set_yscale("log"); ax.set_xticks(range(4)); ax.set_xticklabels(NAMES); ax.set_title(title,fontsize=11,loc="left")
    for k,a in enumerate(AL):
        ins=(s[f"true_inside_pct_{a}"]<=0.95).sum()
        ax.text(k,0.04,f"inside\n{ins}/30",ha="center",va="bottom",fontsize=8,color="dimgray")
axes[0].set_ylabel("distance of the reference MSA from the cloud center\n÷ mean distance of the cloud's own MSAs")
axes[0].set_ylim(0.03,None)
fig.tight_layout(); fig.savefig("results/pcoa_many/truth_position_all.png",dpi=150)
for ds in ["OrthoMaM","BAliBASE"]:
    s=df[df.dataset==ds]; print(ds,{a:round((s[f"true_to_centroid_{a}"]/s[f"spread_{a}"]).median(),2) for a in AL})
