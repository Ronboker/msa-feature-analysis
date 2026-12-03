"""
The general version of pcoa_check.py: the same PCoA/PERMANOVA test on MANY families, so the result can be
stated for the datasets and not only for four examples.

Per family (same steps as pcoa_check.py: read from the server read-only, sample MSAs per aligner, d_seq on
a fixed random sample of residues) it saves one row with:
  - PERMANOVA by aligner: R2, pseudo-F, p (999 shuffles)
  - PERMDISP: are the aligner clouds only different in SPREAD? (distance of each MSA to its aligner's
    centroid, F and p by shuffling). PERMANOVA can be significant just because one cloud is wider, so this
    tells "different place" from "different spread".
  - where the true alignment is: its distance to each aligner's centroid, and the share of that aligner's
    MSAs that are closer to the centroid (<= 0.95 means "inside the cloud")
  - mean d_seq to the true alignment per aligner (from the feature table)
  - the check of our d_seq against the table (when the true alignment file is found)
Rows are appended to results/pcoa_many/per_family.csv after every family, so a stopped run continues where
it stopped (families already in the file are skipped).

Then --summarize turns the rows into results/pcoa_many/summary.txt and summary.png: per dataset, the
distribution of R2 over families (median, IQR, bootstrap 95% CI of the mean), the share of families with a
significant aligner effect after Benjamini-Hochberg correction, the same for PERMDISP, and how often each
aligner is closest to / contains the true alignment.

Families are chosen at random (stratified: N from OrthoMaM, N from BAliBASE split evenly between BBA and BBS),
from those with all four aligners. --all takes every family.

Needs the SSH master connection (see pcoa_check.py). Usage, on the Mac, in this folder:
  python pcoa_many.py --n 30            # 30 OrthoMaM + 30 BAliBASE (15 BBA + 15 BBS)
  python pcoa_many.py --summarize       # summary of everything run so far (no server needed)
  python pcoa_many.py --n 30 --seed 2 --out results/pcoa_many_seed2   # a second, independent draw
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pcoa_check as pc                      # noqa: E402  (reuse the exact same d_seq / PERMANOVA code)

ALIGNERS = pc.ALIGNERS


def dataset_of(fam):
    return "BAliBASE" if fam.startswith("BB") else "OrthoMaM"


def to_centroids(D2, groups, extra=None):
    """Distance of every MSA to the centroid of its own group, and (optionally) of extra points to the
    centroid of every group. Uses the Gower identity, so no coordinates are needed:
    d^2(x, c_g) = mean_j d^2(x, j) - (1 / 2n_g^2) sum_jk d^2(j, k)."""
    own = np.zeros(len(D2))
    ext = {}
    for g in np.unique(groups):
        m = groups == g
        inner = D2[np.ix_(m, m)].sum() / (2 * m.sum() ** 2)
        own[m] = np.sqrt(np.maximum(D2[np.ix_(m, m)].mean(axis=1) - inner, 0))
        if extra is not None:
            ext[g] = float(np.sqrt(max(extra[m].mean() - inner, 0)))
    return own, ext


def permdisp(z, groups, perms=999, seed=1):
    """One-way ANOVA F on the distances to the group centroid, p by shuffling labels."""
    labels = np.unique(groups)

    def f_of(g):
        means = {l: z[g == l].mean() for l in labels}
        between = sum((g == l).sum() * (means[l] - z.mean()) ** 2 for l in labels) / (len(labels) - 1)
        within = sum(((z[g == l] - means[l]) ** 2).sum() for l in labels) / (len(z) - len(labels))
        return between / within

    f = f_of(groups)
    rng = np.random.default_rng(seed)
    hits = sum(f_of(rng.permutation(groups)) >= f for _ in range(perms))
    return f, (hits + 1) / (perms + 1)


def run_family(fam, ids, args, tmp):
    t0 = time.time()
    g_all = ids[ids.code1 == fam]
    g = g_all[g_all.aligner.isin(ALIGNERS)]
    pc.fetch(fam, tmp)
    try:
        files = {p.name: p for p in (tmp / fam).rglob("*") if p.is_file()}
        files.update({p.stem: p for p in list(files.values()) if p.stem not in files})
        rng = np.random.default_rng(args.seed)
        sample = pd.concat([grp.sample(min(args.per_aligner, len(grp)), random_state=args.seed)
                            for _, grp in g[g.code.isin(files)].groupby("aligner")])
        msas = [pc.read_fasta(files[c]) for c in sample.code]
        names = sorted(msas[0])
        lengths = [sum(ch.isalpha() for ch in msas[0][n]) for n in names]
        all_res = [(i, k) for i, L in enumerate(lengths) for k in range(L)]
        pick = rng.choice(len(all_res), size=min(args.residues, len(all_res)), replace=False)
        residues = [all_res[p] for p in pick]
        tables = [pc.partner_table(m, names, residues) for m in msas]
        D = pc.d_seq_matrix(np.array(tables), len(names))
        to_true = sample.dseq_from_true.values.astype(float)

        # validation against the table, as in pcoa_check.py
        check = np.nan
        true_codes = [c for c in g_all.code[~g_all.aligner.isin(ALIGNERS)] if c in files]
        is_fasta = lambda p: open(p).readline().startswith(">")
        true_files = [files[c] for c in true_codes if is_fasta(files[c])] or \
                     sorted({p for n, p in files.items() if "true" in n.lower() and "tree" not in n.lower()
                             and n not in set(g_all.code) and is_fasta(p)})
        if true_files:
            try:
                t = pc.partner_table(pc.match_names(pc.read_fasta(true_files[0]), msas[0]), names, residues)
                mine = np.array([(t != x).sum() / (t.shape[0] * (len(names) - 1)) for x in tables])
                check = float(np.abs(mine - to_true).mean())
            except (KeyError, IndexError):
                pass
    finally:
        shutil.rmtree(tmp / fam, ignore_errors=True)       # the temporary copy ON THE MAC only

    groups = sample.aligner.values
    f, r2, p = pc.permanova(D, groups, seed=args.seed)
    own, true_c = to_centroids(D ** 2, groups, extra=to_true ** 2)
    df, dp = permdisp(own, groups, seed=args.seed)
    row = {"family": fam, "dataset": dataset_of(fam), "subset": fam[:3] if fam.startswith("BB") else "OMM",
           "n_seq": len(names), "n_msa": len(sample), "residues": len(residues),
           "R2": r2, "F": f, "p": p, "disp_F": df, "disp_p": dp, "check_mean_abs_diff": check}
    for al in ALIGNERS:
        m = groups == al
        row[f"spread_{al}"] = own[m].mean() if m.any() else np.nan
        row[f"true_to_centroid_{al}"] = true_c.get(al, np.nan)
        row[f"true_inside_pct_{al}"] = (own[m] <= true_c[al]).mean() if m.any() else np.nan
        row[f"mean_dtrue_{al}"] = to_true[m].mean() if m.any() else np.nan
    row["closest_aligner"] = min(ALIGNERS, key=lambda a: row[f"mean_dtrue_{a}"])
    row["nearest_centroid"] = min(ALIGNERS, key=lambda a: row[f"true_to_centroid_{a}"])
    row["seconds"] = round(time.time() - t0, 1)
    return row


def bh(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = p[o] * len(p) / np.arange(1, len(p) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty_like(adj)
    out[o] = np.minimum(adj, 1)
    return out


def summarize(out, ids):
    d = pd.read_csv(out / "per_family.csv")
    d["p_bh"], d["disp_p_bh"] = bh(d.p), bh(d.disp_p)
    rng = np.random.default_rng(0)
    L = [f"{len(d)} families (sampled MSAs per family: {int(d.n_msa.median())}), "
         f"BH correction over all {len(d)} families\n"]
    for name, s in [("ALL", d)] + list(d.groupby("dataset")) + [(k, v) for k, v in d.groupby("subset") if k != "OMM"]:
        r = s.R2.values
        boot = [rng.choice(r, len(r)).mean() for _ in range(5000)]
        L.append(f"{name} (n = {len(s)} families)")
        L.append(f"  aligner R2: median {np.median(r):.2f} (IQR {np.percentile(r, 25):.2f}-{np.percentile(r, 75):.2f}, "
                 f"range {r.min():.2f}-{r.max():.2f}); mean {r.mean():.2f}, 95% CI {np.percentile(boot, 2.5):.2f}-"
                 f"{np.percentile(boot, 97.5):.2f}")
        L.append(f"  significant aligner effect (BH q < 0.05): {(s.p_bh < 0.05).sum()}/{len(s)}")
        L.append(f"  spread differs between aligners (PERMDISP, BH q < 0.05): {(s.disp_p_bh < 0.05).sum()}/{len(s)}; "
                 "widest cloud: " + ", ".join(f"{a} {n}" for a, n in s[[f'spread_{a}' for a in ALIGNERS]]
                                               .idxmax(axis=1).str[7:].value_counts().items()))
        L.append("  aligner closest to the true alignment (mean d_seq, sampled MSAs): " +
                 ", ".join(f"{a} {n}" for a, n in s.closest_aligner.value_counts().items()))
        L.append("  true alignment inside the cloud (<= 95% of the cloud's MSAs closer to its centre): " +
                 ", ".join(f"{a} {(s[f'true_inside_pct_{a}'] <= 0.95).sum()}" for a in ALIGNERS) +
                 f"; inside none: {(s[[f'true_inside_pct_{a}' for a in ALIGNERS]] > 0.95).all(axis=1).sum()}")
        c = s.check_mean_abs_diff.dropna()
        if len(c):
            L.append(f"  check vs the table: {len(c)}/{len(s)} families, mean abs difference max {c.max():.4f}")
        L.append("")
    # the same closest-aligner question on EVERY family and every MSA, straight from the feature table
    full = ids[ids.aligner.isin(ALIGNERS)].groupby(["code1", "aligner"]).dseq_from_true.mean().unstack()
    full["dataset"] = [dataset_of(f) for f in full.index]
    L.append("All families in the feature table (all MSAs, no sampling): aligner closest to the true alignment")
    for name, s in full.groupby("dataset"):
        L.append(f"  {name} (n = {len(s)}): " + ", ".join(f"{a} {n}" for a, n in s[ALIGNERS].idxmin(axis=1)
                                                           .value_counts().items()))
    text = "\n".join(L)
    (out / "summary.txt").write_text(text + "\n")
    print(text)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    sets = sorted(d.dataset.unique())
    for i, ds in enumerate(sets):
        r = d[d.dataset == ds].R2
        axes[0].scatter(i + rng.uniform(-0.15, 0.15, len(r)), r, s=12, alpha=0.6, color="#555")
        axes[0].hlines(r.median(), i - 0.3, i + 0.3, color="black", lw=2)
    axes[0].set_xticks(range(len(sets)), [f"{s}\n(n = {(d.dataset == s).sum()})" for s in sets])
    axes[0].set_ylabel("share of between-MSA variance explained by aligner (R²)")
    axes[0].set_ylim(0, 1)
    w = 0.8 / len(sets)
    for i, ds in enumerate(sets):
        cnt = d[d.dataset == ds].closest_aligner.value_counts().reindex(ALIGNERS, fill_value=0)
        axes[1].bar(np.arange(len(ALIGNERS)) + i * w, cnt / cnt.sum(), w, label=ds,
                    color=["#4c72b0", "#dd8452"][i % 2])
    axes[1].set_xticks(np.arange(len(ALIGNERS)) + w * (len(sets) - 1) / 2, ALIGNERS)
    axes[1].set_ylabel("share closest to the reference MSA")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=150)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30, help="families per dataset")
    p.add_argument("--all", action="store_true")
    p.add_argument("--families", default="")
    p.add_argument("--per-aligner", type=int, default=100)
    p.add_argument("--residues", type=int, default=5000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", default=str(HERE / "results" / "pcoa_many"))
    p.add_argument("--tmp", default=str(Path.home() / "msa_pcoa_tmp"))
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cols = ["code1", "code", "aligner", "dseq_from_true"]
    ids = pd.concat([pd.read_csv(f, usecols=cols, dtype={"code1": str, "code": str}) for f in pc.FEATURES.values()])
    if args.summarize:
        return summarize(out, ids)

    full = ids[ids.aligner.isin(ALIGNERS)].groupby("code1").aligner.nunique()
    full = sorted(full[full == 4].index)
    if args.families:
        fams = args.families.split(",")
    elif args.all:
        fams = full
    else:
        rng = np.random.default_rng(args.seed)
        omm = [f for f in full if not f.startswith("BB")]
        bba = [f for f in full if f.startswith("BBA")]
        bbs = [f for f in full if f.startswith("BBS")]
        fams = list(rng.choice(omm, min(args.n, len(omm)), replace=False)) + \
               list(rng.choice(bba, min(args.n // 2, len(bba)), replace=False)) + \
               list(rng.choice(bbs, min(args.n - args.n // 2, len(bbs)), replace=False))
    rows_file = out / "per_family.csv"
    done = set(pd.read_csv(rows_file, dtype={"family": str}).family) if rows_file.exists() else set()
    todo = [f for f in fams if f not in done]
    print(f"{len(fams)} families chosen, {len(fams) - len(todo)} already done, {len(todo)} to run", flush=True)

    tmp = Path(args.tmp)
    tmp.mkdir(exist_ok=True)
    t0 = time.time()
    for i, fam in enumerate(todo, 1):
        try:
            row = run_family(fam, ids, args, tmp)
        except Exception as e:                        # one bad family should not stop the run
            print(f"[{i}/{len(todo)}] {fam}: FAILED ({e})", flush=True)
            continue
        pd.DataFrame([row]).to_csv(rows_file, mode="a", header=not rows_file.exists(), index=False)
        eta = (time.time() - t0) / i * (len(todo) - i) / 60
        chk = "" if np.isnan(row["check_mean_abs_diff"]) else f", check {row['check_mean_abs_diff']:.4f}"
        print(f"[{i}/{len(todo)}] {fam}: R2 {row['R2']:.2f} (p {row['p']:.3f}), PERMDISP p {row['disp_p']:.3f}, "
              f"closest {row['closest_aligner']}{chk}  ~{eta:.0f} min left", flush=True)
    summarize(out, ids)


if __name__ == "__main__":
    main()
