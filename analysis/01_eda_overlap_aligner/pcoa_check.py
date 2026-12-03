"""
PCoA of the alternative MSAs of a few families, using d_seq between every two MSAs, and a PERMANOVA test
of whether the MSAs group by aligner (a picture of report section 4.1.3: does the aligner dominate?).

For each family:
  1. read the family's MSA files from the lab server into a temporary folder on the Mac
     (rsync, read-only on the server, the temporary copy is deleted at the end)
  2. take a random sample of MSAs per aligner (--per-aligner)
  3. compute d_seq between every two sampled MSAs (and from each MSA to the true alignment, from the
     feature table), giving a distance matrix
  4. PCoA (classical multidimensional scaling): find the axes that best keep these distances, plot the
     MSAs on the first two, coloured by aligner, with the true alignment as a star
  5. PERMANOVA: the share of the squared distances explained by the aligner (R2, like eta^2 in 3.4.6)
     and its p-value from 999 random shuffles of the aligner labels

d_seq here is the same distance as in Serok et al. (2026) (distance_calc.py): for a residue, the share of
the other sequences whose partner (a residue, or "a gap of that sequence") differs between the two MSAs,
averaged over residues. To keep it fast we average over a fixed random sample of residues (--residues).
If the true alignment file is found on the server, the script checks its d_seq against the feature table.

Needs the SSH master connection, opened once with the password (TAU VPN if off campus):
  ssh -fN -o ControlMaster=yes -o ControlPersist=yes -o ControlPath=~/.ssh/cm_%r@%h_%p ronboker1@slurmlogin.tau.ac.il
Usage (in this folder, on the Mac):
  python pcoa_check.py                                  # 2 OrthoMaM + 2 BAliBASE families, chosen at random
  python pcoa_check.py --families 100134934,BBA0106     # specific families
Output: results/pcoa_<family>.png and results/pcoa_summary.txt
"""
import argparse
import os
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LAB1 = Path(__file__).resolve().parents[3]
FEATURES = {"orthomam": LAB1 / "the data" / "orthomam_features_w_aligner_090426.csv",
            "balibase": LAB1 / "the data" / "balibase_features_w_aligner_090426.csv"}
REMOTE = "ronboker1@slurmlogin.tau.ac.il"
SERVER_DIRS = {"orthomam": "/groups/pupko/kseniap/DataSets/OrthoMaM_v12a_new/SIM_DISTANT/ALL_MSAs",
               "BBA": "/groups/pupko/kseniap/BaliBase4/RV10/ALL_MSAs_BaliBase",
               "BBS": "/groups/pupko/kseniap/BaliBase4/RV11-50/ALL_MSAs_BaliBase11-50"}
SSH = "ssh -o BatchMode=yes -o ControlMaster=auto -o ControlPersist=15m -o ControlPath=~/.ssh/cm_%r@%h_%p"
ALIGNERS = ["mafft", "prank", "muscle", "baliphy"]
COLORS = {"mafft": "#1f77b4", "prank": "#ff7f0e", "muscle": "#2ca02c", "baliphy": "#9467bd"}


def server_dir(fam):
    return SERVER_DIRS.get(fam[:3], SERVER_DIRS["orthomam"])


def fetch(fam, tmp):
    """Copy one family folder from the server to the Mac. Only server -> Mac, nothing is written on the server."""
    assert ":" not in str(tmp), "the destination must be a folder on the Mac"
    r = subprocess.run(["rsync", "-a", "-e", SSH, f"{REMOTE}:{server_dir(fam)}/{fam}", f"{tmp}/"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"could not read {fam} from the server - is the SSH master open? {r.stderr[-200:]}")


def read_fasta(path):
    """Returns {sequence name: aligned sequence}."""
    seqs, name = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:].split()[0]
            seqs[name] = []
        elif name:
            seqs[name].append(line)
    return {n: "".join(s) for n, s in seqs.items()}


def match_names(other, ref):
    """Renames the sequences of `other` to the names used in `ref` (the MSAs). The true-alignment file can
    name sequences differently (e.g. '1a06_' vs '1a06_A'), so match by the ungapped sequence first and by a
    loosened name (lower case, letters and digits only) second."""
    ungap = lambda s: "".join(c for c in s.upper() if c.isalpha())
    loose = lambda n: "".join(c for c in n.lower() if c.isalnum())
    by_seq, by_name = {}, {}
    for n, s in ref.items():
        by_seq.setdefault(ungap(s), []).append(n)
        by_name[loose(n)] = n
    out = {}
    for n, s in other.items():
        cands = [c for c in by_seq.get(ungap(s), []) if c not in out]
        new = n if n in ref else (cands[0] if cands else by_name.get(loose(n)))
        if new is None or new in out:
            raise KeyError(f"no match for '{n}' in the MSAs")
        out[new] = s
    missing = set(ref) - set(out)
    if missing:
        raise KeyError(f"{len(missing)} MSA sequences not in the true file, e.g. '{sorted(missing)[0]}'")
    return out


def partner_table(msa, names, residues):
    """For each sampled residue (sequence i, its k-th residue), what stands opposite it in every sequence:
    the residue number in that sequence, or 0 for a gap. Two MSAs agree on a residue's partner in sequence j
    exactly when these numbers are equal, which is the d_seq comparison."""
    rows = [msa[n] for n in names]
    is_res = np.array([[c.isalpha() for c in r] for r in rows])          # N x L
    numbers = np.where(is_res, np.cumsum(is_res, axis=1), 0)             # residue number, 0 for gap
    out = np.empty((len(residues), len(names)), dtype=np.int32)
    for r, (i, k) in enumerate(residues):
        col = np.flatnonzero(is_res[i])[k]                               # the column of residue k of sequence i
        out[r] = numbers[:, col]
    return out


def d_seq_matrix(tables, n_seq):
    n = len(tables)
    D = np.zeros((n, n))
    for a in range(n):
        diff = (tables[a][None] != tables[a + 1:]).sum(axis=(1, 2))
        D[a, a + 1:] = D[a + 1:, a] = diff / (tables[a].shape[0] * (n_seq - 1))
    return D


def pcoa(D):
    n = len(D)
    J = np.eye(n) - 1 / n
    B = -0.5 * J @ (D ** 2) @ J
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    share = vals[:2] / vals[vals > 0].sum()
    return vecs[:, :2] * np.sqrt(np.maximum(vals[:2], 0)), share


def permanova(D, groups, perms=999, seed=1):
    """Pseudo-F and R2 from the distance matrix (Anderson 2001 style), p-value by shuffling the labels."""
    D2, n = D ** 2, len(D)
    labels = np.unique(groups)

    def stats(g):
        ss_total = D2[np.triu_indices(n, 1)].sum() / n
        ss_within = sum(D2[np.ix_(g == l, g == l)][np.triu_indices((g == l).sum(), 1)].sum() / (g == l).sum()
                        for l in labels)
        ss_between = ss_total - ss_within
        f = (ss_between / (len(labels) - 1)) / (ss_within / (n - len(labels)))
        return f, ss_between / ss_total

    f_obs, r2 = stats(groups)
    rng = np.random.default_rng(seed)
    hits = sum(stats(rng.permutation(groups))[0] >= f_obs for _ in range(perms))
    return f_obs, r2, (hits + 1) / (perms + 1)


def run_family(fam, ids, args, tmp):
    g_all = ids[ids.code1 == fam]
    g = g_all[g_all.aligner.isin(ALIGNERS)]          # OrthoMaM also lists the true alignment (aligner "TRUE")
    fetch(fam, tmp)
    files = {p.name: p for p in (tmp / fam).rglob("*") if p.is_file()}
    files.update({p.stem: p for p in list(files.values()) if p.stem not in files})   # also find "x" as "x.fasta"
    rng = np.random.default_rng(args.seed)
    sample = pd.concat([grp.sample(min(args.per_aligner, len(grp)), random_state=args.seed)
                        for _, grp in g[g.code.isin(files)].groupby("aligner")])
    msas = [read_fasta(files[c]) for c in sample.code]
    names = sorted(msas[0])
    lengths = [sum(ch.isalpha() for ch in msas[0][n]) for n in names]

    # the same random residues for every MSA (a residue is the same object whatever the alignment)
    all_res = [(i, k) for i, L in enumerate(lengths) for k in range(L)]
    pick = rng.choice(len(all_res), size=min(args.residues, len(all_res)), replace=False)
    residues = [all_res[p] for p in pick]
    tables = [partner_table(m, names, residues) for m in msas]
    D = d_seq_matrix(np.array(tables), len(names))

    # the true alignment: distances to it come from the feature table
    to_true = sample.dseq_from_true.values
    check = ""
    true_codes = [c for c in g_all.code[~g_all.aligner.isin(ALIGNERS)] if c in files]
    is_fasta = lambda p: open(p).readline().startswith(">")         # skip trees and other non-alignment files
    true_files = [files[c] for c in true_codes if is_fasta(files[c])] or \
                 sorted({p for n, p in files.items() if "true" in n.lower() and "tree" not in n.lower()
                         and n not in set(g_all.code) and is_fasta(p)})
    if true_files:
        try:
            t = partner_table(match_names(read_fasta(true_files[0]), msas[0]), names, residues)
            mine = np.array([(t != x).sum() / (t.shape[0] * (len(names) - 1)) for x in tables])
            check = f", our d_seq vs the table: mean abs difference {np.abs(mine - to_true).mean():.4f}"
        except (KeyError, IndexError) as e:
            tf = true_files[0]
            first = open(tf).readline().strip()[:60]
            n_read = len(read_fasta(tf))
            check = (f", could not compare with the true alignment file ({e}); "
                     f"file={tf.name}, sequences read={n_read}, first line={first!r}")
    D_all = np.zeros((len(D) + 1, len(D) + 1))
    D_all[:-1, :-1] = D
    D_all[-1, :-1] = D_all[:-1, -1] = to_true

    coords, share = pcoa(D_all)
    f, r2, p = permanova(D, sample.aligner.values, seed=args.seed)

    fig, ax = plt.subplots(figsize=(5, 4.2))
    for al in ALIGNERS:
        m = sample.aligner.values == al
        if m.any():
            ax.scatter(coords[:-1][m, 0], coords[:-1][m, 1], s=10, alpha=0.7, color=COLORS[al], label=al)
    ax.scatter(*coords[-1], marker="*", s=220, color="black", label="reference MSA")
    best = int(np.argmin(to_true))
    ax.scatter(*coords[best], s=90, facecolors="none", edgecolors="red", linewidths=1.5, label="best alternative")
    ax.set_xlabel(f"PCoA 1 ({share[0]:.0%})")
    ax.set_ylabel(f"PCoA 2 ({share[1]:.0%})")
    ax.set_title(f"{fam}: aligner explains {r2:.0%} (PERMANOVA p = {p:.3f})", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / f"pcoa_{fam}.png", dpi=150)
    plt.close(fig)
    shutil.rmtree(tmp / fam, ignore_errors=True)          # deletes the temporary copy ON THE MAC only
    return (f"{fam}: {len(sample)} MSAs, {len(names)} sequences, {len(residues)} residues sampled{check}\n"
            f"   PERMANOVA by aligner: R2 = {r2:.2f}, pseudo-F = {f:.1f}, p = {p:.3f}; "
            f"PCoA axes 1-2 keep {share[0]:.0%} and {share[1]:.0%}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--families", default="")
    p.add_argument("--per-aligner", type=int, default=100)
    p.add_argument("--residues", type=int, default=5000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--tmp", default=os.path.expanduser("~/msa_pcoa_tmp"))
    args = p.parse_args()

    cols = ["code1", "code", "aligner", "dseq_from_true"]
    ids = pd.concat([pd.read_csv(f, usecols=cols, dtype={"code1": str, "code": str}) for f in FEATURES.values()])
    if args.families:
        fams = args.families.split(",")
    else:   # two random families from each dataset that have all four aligners
        rng = np.random.default_rng(args.seed)
        full = ids[ids.aligner.isin(ALIGNERS)].groupby("code1").aligner.nunique()
        full = full[full == 4].index
        sim = [f for f in full if not f.startswith("BB")]
        emp = [f for f in full if f.startswith("BB")]
        fams = list(rng.choice(sim, 2, replace=False)) + list(rng.choice(emp, 2, replace=False))

    tmp = Path(args.tmp)
    tmp.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    lines = []
    for fam in fams:
        print(f"{fam} ...", flush=True)
        lines.append(run_family(fam, ids, args, tmp))
        print(lines[-1], flush=True)
    with open(OUT / "pcoa_summary.txt", "a") as fh:
        fh.write("\n".join(lines) + "\n")


OUT = Path(__file__).resolve().parent / "results"

if __name__ == "__main__":
    main()
