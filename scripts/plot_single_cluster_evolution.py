"""
Pick ONE physical cluster (by default: the one with median Mcl_grid among all
distinct clusters in the summary) and plot its actual TIME evolution -
Mcl(t), N_BH(t), f_BH(t) - read from the raw evolution_*.txt files, one line
per k value, overlaid on the same time axis. This shows how the exact same
initial cluster evolves differently depending on the cosmological coupling.

Usage:
    python3 plot_single_cluster_evolution.py \
        --summary /path/to/summary.txt \
        --griddir /path/to/output_grid \
        --outdir evolution_single_cluster

If your combined summary spans two grid folders (e.g. grid_fBH099 and
grid_fBH099_batch2), pass --griddir2 for the second one; the script will
look in whichever folder actually contains the matching run directory.
"""
import argparse
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

K_VALUES = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
K_COLORS = {-3.0: '#2166ac', -2.0: '#4393c3', -1.0: '#92c5de', 0.0: '#888888',
            1.0: '#f4a582', 2.0: '#d6604d', 3.0: '#b2182b'}


def load_summary(path):
    with open(path) as f:
        header_line = f.readline().strip()
    names = header_line.split()
    if names and names[0] == '#':
        names = names[1:]
    return pd.read_csv(path, sep=r'\s+', comment='#', header=None, names=names)


def cluster_id(df):
    return (df['Z_grid'].round(8).astype(str) + '_' +
            df['Mcl_grid'].round(2).astype(str) + '_' +
            df['r_grid'].round(4).astype(str) + '_' +
            df['R_grid'].round(2).astype(str) + '_' +
            df['z_form_grid'].round(4).astype(str))


def pick_median_cluster(df):
    """Return the row-group (all k) for the cluster whose Mcl_grid is
    closest to the median Mcl_grid among all distinct clusters."""
    uniq = df.drop_duplicates('cluster_id')
    target = uniq['Mcl_grid'].median()
    idx = (uniq['Mcl_grid'] - target).abs().idxmin()
    return uniq.loc[idx, 'cluster_id'], uniq.loc[idx]


def build_tag(row, k):
    """Reconstruct the run directory tag from grid parameters, matching the
    naming convention used by run_grid_all.py: k{k:+.1f}_Z{Z:.2e}_Mcl{Mcl:.2e}_r{r:.3f}_R{R:.1f}_zf{zf:.3f}"""
    return (f"k{k:+.1f}_Z{row['Z_grid']:.2e}_Mcl{row['Mcl_grid']:.2e}"
            f"_r{row['r_grid']:.3f}_R{row['R_grid']:.1f}_zf{row['z_form_grid']:.3f}")


def find_evolution_file(griddirs, tag):
    """Search for the evolution_<tag>.txt file across one or more grid
    directories, tolerating small float-formatting mismatches in the tag by
    globbing on the distinguishing prefix."""
    for gd in griddirs:
        exact = os.path.join(gd, tag, f"evolution_{tag}.txt")
        if os.path.exists(exact):
            return exact
        # fallback: glob loosely on the k+Z+Mcl prefix in case of formatting drift
        prefix = tag.split('_r')[0]  # e.g. "k+0.0_Z1.00e-03_Mcl5.00e+05"
        matches = glob.glob(os.path.join(gd, f"{prefix}*", f"evolution_{prefix}*.txt"))
        if matches:
            return matches[0]
    return None


def load_evolution(path):
    """Load an evolution_*.txt file and return t, Mcl, N_BH, f_BH, rh, N_me arrays."""
    with open(path) as f:
        header = f.readline().lstrip('#').split()
    idx = {name: i for i, name in enumerate(header)}
    data = np.loadtxt(path, comments='#')
    if data.ndim == 1:
        if data.size == 0:
            return None
        data = data.reshape(1, -1)
    t = data[:, idx['t']]
    Mcl = data[:, idx['M_cl']]
    N_BH = data[:, idx['N_BH']]
    mBH_avg = data[:, idx['mBH_avg']]
    rh = data[:, idx['r_h']]
    N_me = data[:, idx['N_me']]
    with np.errstate(divide='ignore', invalid='ignore'):
        f_BH = np.where(Mcl > 0, N_BH * mBH_avg / Mcl, np.nan)
    return t, Mcl, N_BH, f_BH, rh, N_me


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', type=str, required=True)
    ap.add_argument('--griddir', type=str, required=True, help='output_grid folder (grid 1)')
    ap.add_argument('--griddir2', type=str, default=None, help='output_grid folder (grid 2, optional)')
    ap.add_argument('--outdir', type=str, default='evolution_single_cluster')
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    griddirs = [args.griddir] + ([args.griddir2] if args.griddir2 else [])

    df = load_summary(args.summary)
    df['cluster_id'] = cluster_id(df)
    cid, row = pick_median_cluster(df)

    print(f"Selected cluster - ALL initial conditions:")
    print(f"  Mcl (initial mass)     = {row['Mcl_grid']:.4e} Msun")
    print(f"  r   (initial radius)   = {row['r_grid']:.4f} pc")
    print(f"  R   (galactocentric R) = {row['R_grid']:.4f} pc")
    print(f"  Z   (metallicity)      = {row['Z_grid']:.4e}")
    print(f"  z_form (formation z)   = {row['z_form_grid']:.4f}")
    print(f"(median Mcl among {df['cluster_id'].nunique()} distinct clusters)")

    fig, axes = plt.subplots(5, 1, figsize=(8, 16), sharex=True)
    found_any = False

    for k in K_VALUES:
        tag = build_tag(row, k)
        path = find_evolution_file(griddirs, tag)
        if path is None:
            print(f"  k={k:+.1f}: evolution file NOT FOUND (tag guess: {tag})")
            continue
        result = load_evolution(path)
        if result is None:
            print(f"  k={k:+.1f}: evolution file is empty (stillborn)")
            continue
        t, Mcl, N_BH, f_BH, rh, N_me = result
        color = K_COLORS[k]
        axes[0].plot(t, Mcl, color=color, lw=2, label=f"k={k:+.0f}")
        axes[1].plot(t, N_BH, color=color, lw=2)
        axes[2].plot(t, f_BH, color=color, lw=2)
        axes[3].plot(t, rh, color=color, lw=2)
        axes[4].plot(t, N_me, color=color, lw=2)
        found_any = True
        print(f"  k={k:+.1f}: {len(t)} rows, t_final={t[-1]:.1f} Myr, "
              f"rh_final={rh[-1]:.3f} pc, N_me_final={N_me[-1]:.0f}")

    if not found_any:
        print("\nNo evolution files were found for this cluster. Check --griddir path(s) "
              "and that the tag-reconstruction matches your actual directory naming.")
        return

    axes[0].set_ylabel('Mcl [Msun]')
    axes[0].set_yscale('log')
    axes[1].set_ylabel('N_BH')
    axes[1].set_yscale('log')
    axes[2].set_ylabel('f_BH (total)')
    axes[3].set_ylabel('rh [pc]')
    axes[4].set_ylabel('N mergers (cumulative)')
    axes[4].set_xlabel('t [Myr]')
    axes[0].legend(ncol=4, fontsize=9, title='coupling')
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(
        "Time evolution of one intermediate cluster across k values\n"
        f"Initial conditions:  Mcl={row['Mcl_grid']:.2e} Msun,  r={row['r_grid']:.3f} pc,  "
        f"R={row['R_grid']:.1f} pc,  Z={row['Z_grid']:.2e},  z_form={row['z_form_grid']:.3f}",
        fontsize=11)
    path = os.path.join(args.outdir, 'single_cluster_evolution_vs_k.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nWritten: {path}")


if __name__ == '__main__':
    main()