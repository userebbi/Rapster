#!/usr/bin/env python3
"""
Paper-quality plots comparing the MW-like cluster across all k values.

Directory structure expected:
  output_mw_cluster/
    k-3_MW/  evolution_k-3_MW.txt  mergers_k-3_MW.txt
    k-2_MW/  evolution_k-2_MW.txt  mergers_k-2_MW.txt
    ...
    k3_MW/   evolution_k3_MW.txt   mergers_k3_MW.txt

Usage:
  python3 plot_mw_cluster.py --datadir output_mw_cluster --outdir figures_mw
  python3 plot_mw_cluster.py --datadir output_mw_cluster --outdir figures_mw --mergers
  python3 plot_mw_cluster.py --datadir output_mw_cluster --outdir figures_mw --fmt png
"""

import argparse
import os
import glob
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ── Publication rcParams ──────────────────────────────────────────────
mpl.rcParams.update({
    "font.family":          "serif",
    "font.serif":           ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset":     "cm",
    "font.size":            10,
    "axes.labelsize":       11,
    "axes.titlesize":       11,
    "legend.fontsize":      8.5,
    "xtick.direction":      "in",
    "ytick.direction":      "in",
    "xtick.minor.visible":  True,
    "ytick.minor.visible":  True,
    "xtick.top":            True,
    "ytick.right":          True,
    "savefig.dpi":          300,
    "savefig.bbox":         "tight",
    "figure.dpi":           150,
})

# ── Diverging palette: navy → grey → crimson ─────────────────────────
K_VALUES = [-3, -2, -1, 0, 1, 2, 3]
COLORS = {
    -3: "#08306b",   # dark navy
    -2: "#2171b5",   # medium blue
    -1: "#6baed6",   # light blue
     0: "#525252",   # neutral grey  (reference)
     1: "#fb6a4a",   # light red
     2: "#cb181d",   # medium red
     3: "#67000d",   # dark crimson
}
LW    = {k: (2.0 if k == 0 else 1.2) for k in K_VALUES}
ALPHA = {k: (1.0 if k == 0 else 0.85) for k in K_VALUES}

# ── Evolution-file column indices ────────────────────────────────────
# seed t z dt m_avg M_cl r_h R_gal v_gal t_rh t_rhBH n_star N_BH mBH_avg mBH_max ...
COL_EVO = {
    "t_myr":   1,
    "z":       2,
    "M_cl":    5,
    "r_h":     6,
    "N_BH":   12,
    "mBH_avg":13,
    "mBH_max":14,
}

# ── Mergers-file column indices ──────────────────────────────────────
# seed ind channel a e m1 m2 chi1 chi2 g1 g2 theta1 theta2 dPhi tForm zForm t z mRem chiRem gRem vGW chiEff q ...
COL_MER = {
    "channel":  2,
    "m1":       5,
    "m2":       6,
    "chi1":     7,
    "chi2":     8,
    "t_myr":   16,
    "z":       17,
    "chiEff":  22,
    "q":       23,
}


# =====================================================================
# I/O helpers
# =====================================================================
def load_evolution(filepath):
    data = np.loadtxt(filepath)
    out = {}
    for key, col in COL_EVO.items():
        out[key] = data[:, col]
    out["t_gyr"] = out["t_myr"] / 1e3
    return out


def load_mergers(filepath):
    data = np.loadtxt(filepath)
    if data.size == 0:
        return {k: np.array([]) for k in COL_MER}
    if data.ndim == 1:
        data = data.reshape(1, -1)
    out = {}
    for key, col in COL_MER.items():
        out[key] = data[:, col]
    out["t_gyr"] = out["t_myr"] / 1e3
    return out


def find_files(datadir):
    evo_files, mer_files = {}, {}
    for k in K_VALUES:
        tag = f"k{k}_MW"
        subdir = os.path.join(datadir, tag)
        for cand in glob.glob(os.path.join(subdir, "evolution_*.txt")):
            evo_files[k] = cand
            break
        for cand in glob.glob(os.path.join(subdir, "mergers_*.txt")):
            mer_files[k] = cand
            break
    return evo_files, mer_files


# =====================================================================
# Figure 1 — evolution (2×2)
# =====================================================================
def plot_evolution(evo_data, outdir, fmt="pdf"):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.5), sharex=True)

    panels = [
        ("M_cl",    r"$M_{\rm cl}\;[M_\odot]$",                        True),
        ("r_h",     r"$r_{\rm h}\;[\rm pc]$",                           False),
        ("N_BH",    r"$N_{\rm BH}$",                                     False),
        ("mBH_avg", r"$\langle m_{\rm BH}\rangle\;[M_\odot]$",          False),
    ]

    for ax, (key, ylabel, use_log) in zip(axes.flat, panels):
        for k in K_VALUES:
            if k not in evo_data:
                continue
            d = evo_data[k]
            ax.plot(d["t_gyr"], d[key],
                    color=COLORS[k], lw=LW[k], alpha=ALPHA[k],
                    zorder=10 if k == 0 else 5)
        ax.set_ylabel(ylabel)
        if use_log:
            ax.set_yscale("log")

    for ax in axes[1]:
        ax.set_xlabel(r"$t\;[\rm Gyr]$")

    # ── shared legend at bottom ──
    handles = [Line2D([0], [0], color=COLORS[k], lw=LW[k], alpha=ALPHA[k])
               for k in K_VALUES]
    labels  = [f"$k = {k:+d}$" for k in K_VALUES]
    fig.legend(handles, labels, loc="lower center", ncol=7,
               frameon=False, bbox_to_anchor=(0.5, -0.02),
               columnspacing=1.2, handlelength=1.8)

    fig.suptitle(
        r"$M_{\rm cl,0}=5.54\times10^5\,M_\odot$, "
        r"$r_{\rm h,0}=1.19\,\rm pc$, "
        r"$R_{\rm gal}=21.8\,\rm kpc$, "
        r"$Z=8.7\times10^{-4}$, "
        r"$z_{\rm form}=3.126$",
        fontsize=9, y=1.01)

    plt.tight_layout()
    path = os.path.join(outdir, f"mw_cluster_evolution.{fmt}")
    fig.savefig(path, bbox_inches="tight")
    print(f"  -> {path}")
    plt.close(fig)


# =====================================================================
# Figure 2 — mergers (1×3)
# =====================================================================
def plot_mergers(mer_data, outdir, fmt="pdf"):
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.5))

    # ---- panel 1: m1 vs m2 scatter ----
    ax = axes[0]
    for k in K_VALUES:
        if k not in mer_data or len(mer_data[k]["m1"]) == 0:
            continue
        d = mer_data[k]
        ax.scatter(d["m1"], d["m2"], c=COLORS[k], s=14, alpha=0.7,
                   edgecolors="none", zorder=10 if k == 0 else 5,
                   label=f"$k={k:+d}$")
    ax.plot([0, 300], [0, 300], "k--", lw=0.5, alpha=0.3)
    ax.set_xlabel(r"$m_1\;[M_\odot]$")
    ax.set_ylabel(r"$m_2\;[M_\odot]$")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    # ---- panel 2: chi_eff histogram ----
    ax = axes[1]
    bins_chi = np.linspace(-1, 1, 30)
    for k in K_VALUES:
        if k not in mer_data or len(mer_data[k]["chiEff"]) == 0:
            continue
        ax.hist(mer_data[k]["chiEff"], bins=bins_chi, color=COLORS[k],
                histtype="step", lw=LW[k], alpha=ALPHA[k])
    ax.set_xlabel(r"$\chi_{\rm eff}$")
    ax.set_ylabel("Count")

    # ---- panel 3: merger time histogram ----
    ax = axes[2]
    all_t = np.concatenate([mer_data[k]["t_gyr"]
                            for k in K_VALUES
                            if k in mer_data and len(mer_data[k]["t_gyr"]) > 0])
    t_max = np.max(all_t) * 1.05 if len(all_t) > 0 else 14.0
    bins_t = np.linspace(0, t_max, 25)
    for k in K_VALUES:
        if k not in mer_data or len(mer_data[k]["t_gyr"]) == 0:
            continue
        ax.hist(mer_data[k]["t_gyr"], bins=bins_t, color=COLORS[k],
                histtype="step", lw=LW[k], alpha=ALPHA[k])
    ax.set_xlabel(r"$t_{\rm merger}\;[\rm Gyr]$")
    ax.set_ylabel("Count")

    # ── shared legend ──
    handles = [Line2D([0], [0], color=COLORS[k], lw=LW[k], alpha=ALPHA[k])
               for k in K_VALUES]
    labels  = [f"$k = {k:+d}$" for k in K_VALUES]
    fig.legend(handles, labels, loc="lower center", ncol=7,
               frameon=False, bbox_to_anchor=(0.5, -0.06),
               columnspacing=1.2, handlelength=1.8)

    plt.tight_layout()
    path = os.path.join(outdir, f"mw_cluster_mergers.{fmt}")
    fig.savefig(path, bbox_inches="tight")
    print(f"  -> {path}")
    plt.close(fig)


# =====================================================================
# Main
# =====================================================================
def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datadir", default="output_mw_cluster",
                    help="Directory with k*_MW/ subdirectories")
    ap.add_argument("--outdir",  default="figures_mw",
                    help="Output directory for figures")
    ap.add_argument("--fmt",     default="pdf", choices=["pdf", "png", "svg"])
    ap.add_argument("--mergers", action="store_true",
                    help="Also plot the mergers figure (1x3)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    evo_files, mer_files = find_files(args.datadir)

    print(f"Evolution files found for k = {sorted(evo_files.keys())}")
    print(f"Mergers   files found for k = {sorted(mer_files.keys())}")

    # ── load evolution ──
    evo_data = {}
    for k, fp in sorted(evo_files.items()):
        try:
            evo_data[k] = load_evolution(fp)
            nt = len(evo_data[k]["t_myr"])
            print(f"  k={k:+d}  {nt:>6d} timesteps  "
                  f"t_max={evo_data[k]['t_gyr'][-1]:.2f} Gyr")
        except Exception as e:
            print(f"  k={k:+d}  FAILED: {e}")

    if evo_data:
        plot_evolution(evo_data, args.outdir, args.fmt)
    else:
        print("No evolution data — skip figure.")

    # ── load mergers ──
    if args.mergers:
        mer_data = {}
        for k, fp in sorted(mer_files.items()):
            try:
                mer_data[k] = load_mergers(fp)
                nm = len(mer_data[k]["m1"])
                print(f"  k={k:+d}  {nm:>5d} mergers")
            except Exception as e:
                print(f"  k={k:+d}  FAILED: {e}")

        if mer_data:
            plot_mergers(mer_data, args.outdir, args.fmt)
        else:
            print("No merger data — skip figure.")

    print("\nDone.")


if __name__ == "__main__":
    main()
