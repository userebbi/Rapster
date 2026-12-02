#!/usr/bin/env python3
"""
Paper-quality plots for the MW-like example cluster across all k values.

Replicates the style of the five-batch document:
  - Diverging palette: dark purple → black → dark green
  - 4 stacked vertical panels (shared log x-axis):
      Cluster mass, Number of BHs, Mean BH mass, Cumulative mergers
  - End-of-run markers: star (survives z=0), diamond (BH-dominated),
      square (BH subsystem evaporates)
  - 1×3 bar chart: Lifetime, Final mean BH mass, Total mergers

Directory structure expected:
  output_mw_cluster/
    k-3_MW/  evolution_k-3_MW.txt  mergers_k-3_MW.txt  log.txt
    ...
    k3_MW/   evolution_k3_MW.txt   mergers_k3_MW.txt   log.txt

Usage:
  python3 plot_mw_cluster.py --datadir output_mw_cluster --outdir figures_mw
  python3 plot_mw_cluster.py --datadir output_mw_cluster --outdir figures_mw --fmt png
"""

import argparse
import os
import glob
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import cm

# ── Publication rcParams ──────────────────────────────────────────────
mpl.rcParams.update({
    "font.family":          "serif",
    "font.serif":           ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset":     "cm",
    "font.size":            10,
    "axes.labelsize":       11,
    "axes.titlesize":       11,
    "legend.fontsize":      9,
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

# ── Diverging palette: purple → black → green ────────────────────────
K_VALUES = [-3, -2, -1, 0, 1, 2, 3]

_purples = cm.get_cmap("Purples")
_greens  = cm.get_cmap("Greens")

COLORS = {
    -3: _purples(0.85),   # dark purple
    -2: _purples(0.60),   # medium purple
    -1: _purples(0.38),   # light purple / lavender
      0: "#000000",        # black (reference)
      1: _greens(0.40),    # light green
      2: _greens(0.65),    # medium green
      3: _greens(0.90),    # dark green
}

# Hex versions for tick labels and text coloring
COLORS_HEX = {
    -3: "#3f007d",
    -2: "#807dba",
    -1: "#bcbddc",
      0: "#000000",
      1: "#74c476",
      2: "#238b45",
      3: "#00441b",
}

LW    = {k: (2.2 if k == 0 else 1.4) for k in K_VALUES}
ALPHA = {k: 1.0 for k in K_VALUES}

# End-of-run markers
MARKER_STYLE = {
    "survives":      dict(marker="*",  s=90, zorder=20),     # star
    "bh_dominated":  dict(marker="D",  s=55, zorder=20),     # diamond
    "bh_evaporated": dict(marker="s",  s=55, zorder=20),     # square
}
MARKER_LABELS = {
    "survives":      r"Survives to $z = 0$",
    "bh_dominated":  "BH-dominated",
    "bh_evaporated": "BH subsystem evaporates",
}

# ── Evolution-file column indices ────────────────────────────────────
# seed t z dt m_avg M_cl r_h R_gal v_gal t_rh t_rhBH n_star N_BH mBH_avg mBH_max ...
COL_EVO = {
    "t_myr":    1,
    "z":        2,
    "M_cl":     5,
    "r_h":      6,
    "N_BH":    12,
    "mBH_avg": 13,
    "mBH_max": 14,
}

# ── Mergers-file column indices ──────────────────────────────────────
# seed ind channel a e m1 m2 chi1 chi2 g1 g2 theta1 theta2 dPhi tForm zForm t z ...
COL_MER = {
    "m1":     5,
    "m2":     6,
    "t_myr": 16,
    "z":     17,
    "chiEff":22,
    "q":     23,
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
    try:
        data = np.loadtxt(filepath)
    except ValueError:
        return None
    if data.size == 0:
        return None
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
            evo_files[k] = cand; break
        for cand in glob.glob(os.path.join(subdir, "mergers_*.txt")):
            mer_files[k] = cand; break
    return evo_files, mer_files


def determine_end_state(evo):
    """Infer how the run ended from the evolution data."""
    z_final   = evo["z"][-1]
    N_BH_last = evo["N_BH"][-1]

    # Survived to z ~ 0
    if z_final < 0.05:
        return "survives"

    # BH subsystem evaporated (N_BH -> 0)
    if N_BH_last <= 2:
        return "bh_evaporated"

    # Otherwise: BH-dominated (cluster dissolved while BHs still present)
    return "bh_dominated"


# =====================================================================
# Figure 1 — Evolution (4 stacked vertical panels)
# =====================================================================
def plot_evolution(evo_data, mer_data, outdir, fmt="pdf"):
    fig, axes = plt.subplots(4, 1, figsize=(6.5, 9.0), sharex=True,
                             gridspec_kw={"hspace": 0.08})

    end_states = {k: determine_end_state(evo_data[k]) for k in evo_data}

    # ── Panel 1: Cluster mass ──
    ax = axes[0]
    for k in K_VALUES:
        if k not in evo_data: continue
        d = evo_data[k]
        ax.plot(d["t_gyr"], d["M_cl"], color=COLORS[k], lw=LW[k])
        st = end_states[k]
        ax.scatter(d["t_gyr"][-1], d["M_cl"][-1], color=COLORS[k],
                   edgecolors=COLORS[k], **MARKER_STYLE[st])
    ax.set_ylabel(r"Cluster mass  [$M_\odot$]")
    ax.set_yscale("log")

    # coupling k legend (upper right of panel 1)
    k_handles = [Line2D([0], [0], color=COLORS[k], lw=LW[k]) for k in K_VALUES]
    k_labels  = [f"$k = {k:+d}$" for k in K_VALUES]
    leg1 = ax.legend(k_handles, k_labels, title=r"coupling  $k$",
                     loc="upper right", frameon=True, framealpha=0.92,
                     edgecolor="0.8", fontsize=8.5, title_fontsize=9,
                     handlelength=1.6, labelspacing=0.3)
    # Color the legend text to match each k
    for txt, k in zip(leg1.get_texts(), K_VALUES):
        txt.set_color(COLORS_HEX[k])
        if k == 0:
            txt.set_fontweight("bold")

    # ── Panel 2: Number of BHs ──
    ax = axes[1]
    for k in K_VALUES:
        if k not in evo_data: continue
        d = evo_data[k]
        ax.plot(d["t_gyr"], d["N_BH"], color=COLORS[k], lw=LW[k])
        st = end_states[k]
        ax.scatter(d["t_gyr"][-1], max(d["N_BH"][-1], 0.8),
                   color=COLORS[k], edgecolors=COLORS[k],
                   **MARKER_STYLE[st])
    ax.set_ylabel(r"Number of BHs")
    ax.set_yscale("log")

    # ── Panel 3: Mean BH mass ──
    ax = axes[2]
    for k in K_VALUES:
        if k not in evo_data: continue
        d = evo_data[k]
        mask = d["mBH_avg"] > 0
        ax.plot(d["t_gyr"][mask], d["mBH_avg"][mask],
                color=COLORS[k], lw=LW[k])
        if mask.any():
            st = end_states[k]
            ax.scatter(d["t_gyr"][mask][-1], d["mBH_avg"][mask][-1],
                       color=COLORS[k], edgecolors=COLORS[k],
                       **MARKER_STYLE[st])
    ax.set_ylabel(r"Mean BH mass  [$M_\odot$]")
    ax.set_yscale("log")

    # "how the run ends" legend (panel 3)
    seen_states = []
    for k in K_VALUES:
        if k not in end_states: continue
        st = end_states[k]
        if st not in seen_states:
            seen_states.append(st)
    end_handles = [Line2D([0], [0], marker=MARKER_STYLE[st]["marker"],
                          color="0.4", ls="none", markersize=7)
                   for st in seen_states]
    end_labels = [MARKER_LABELS[st] for st in seen_states]
    ax.legend(end_handles, end_labels, title="how the run ends",
              loc="lower left", frameon=True, framealpha=0.92,
              edgecolor="0.8", fontsize=8, title_fontsize=8.5,
              handlelength=1.2)

    # ── Panel 4: Cumulative mergers ──
    ax = axes[3]
    any_mergers = False
    for k in K_VALUES:
        if k not in mer_data or mer_data[k] is None: continue
        md = mer_data[k]
        t_sorted = np.sort(md["t_gyr"])
        cum = np.arange(1, len(t_sorted) + 1)
        ax.step(t_sorted, cum, where="post", color=COLORS[k], lw=LW[k])
        any_mergers = True
        # end marker at final evolution timestep
        if k in evo_data:
            st = end_states[k]
            ax.scatter(evo_data[k]["t_gyr"][-1], len(t_sorted),
                       color=COLORS[k], edgecolors=COLORS[k],
                       **MARKER_STYLE[st])
    if not any_mergers:
        ax.text(0.5, 0.5, "no mergers data", transform=ax.transAxes,
                ha="center", va="center", fontsize=11, color="0.5")
    ax.set_ylabel("Cumulative mergers")
    ax.set_yscale("log")
    ax.set_xlabel(r"Time since cluster formation  [Gyr]")
    ax.set_xscale("log")

    # Suptitle with cluster parameters
    fig.suptitle(
        r"MW-like cluster:  "
        r"$M_{\rm cl}=5.54\times10^5\,M_\odot$,  "
        r"$r_h=1.19\,$pc,  "
        r"$R=21.8\,$kpc,  "
        r"$Z=8.7\times10^{-4}$,  "
        r"$z_{\rm form}=3.126$",
        fontsize=9.5, y=0.995)

    path = os.path.join(outdir, f"mw_cluster_evolution.{fmt}")
    fig.savefig(path, bbox_inches="tight")
    print(f"  -> {path}")
    plt.close(fig)


# =====================================================================
# Figure 2 — Bar chart (1×3)
# =====================================================================
def plot_bars(evo_data, mer_data, outdir, fmt="pdf"):
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.8))

    end_states = {k: determine_end_state(evo_data[k]) for k in evo_data}

    # Compute quantities per k
    lifetimes      = {}
    final_mBH_avg  = {}
    total_mergers  = {}

    for k in K_VALUES:
        if k not in evo_data: continue
        d = evo_data[k]
        lifetimes[k]     = d["t_gyr"][-1]
        mask = d["mBH_avg"] > 0
        final_mBH_avg[k] = d["mBH_avg"][mask][-1] if mask.any() else 0.0
        total_mergers[k] = 0
        if k in mer_data and mer_data[k] is not None:
            total_mergers[k] = len(mer_data[k]["m1"])

    ks = [k for k in K_VALUES if k in evo_data]
    x  = np.arange(len(ks))
    w  = 0.75

    panels = [
        (lifetimes,     "Lifetime  [Gyr]"),
        (final_mBH_avg, r"Final mean BH mass  [$M_\odot$]"),
        (total_mergers,  "Total mergers"),
    ]

    for ax, (vals, ylabel) in zip(axes, panels):
        bars = ax.bar(x, [vals.get(k, 0) for k in ks], width=w,
                      color=[COLORS[k] for k in ks], edgecolor="none")

        # end-of-run markers above bars
        for i, k in enumerate(ks):
            st = end_states.get(k)
            if st is None: continue
            yval = vals.get(k, 0)
            ypos = yval * 1.06 + 0.2
            mkr = MARKER_STYLE[st]["marker"]
            msz = MARKER_STYLE[st]["s"]
            if st == "survives":
                ax.scatter(i, ypos, facecolors="none",
                           edgecolors=COLORS[k], linewidths=1.3,
                           marker=mkr, s=msz, zorder=20, clip_on=False)
            else:
                ax.scatter(i, ypos, color=COLORS[k],
                           marker=mkr, s=msz, zorder=20, clip_on=False)

        ax.set_xticks(x)
        xlabels = [f"$k = {k:+d}$" for k in ks]
        ax.set_xticklabels(xlabels)
        # Color tick labels to match each k
        for tl, k_val in zip(ax.get_xticklabels(), ks):
            tl.set_color(COLORS_HEX[k_val])
            if k_val == 0:
                tl.set_fontweight("bold")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)

    fig.suptitle(
        r"MW-like cluster:  "
        r"$M_{\rm cl}=5.54\times10^5\,M_\odot$,  "
        r"$r_h=1.19\,$pc,  "
        r"$R=21.8\,$kpc,  "
        r"$Z=8.7\times10^{-4}$,  "
        r"$z_{\rm form}=3.126$",
        fontsize=9.5, y=1.02)

    plt.tight_layout()
    path = os.path.join(outdir, f"mw_cluster_bars.{fmt}")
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
            end = determine_end_state(evo_data[k])
            print(f"  k={k:+d}  {nt:>6d} steps  "
                  f"t_max={evo_data[k]['t_gyr'][-1]:.2f} Gyr  -> {end}")
        except Exception as e:
            print(f"  k={k:+d}  FAILED: {e}")

    # ── load mergers ──
    mer_data = {}
    for k, fp in sorted(mer_files.items()):
        try:
            mer_data[k] = load_mergers(fp)
            nm = len(mer_data[k]["m1"]) if mer_data[k] is not None else 0
            print(f"  k={k:+d}  {nm:>5d} mergers")
        except Exception as e:
            print(f"  k={k:+d}  FAILED: {e}")

    if not evo_data:
        print("No evolution data found — nothing to plot.")
        return

    # ── plot ──
    print("\nGenerating figures...")
    plot_evolution(evo_data, mer_data, args.outdir, args.fmt)
    plot_bars(evo_data, mer_data, args.outdir, args.fmt)
    print("Done.")


if __name__ == "__main__":
    main()
