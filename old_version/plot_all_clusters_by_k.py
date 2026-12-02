"""
Figure 8 for the whole sample: lifetime, final mean BH mass and total mergers of EVERY cluster, by k.

    python3 plot_all_clusters_by_k.py [--summary S] [--outdir O] [--with-max-mass] [--include-pre-bh]

One dot per cluster (jittered), diamond = median, bar = 16-84% range, hollow circle = arithmetic mean
(for quantities spanning orders of magnitude the mean and the median can differ a lot).

Definitions (all read from the summary, no catalogue needed):
  Time until the run ends  t_life: death, BH-dominated stop, or z = 0 for the survivors
  Final mean BH mass       mBH_avg_final, at the last recorded step, over runs that still have BHs (> 0)
  Total mergers            N_me, cumulative at the last recorded step (runs with none are not shown on the log axis)
  Final maximum BH mass    mBH_max_final (only with --with-max-mass)

Sample: as the other figures: only clusters run at all 7 k, not stillborn and, unless --include-pre-bh,
only clusters that live past BH formation (the others cannot depend on k).
Output: 13_all_clusters_by_k (PNG 300 dpi + PDF) and all_clusters_by_k.csv, and
        14_means_by_k: the same quantities as bars in the style of figure 8, mean over the clusters only
        (add --sem to draw the standard error of the mean), with means_by_k.csv.
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

K_VALUES = [-3, -2, -1, 0, 1, 2, 3]
K_COLORS = {-3: '#40004b', -2: '#762a83', -1: '#9970ab', 0: '#000000',
            1: '#5aae61', 2: '#1b7837', 3: '#00441b'}
K_LABELS = ['\u22123', '\u22122', '\u22121', '0', '+1', '+2', '+3']
KEYCOLS = ['Z_grid', 'Mcl_grid', 'r_grid', 'R_grid', 'z_form_grid']


def load_summary(path):
    with open(path) as f:
        h = f.readline().split()
    names = h[1:] if h and h[0] == '#' else h
    return pd.read_csv(path, sep=r'\s+', skiprows=1, header=None, names=names)


def fig_means(df, args, ncl):
    """Figure 8 style: one bar per k, height = mean over the clusters."""
    quantities = [('Lifetime  [Gyr]', 't_life_gyr', False),
                  ('Final mean BH mass  [M$_\\odot$]', 'mBH_avg_final', True),
                  ('Total mergers per cluster', 'N_me', False)]
    if args.with_max_mass:
        quantities.insert(2, ('Final maximum BH mass  [M$_\\odot$]', 'mBH_max_final', True))
    quantities = [q for q in quantities if q[1] in df.columns]
    fig, axes = plt.subplots(1, len(quantities), figsize=(4.25 * len(quantities), 4.6), squeeze=False)
    rows, nrange = [], []
    for ax, (lab, col, pos_only) in zip(axes[0], quantities):
        d = df[df[col] > 0] if pos_only else df
        means, sems, ns = [], [], []
        for k in K_VALUES:
            v = d.loc[d['k_int'] == k, col].to_numpy(float)
            means.append(v.mean() if len(v) else np.nan)
            sems.append(v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
            ns.append(len(v))
            rows.append(dict(property=col, k=k, n=len(v), mean=means[-1], sem=sems[-1]))
        if pos_only:
            nrange.append((min(ns), max(ns)))
        ax.bar(K_VALUES, means, width=0.72, color=[K_COLORS[k] for k in K_VALUES], edgecolor='white',
               linewidth=1.4, zorder=3)
        top = np.nanmax(np.array(means) + (np.array(sems) if args.sem else 0))
        if args.sem:
            ax.errorbar(K_VALUES, means, yerr=sems, fmt='none', ecolor='#333333', elinewidth=1.4, capsize=4, zorder=4)
        ax.set_ylim(0, top * 1.12)
        ax.set_xticks(K_VALUES); ax.set_xticklabels(K_LABELS)
        for t, k in zip(ax.get_xticklabels(), K_VALUES):
            t.set_color(K_COLORS[k]); t.set_fontweight('bold')
        ax.set_xlabel('Cosmological coupling  $k$'); ax.set_ylabel(lab)
        ax.grid(axis='y', color='#eeeeee', lw=1); ax.set_axisbelow(True)
    what = f"all {ncl} clusters" if args.include_pre_bh else f"the {ncl} clusters in which k can act"
    fig.suptitle(f"Mean over {what}", fontsize=13, y=1.03)
    note = "mean BH mass over the runs that still have BHs" + (
        f" (n = {min(a for a, _ in nrange)}\u2013{max(b for _, b in nrange)} per k)" if nrange else "")
    fig.tight_layout()
    fig.text(0.5, -0.04, note + ("   \u00b7   bars: standard error of the mean" if args.sem else ""),
             ha='center', va='top', fontsize=10.5, color='#666666')
    for ext, dpi in (('png', 300), ('pdf', None)):
        fig.savefig(os.path.join(args.outdir, f'14_means_by_k.{ext}'), bbox_inches='tight', **({'dpi': dpi} if dpi else {}))
    print(f"Written: {os.path.join(args.outdir, '14_means_by_k')}.png / .pdf")
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(args.outdir, 'means_by_k.csv'), index=False)
    print("\nmean over clusters:")
    print(t.pivot(index='property', columns='k', values='mean').to_string(float_format=lambda v: f'{v:.3g}'))


def main():
    R = '/mnt/nfs/DataStudents/ilaria.usai/Rapster270'
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', default=f'{R}/summary_smafix_all.txt')
    ap.add_argument('--outdir', default=f'{R}/all_clusters')
    ap.add_argument('--with-max-mass', action='store_true')
    ap.add_argument('--include-pre-bh', action='store_true',
                    help='keep clusters that end before BH formation at every k')
    ap.add_argument('--tbh-form', type=float, default=3.5)
    ap.add_argument('--sem', action='store_true', help='error bars (standard error of the mean) on figure 14')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    plt.rcParams.update({'font.size': 13, 'axes.linewidth': 1.3, 'axes.labelsize': 14,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'xtick.direction': 'out', 'ytick.direction': 'out', 'savefig.facecolor': 'white'})

    df = load_summary(args.summary)
    df = df[~df['exit_reason'].astype(str).str.contains('INCOMPLETE|UNKNOWN')].copy()
    df['k_int'] = df['k_cosmo'].round().astype(int)
    df = df[df.groupby(KEYCOLS)['k_int'].transform('nunique') == 7]
    df = df[df['exit_class'] != 'STILLBORN']
    if not args.include_pre_bh:
        df = df[df.groupby(KEYCOLS)['t_life'].transform('max') >= args.tbh_form]
    df['t_life_gyr'] = df['t_life'] / 1000.0
    ncl = df[KEYCOLS].drop_duplicates().shape[0]
    print(f"{ncl} clusters, {len(df)} runs")

    panels = [('t_life_gyr', 'Time until the run ends  [Gyr]', False),
              ('mBH_avg_final', 'Final mean BH mass  [M$_\\odot$]', True),
              ('N_me', 'Total mergers per cluster', False)]
    if args.with_max_mass:
        panels.insert(2, ('mBH_max_final', 'Final maximum BH mass  [M$_\\odot$]', True))
    panels = [p for p in panels if p[0] in df.columns or print(f"missing column {p[0]}, panel skipped")]

    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 5.0), squeeze=False)
    rng = np.random.default_rng(4)
    rows = []
    for ax, (col, lab, needs_bh) in zip(axes[0], panels):
        d = df.copy()
        if col in ('mBH_avg_final', 'mBH_max_final'):
            d = d[d[col] > 0]
        d = d[d[col] > 0]                       # log axis
        for k in K_VALUES:
            v = d.loc[d['k_int'] == k, col].to_numpy(float)
            if len(v) == 0:
                continue
            c = K_COLORS[k]
            ax.scatter(k + rng.uniform(-0.25, 0.25, len(v)), v, s=22, color=c, alpha=0.45, edgecolors='none', zorder=2)
            q1, med, q3 = np.percentile(v, [16, 50, 84])
            ax.plot([k, k], [q1, q3], color=c, lw=6, alpha=0.3, solid_capstyle='round', zorder=3)
            ax.plot(k, med, 'D', ms=9, mfc=c, mec='white', mew=1.5, zorder=4)
            ax.plot(k, v.mean(), 'o', ms=8, mfc='white', mec=c, mew=2.0, zorder=5)
            rows.append(dict(property=col, k=k, n=len(v), median=med, p16=q1, p84=q3, mean=v.mean()))
        ax.set_yscale('log')
        ax.set_xticks(K_VALUES); ax.set_xticklabels(K_LABELS)
        for t, k in zip(ax.get_xticklabels(), K_VALUES):
            t.set_color(K_COLORS[k]); t.set_fontweight('bold')
        ax.set_xlim(-3.6, 3.6)
        ax.set_xlabel('Cosmological coupling  $k$'); ax.set_ylabel(lab)
        ax.grid(axis='y', color='#eeeeee', lw=1); ax.set_axisbelow(True)
        for k in K_VALUES:
            ax.text(k, 1.0, f"n={int((d['k_int'] == k).sum())}", transform=ax.get_xaxis_transform(),
                    ha='center', va='bottom', fontsize=8.5, color='#999999')
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.text(0.5, 0.0, f"{ncl} clusters" + ("" if args.include_pre_bh else " that live past BH formation")
             + "   \u00b7   diamond = median, bar = 16\u201384% range, hollow circle = mean   \u00b7   "
             "n = runs shown (positive values only)", ha='center', va='bottom', fontsize=10.5, color='#666666')
    for ext, dpi in (('png', 300), ('pdf', None)):
        fig.savefig(os.path.join(args.outdir, f'13_all_clusters_by_k.{ext}'), bbox_inches='tight', **({'dpi': dpi} if dpi else {}))
    print(f"Written: {os.path.join(args.outdir, '13_all_clusters_by_k')}.png / .pdf")
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(args.outdir, 'all_clusters_by_k.csv'), index=False)
    fig_means(df, args, ncl)
    for col, _, _ in panels:
        print(f"\n{col}:")
        print(t[t['property'] == col].drop(columns='property').to_string(index=False, float_format=lambda v: f'{v:.3g}'))


if __name__ == '__main__':
    main()
