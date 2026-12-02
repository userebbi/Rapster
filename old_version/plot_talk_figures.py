"""
Talk-quality summary figures for the cosmological-coupling globular cluster grid.

    python3 plot_talk_figures.py --summary /path/to/summary.txt --outdir talk_figures

Produces (PNG @300 dpi + vector PDF) in --outdir:
    1_survival_bhdominated_vs_k   two panels: fraction surviving to z=0 and
                                  fraction that become BH-dominated, vs k,
                                  with Wilson score error bars
    2_outcome_composition_vs_k    stacked bars: fate of the clusters at each k
    3_fBH_max_vs_k                peak BH mass fraction of every cluster vs k
    survival_bhdominated_by_k.csv the numbers behind figure 1

Choices (both can be changed from the command line):
  * runs whose log is incomplete (e.g. still running) are dropped;
  * STILLBORN clusters (die before the first timestep, identical at every k,
    a property of the sampled initial conditions and not of k) are excluded
    from the denominators; pass --include-stillborn to keep them.
"""
import argparse
import math
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

K_VALUES = [-3, -2, -1, 0, 1, 2, 3]
K_COLORS = {
    -3: '#40004b',
    -2: '#762a83',
    -1: '#9970ab',
     0: '#000000',
     1: '#5aae61',
     2: '#1b7837',
     3: '#00441b',
}
K_TICKLABELS = ['\u22123', '\u22122', '\u22121', '0', '+1', '+2', '+3']

CAT_COLORS = {
    'SURVIVED':      '#2a6f97',
    'BH_DOMINATED':  '#e76f51',
    'EVAPORATED':    '#8ecae6',
    'GALAXY_CENTER': '#f4a261',
    'DISSOLVED':     '#ced4da',
    'STILLBORN':     '#6c757d',
}
CAT_LABELS = {
    'SURVIVED':      'Survive to z = 0',
    'BH_DOMINATED':  'BH-dominated',
    'EVAPORATED':    'BH subsystem evaporates',
    'GALAXY_CENTER': 'Sink to galactic centre',
    'DISSOLVED':     'Dissolve',
    'STILLBORN':     'Stillborn',
}
CAT_TEXT = {  # label colour inside each stacked segment
    'SURVIVED': 'white', 'BH_DOMINATED': 'white', 'EVAPORATED': '#1d3557',
    'GALAXY_CENTER': '#3d2b1f', 'DISSOLVED': '#343a40', 'STILLBORN': 'white',
}


# ----------------------------------------------------------------------------
def load_summary(path):
    with open(path) as f:
        header_line = f.readline().strip()
    names = header_line.split()
    if names and names[0] == '#':
        names = names[1:]
    return pd.read_csv(path, sep=r'\s+', comment='#', header=None, names=names)


def wilson(x, n, z=1.0):
    """Wilson score interval for a binomial proportion x/n (z=1 -> ~68%)."""
    if n == 0:
        return np.nan, np.nan
    p = x / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def set_style():
    plt.rcParams.update({
        'font.size': 14,
        'axes.linewidth': 1.3,
        'axes.labelsize': 16,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.size': 6, 'ytick.major.size': 6,
        'xtick.major.width': 1.3, 'ytick.major.width': 1.3,
        'xtick.labelsize': 15, 'ytick.labelsize': 14,
        'legend.frameon': False,
        'savefig.facecolor': 'white',
    })


def colour_k_ticks(ax):
    ax.set_xticks(K_VALUES)
    ax.set_xticklabels(K_TICKLABELS)
    for lbl, k in zip(ax.get_xticklabels(), K_VALUES):
        lbl.set_color(K_COLORS[k])
        lbl.set_fontweight('bold')


def save(fig, outdir, name):
    for ext, dpi in (('png', 300), ('pdf', None)):
        path = os.path.join(outdir, f'{name}.{ext}')
        if dpi:
            fig.savefig(path, dpi=dpi, bbox_inches='tight')
        else:
            fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Written: {os.path.join(outdir, name)}.png / .pdf")


# ----------------------------------------------------------------------------
def rate_table(df, cls, z):
    rows = []
    for k in K_VALUES:
        sub = df[df['k_int'] == k]
        n = len(sub)
        x = int((sub['exit_class'] == cls).sum())
        p = x / n if n else np.nan
        lo, hi = wilson(x, n, z)
        rows.append(dict(k=k, n=n, count=x, frac=p, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def draw_rate_panel(ax, tab, title):
    ax.axvline(0, color='#d9d9d9', lw=1.4, ls=(0, (4, 4)), zorder=0)
    ax.plot(tab['k'], tab['frac'] * 100, '-', color='#c7c7c7', lw=2.2, zorder=1)
    for _, r in tab.iterrows():
        c = K_COLORS[int(r['k'])]
        yerr = [[(r['frac'] - r['lo']) * 100], [(r['hi'] - r['frac']) * 100]]
        ax.errorbar(r['k'], r['frac'] * 100, yerr=yerr, fmt='o', ms=13,
                    mfc=c, mec='white', mew=2.0, ecolor=c, elinewidth=2.8,
                    capsize=5.5, capthick=2.8, zorder=3)
    ymax = max(tab['hi'].max() * 100 * 1.22, 5)
    ax.set_ylim(0, ymax)
    ax.set_xlim(-3.5, 3.5)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    colour_k_ticks(ax)
    ax.set_xlabel('Cosmological coupling  $k$')
    ax.set_title(title, loc='left', fontsize=18, fontweight='bold', pad=14)
    ax.grid(axis='y', color='#eeeeee', lw=1.0, zorder=0)
    ax.set_axisbelow(True)
    ax.text(0, 0.985, 'no coupling', transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=11, color='#9a9a9a')


def fig_survival_bhdom(df, outdir, z, footer):
    surv = rate_table(df, 'SURVIVED', z)
    bhd = rate_table(df, 'BH_DOMINATED', z)

    out = surv[['k', 'n', 'count', 'frac', 'lo', 'hi']].add_prefix('surv_')
    out = out.join(bhd[['count', 'frac', 'lo', 'hi']].add_prefix('bhdom_'))
    out.rename(columns={'surv_k': 'k', 'surv_n': 'n'}, inplace=True)
    out.to_csv(os.path.join(outdir, 'survival_bhdominated_by_k.csv'), index=False)
    print(out.to_string(index=False, float_format=lambda v: f'{v:.3f}'))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    draw_rate_panel(axes[0], surv, 'Survive to  z = 0')
    axes[0].set_ylabel('Fraction of clusters')
    draw_rate_panel(axes[1], bhd, 'Become BH-dominated')
    fig.tight_layout(rect=[0, 0.05, 1, 1], w_pad=3)
    fig.text(0.5, 0.005, footer, ha='center', va='bottom', fontsize=11, color='#666666')
    save(fig, outdir, '1_survival_bhdominated_vs_k')


def fig_outcome_stack(df, outdir, include_stillborn, footer):
    cats = ['SURVIVED', 'BH_DOMINATED', 'EVAPORATED', 'GALAXY_CENTER', 'DISSOLVED']
    if include_stillborn:
        cats.append('STILLBORN')
    fig, ax = plt.subplots(figsize=(11, 5.8))
    bottom = np.zeros(len(K_VALUES))
    handles = []
    for cat in cats:
        vals = []
        for k in K_VALUES:
            sub = df[df['k_int'] == k]
            vals.append(100 * (sub['exit_class'] == cat).sum() / max(len(sub), 1))
        vals = np.array(vals)
        bar = ax.bar(K_VALUES, vals, bottom=bottom, width=0.74, color=CAT_COLORS[cat],
                     edgecolor='white', linewidth=1.6, label=CAT_LABELS[cat])
        handles.append(bar)
        for k, v, b in zip(K_VALUES, vals, bottom):
            if v >= 6:
                ax.text(k, b + v / 2, f'{v:.0f}%', ha='center', va='center',
                        fontsize=11.5, fontweight='bold', color=CAT_TEXT[cat])
        bottom += vals
    ax.set_ylim(0, 100)
    ax.set_xlim(-3.6, 3.6)
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    colour_k_ticks(ax)
    ax.set_xlabel('Cosmological coupling  $k$')
    ax.set_ylabel('Fate of the clusters')
    ax.legend(handles[::-1], [CAT_LABELS[c] for c in cats][::-1], loc='center left',
              bbox_to_anchor=(1.02, 0.5), fontsize=13)
    fig.text(0.5, -0.045, footer, ha='center', va='top', fontsize=11, color='#666666')
    save(fig, outdir, '2_outcome_composition_vs_k')


def fig_fbh_strip(df, outdir, footer):
    d = df.dropna(subset=['f_BH_max'])
    rng = np.random.default_rng(3)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.axhspan(0, 0.01, color='#f2c14e', alpha=0.45, zorder=0, lw=0)
    ax.annotate('Milky Way globular clusters today:\n$f_{BH}\\lesssim 1\\%$ (Dickson+ 2024)',
                xy=(-3.42, 0.008), xytext=(-3.42, 0.26), ha='left', va='bottom',
                fontsize=11.5, color='#8a6d1a',
                arrowprops=dict(arrowstyle='-', color='#8a6d1a', lw=1.1,
                                shrinkA=2, shrinkB=0))
    for k in K_VALUES:
        v = d.loc[d['k_int'] == k, 'f_BH_max'].values
        if len(v) == 0:
            continue
        c = K_COLORS[k]
        x = k + rng.uniform(-0.24, 0.24, len(v))
        ax.scatter(x, v, s=34, color=c, alpha=0.5, edgecolors='none', zorder=2)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([k, k], [q1, q3], color=c, lw=7, alpha=0.3, solid_capstyle='round', zorder=3)
        ax.plot(k, med, 'D', ms=11, mfc=c, mec='white', mew=1.8, zorder=4)
    ax.set_ylim(-0.02, 1.03)
    ax.set_xlim(-3.6, 3.6)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    colour_k_ticks(ax)
    ax.set_xlabel('Cosmological coupling  $k$')
    ax.set_ylabel('Peak BH mass fraction  $f_{BH,\\max}$')
    ax.grid(axis='y', color='#eeeeee', lw=1.0, zorder=0)
    ax.set_axisbelow(True)
    fig.text(0.5, -0.045, footer + '   \u00b7   diamond = median, bar = interquartile range',
             ha='center', va='top', fontsize=11, color='#666666')
    save(fig, outdir, '3_fBH_max_vs_k')


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', required=True)
    ap.add_argument('--outdir', default='talk_figures')
    ap.add_argument('--z', type=float, default=1.0,
                    help='Wilson interval width in sigma (1 = 68%%, 1.96 = 95%%)')
    ap.add_argument('--include-stillborn', action='store_true')
    ap.add_argument('--exclude-pre-bh', action='store_true',
                    help='also exclude clusters whose last recorded time is before BH formation at '
                         'every k: the coupling acts only after --tbh-form, so their fate cannot depend '
                         'on k (this includes the stillborn ones)')
    ap.add_argument('--tbh-form', type=float, default=3.5, help='BH formation time [Myr] (constants.tBH_form)')
    ap.add_argument('--allow-partial', action='store_true',
                    help='keep clusters that are missing some k values (default: '
                         'only clusters run at all 7 k, so every k uses the same set)')
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    set_style()

    df = load_summary(args.summary)
    n0 = len(df)
    if 'exit_reason' in df.columns:
        bad = df['exit_reason'].astype(str).str.contains('INCOMPLETE|UNKNOWN')
        df = df[~bad]
    df = df[df['exit_class'] != 'UNKNOWN']
    print(f"Loaded {n0} rows; dropped {n0 - len(df)} incomplete/unknown runs")
    df = df.copy()
    df['k_int'] = df['k_cosmo'].round().astype(int)
    if not args.allow_partial:
        keys = ['Z_grid', 'Mcl_grid', 'r_grid', 'R_grid', 'z_form_grid']
        nk = df.groupby(keys)['k_int'].transform('nunique')
        partial = df[nk < len(K_VALUES)]
        df = df[nk == len(K_VALUES)]
        print(f"Dropped {partial[keys].drop_duplicates().shape[0]} clusters lacking some k "
              f"(timeouts/failures): {len(partial)} rows; "
              f"{df[keys].drop_duplicates().shape[0]} clusters kept, all with 7 k values")
    if not args.include_stillborn:
        nsb = int((df['exit_class'] == 'STILLBORN').sum())
        df = df[df['exit_class'] != 'STILLBORN']
        print(f"Excluded {nsb} STILLBORN rows from the denominators")
    if args.exclude_pre_bh:
        keys = ['Z_grid', 'Mcl_grid', 'r_grid', 'R_grid', 'z_form_grid']
        before = df[keys].drop_duplicates().shape[0]
        df = df[df.groupby(keys)['t_life'].transform('max') >= args.tbh_form]
        print(f"Excluded {before - df[keys].drop_duplicates().shape[0]} further clusters that end before "
              f"BH formation (t < {args.tbh_form} Myr) at every k")
    df = df.copy()
    df['k_int'] = df['k_cosmo'].round().astype(int)

    ns = [int((df['k_int'] == k).sum()) for k in K_VALUES]
    ncl = f"{min(ns)}" if min(ns) == max(ns) else f"{min(ns)}\u2013{max(ns)}"
    base = f"{ncl} clusters per k"
    if not args.allow_partial:
        base += "   \u00b7   only clusters run at all 7 k"
    if args.exclude_pre_bh:
        base += "   \u00b7   clusters ending before BH formation excluded"
    elif not args.include_stillborn:
        base += "   \u00b7   stillborn clusters excluded"
    conf = int(round(100 * math.erf(args.z / math.sqrt(2))))
    footer_err = f"Error bars: {conf}% Wilson interval   \u00b7   " + base

    fig_survival_bhdom(df, args.outdir, args.z, footer_err)
    fig_outcome_stack(df, args.outdir, args.include_stillborn, base)
    if 'f_BH_max' in df.columns:
        fig_fbh_strip(df, args.outdir, base)
    print("\nDone.")


if __name__ == '__main__':
    main()
