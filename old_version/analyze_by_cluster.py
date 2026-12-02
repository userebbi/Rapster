"""
For each physical cluster (fixed Z, Mcl, r, R, z_form), trace how its outcome
and characteristics change as the cosmological coupling k varies.

Usage:
    python3 analyze_by_cluster.py --summary /path/to/summary.txt --outdir analisi_by_cluster
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

K_VALUES = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]

CLASS_ORDER = ['SURVIVED', 'BH_DOMINATED', 'DISSOLVED', 'GALAXY_CENTER', 'EVAPORATED', 'STILLBORN', 'UNKNOWN']
CLASS_COLORS = {
    'SURVIVED': '#2ca02c', 'BH_DOMINATED': '#9467bd', 'DISSOLVED': '#d62728',
    'GALAXY_CENTER': '#ff7f0e', 'EVAPORATED': '#1f77b4', 'STILLBORN': '#7f7f7f',
    'UNKNOWN': '#000000',
}
DEATH_CLASSES = ['DISSOLVED', 'GALAXY_CENTER', 'EVAPORATED', 'STILLBORN']
ALL_CLASSES = ['SURVIVED', 'BH_DOMINATED'] + DEATH_CLASSES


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


# ---------------------------------------------------------------------------
# 1) Focused view: survival vs each physical parameter, few k curves
# ---------------------------------------------------------------------------
def fig_survival_vs_param(df, outdir, param, param_label, n_bins=6, logparam=True,
                           k_subset=(-3.0, 0.0, 1.0, 3.0), target_class='SURVIVED'):
    d = df.copy()
    if logparam:
        d['_p'] = np.log10(d[param].replace(0, np.nan))
    else:
        d['_p'] = d[param]
    edges = np.quantile(d['_p'].dropna(), np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9
    d['_bin'] = pd.cut(d['_p'], bins=edges, include_lowest=True)
    bin_centers = d.groupby('_bin', observed=True)['_p'].mean()
    if logparam:
        bin_centers = 10 ** bin_centers

    fig, ax = plt.subplots(figsize=(9, 6.5))
    colors = {-3.0: '#2166ac', -2.0: '#67a9cf', -1.0: '#92c5de', 0.0: '#888888',
              1.0: '#f4a582', 2.0: '#d6604d', 3.0: '#b2182b'}
    for k in k_subset:
        sub = d[d['k_cosmo'] == k]
        n_per_bin = sub.groupby('_bin', observed=True).size()
        frac = sub.groupby('_bin', observed=True)['exit_class'].apply(
            lambda s: (s == target_class).mean() if len(s) > 0 else np.nan)
        frac = frac.reindex(bin_centers.index)
        n_per_bin = n_per_bin.reindex(bin_centers.index)
        ax.plot(bin_centers.values, frac.values, 'o-', color=colors.get(k, '#333333'),
                lw=2.5, ms=7, label=f"k = {k:+.0f}")
        for x, y, n in zip(bin_centers.values, frac.values, n_per_bin.values):
            if pd.notna(y):
                ax.annotate(f"{int(n)}", (x, y), textcoords="offset points",
                            xytext=(0, 6), ha='center', fontsize=7, color=colors.get(k, '#333333'))

    ax.set_xlabel(param_label, fontsize=12)
    if logparam:
        ax.set_xscale('log')
    ax.set_ylabel(f'fraction of clusters that {target_class.lower()}', fontsize=12)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(f'{target_class} fraction vs {param_label}, by coupling k', fontsize=13)
    ax.legend(fontsize=11, title='coupling')
    ax.grid(alpha=0.3)
    path = os.path.join(outdir, 'figures', f'survival_vs_{param}.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Written: {path}")


# ---------------------------------------------------------------------------
# 2) Per-cluster trajectories (one line per cluster, x=k)
# ---------------------------------------------------------------------------
def fig_trajectories(df, value_col, title, ylabel, outdir, fname, subset_mask=None, logy=False):
    d = df if subset_mask is None else df[subset_mask]
    fig, ax = plt.subplots(figsize=(8, 6))
    n_lines = 0
    for cid, sub in d.groupby('cluster_id'):
        sub = sub.sort_values('k_cosmo')
        if sub['k_cosmo'].nunique() < 2:
            continue
        y = sub[value_col].values
        x = sub['k_cosmo'].values
        valid = ~np.isnan(y)
        if logy:
            valid = valid & (y > 0)
        if valid.sum() < 2:
            continue
        yv, xv = y[valid], x[valid]
        trend = yv[-1] - yv[0]
        color = '#d62728' if trend > 0 else ('#1f77b4' if trend < 0 else '#999999')
        ax.plot(xv, yv, '-o', color=color, alpha=0.35, ms=3, lw=1)
        n_lines += 1

    counts_per_k = {}
    for k in K_VALUES:
        sub_k = d[d['k_cosmo'] == k][value_col]
        n_valid = sub_k.notna().sum()
        if logy:
            n_valid = (sub_k > 0).sum()
        counts_per_k[k] = n_valid

    ax.set_xlabel('cosmological coupling k')
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title}  (n={n_lines} clusters, red=increases w/ k, blue=decreases)")
    if logy:
        ax.set_yscale('log')
    ax.set_xticks(K_VALUES)
    ax.grid(alpha=0.3)

    ymax = ax.get_ylim()[1]
    for k in K_VALUES:
        ax.text(k, ymax, f"n={counts_per_k[k]}", ha='center', va='bottom', fontsize=8, color='#444444')
    ax.set_ylim(top=ymax * 1.08)

    path = os.path.join(outdir, 'figures', fname)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Written: {path}  ({n_lines} cluster trajectories)")
    print(f"  clusters with data per k: {counts_per_k}")


# ---------------------------------------------------------------------------
# 3) Outcome matrix (heatmap), default order and sorted-by-parameter order
# ---------------------------------------------------------------------------
def _class_matrix(df, sort_index=None):
    pivot = df.pivot_table(index='cluster_id', columns='k_cosmo', values='exit_class', aggfunc='first')
    pivot = pivot.reindex(columns=K_VALUES)
    if sort_index is not None:
        pivot = pivot.loc[sort_index]
    class_to_int = {c: i for i, c in enumerate(CLASS_ORDER)}
    conv = lambda v: class_to_int.get(v, len(CLASS_ORDER) - 1) if pd.notna(v) else np.nan
    try:
        mat = pivot.map(conv)
    except AttributeError:
        mat = pivot.applymap(conv)
    return pivot, mat


def fig_outcome_matrix(df, outdir):
    pivot = df.pivot_table(index='cluster_id', columns='k_cosmo', values='exit_class', aggfunc='first')
    pivot = pivot.reindex(columns=K_VALUES)
    sort_key = pivot.get(0.0, pivot.iloc[:, 0])
    sort_index = sort_key.sort_values(key=lambda s: s.astype(str)).index
    pivot, mat = _class_matrix(df, sort_index=sort_index)

    cmap = mcolors.ListedColormap([CLASS_COLORS[c] for c in CLASS_ORDER])
    fig_h = max(4, 0.06 * len(pivot))
    fig, ax = plt.subplots(figsize=(7, fig_h))
    ax.imshow(mat.values, aspect='auto', cmap=cmap, vmin=-0.5, vmax=len(CLASS_ORDER) - 0.5)
    ax.set_xticks(range(len(K_VALUES)))
    ax.set_xticklabels([f"{k:+.0f}" for k in K_VALUES])
    ax.set_xlabel('cosmological coupling k')
    ax.set_ylabel(f'cluster (n={len(pivot)}, sorted by outcome)')
    ax.set_yticks([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c]) for c in CLASS_ORDER]
    ax.legend(handles, CLASS_ORDER, bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    ax.set_title('Outcome per cluster vs k')
    path = os.path.join(outdir, 'figures', 'outcome_matrix.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Written: {path}")


def fig_outcome_matrix_by_param(df, outdir, param='Mcl_grid', param_label='Mcl [Msun]'):
    pvals = df.drop_duplicates('cluster_id').set_index('cluster_id')[param]
    sort_index = pvals.sort_values().index
    pivot, mat = _class_matrix(df, sort_index=sort_index)
    sorted_pvals = pvals.loc[pivot.index].values

    cmap = mcolors.ListedColormap([CLASS_COLORS[c] for c in CLASS_ORDER])
    fig_h = max(4, 0.06 * len(pivot))
    fig, ax = plt.subplots(figsize=(7.5, fig_h))
    ax.imshow(mat.values, aspect='auto', cmap=cmap, vmin=-0.5, vmax=len(CLASS_ORDER) - 0.5)
    ax.set_xticks(range(len(K_VALUES)))
    ax.set_xticklabels([f"{k:+.0f}" for k in K_VALUES])
    ax.set_xlabel('cosmological coupling k')
    n_ticks = min(10, len(pivot))
    tick_idx = np.linspace(0, len(pivot) - 1, n_ticks).astype(int)
    ax.set_yticks(tick_idx)
    ax.set_yticklabels([f"{sorted_pvals[i]:.2e}" for i in tick_idx], fontsize=8)
    ax.set_ylabel(f'{param_label} (increasing \u2193, n={len(pivot)})')
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c]) for c in CLASS_ORDER]
    ax.legend(handles, CLASS_ORDER, bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    ax.set_title(f'Outcome vs k, clusters sorted by {param_label}')
    path = os.path.join(outdir, 'figures', f'outcome_matrix_by_{param}.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Written: {path}")


# ---------------------------------------------------------------------------
# 4) Threshold curve (binned, all 7 k) and clean unbinned curve
# ---------------------------------------------------------------------------
def fig_threshold_curve(df, outdir, param='Mcl_grid', param_label='Mcl [Msun]',
                         target_class='SURVIVED', n_bins=8, logparam=True):
    d = df.copy()
    if logparam:
        d['_p'] = np.log10(d[param].replace(0, np.nan))
    else:
        d['_p'] = d[param]
    edges = np.quantile(d['_p'].dropna(), np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9
    d['_bin'] = pd.cut(d['_p'], bins=edges, include_lowest=True)
    bin_centers = d.groupby('_bin', observed=True)['_p'].mean()
    if logparam:
        bin_centers = 10 ** bin_centers

    fig, ax = plt.subplots(figsize=(8, 5.5))
    cmap = plt.cm.coolwarm
    for i, k in enumerate(K_VALUES):
        sub = d[d['k_cosmo'] == k]
        frac = sub.groupby('_bin', observed=True)['exit_class'].apply(
            lambda s: (s == target_class).mean() if len(s) > 0 else np.nan)
        frac = frac.reindex(bin_centers.index)
        color = cmap(i / (len(K_VALUES) - 1))
        ax.plot(bin_centers.values, frac.values, 'o-', color=color, label=f"k={k:+.0f}")

    ax.set_xlabel(param_label)
    if logparam:
        ax.set_xscale('log')
    ax.set_ylabel(f'fraction reaching {target_class}')
    ax.set_title(f'{target_class} fraction vs {param_label}, by k')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    ax.grid(alpha=0.3)
    path = os.path.join(outdir, 'figures', f'threshold_{target_class}_vs_{param}.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Written: {path}")


def fig_survival_vs_k_clean(df, outdir, target_class='SURVIVED'):
    frac = df.groupby('k_cosmo')['exit_class'].apply(lambda s: (s == target_class).mean())
    n = df.groupby('k_cosmo')['exit_class'].apply(lambda s: (s == target_class).sum())
    frac = frac.reindex(K_VALUES)
    n = n.reindex(K_VALUES)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(K_VALUES, frac.values, 'o-', color=CLASS_COLORS.get(target_class, '#2ca02c'), lw=2)
    for k, f, ni in zip(K_VALUES, frac.values, n.values):
        ax.annotate(f"n={int(ni)}", (k, f), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8)
    ax.set_xlabel('cosmological coupling k')
    ax.set_ylabel(f'fraction reaching {target_class}')
    ax.set_title(f'{target_class} fraction vs k (all {df["cluster_id"].nunique()} clusters, fixed set)')
    ax.set_xticks(K_VALUES)
    ax.grid(alpha=0.3)
    path = os.path.join(outdir, 'figures', f'{target_class}_fraction_vs_k_clean.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Written: {path}")


# ---------------------------------------------------------------------------
# 5) Bin population diagnostic (composition of outcomes per bin, vs k)
# ---------------------------------------------------------------------------
def fig_bin_population_vs_k(df, outdir, param='Mcl_grid', param_label='Mcl [Msun]', n_bins=8, logparam=True):
    d = df.copy()
    if logparam:
        d['_p'] = np.log10(d[param].replace(0, np.nan))
    else:
        d['_p'] = d[param]
    edges = np.quantile(d['_p'].dropna(), np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-9
    d['_bin'] = pd.cut(d['_p'], bins=edges, include_lowest=True)

    fig, axes = plt.subplots(1, n_bins, figsize=(3 * n_bins, 4), sharey=True)
    if n_bins == 1:
        axes = [axes]
    bins_sorted = sorted(d['_bin'].dropna().unique())
    for ax, b in zip(axes, bins_sorted):
        sub = d[d['_bin'] == b]
        bottom = np.zeros(len(K_VALUES))
        for cls in ALL_CLASSES:
            counts = [((sub[sub['k_cosmo'] == k]['exit_class']) == cls).sum() for k in K_VALUES]
            ax.bar([f"{k:+.0f}" for k in K_VALUES], counts, bottom=bottom, color=CLASS_COLORS[cls], width=0.8)
            bottom += np.array(counts)
        lo, hi = sub[param].min(), sub[param].max()
        ax.set_title(f"{lo:.1e}-{hi:.1e}", fontsize=8)
        ax.tick_params(axis='x', labelsize=7)
    axes[0].set_ylabel('N clusters')
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c]) for c in ALL_CLASSES]
    fig.legend(handles, ALL_CLASSES, bbox_to_anchor=(1.0, 0.9), loc='upper left', fontsize=8)
    fig.suptitle(f'Outcome composition per {param_label} bin, vs k')
    path = os.path.join(outdir, 'figures', f'bin_population_vs_k_{param}.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Written: {path}")


# ---------------------------------------------------------------------------
# 6) Individual clusters small-multiples panel (exact per-cluster sequence)
# ---------------------------------------------------------------------------
def fig_individual_clusters_panel(df, outdir, n_show=20, sort_by='Mcl_grid'):
    clusters = df.drop_duplicates('cluster_id').sort_values(sort_by).reset_index(drop=True)
    if len(clusters) > n_show:
        idx = np.linspace(0, len(clusters) - 1, n_show).astype(int)
        picked = clusters.iloc[idx]['cluster_id'].values
    else:
        picked = clusters['cluster_id'].values

    ncols = 5
    nrows = int(np.ceil(len(picked) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows), squeeze=False)
    MIN_VISIBLE = 0.04

    for i, cid in enumerate(picked):
        ax = axes[i // ncols][i % ncols]
        sub = df[df['cluster_id'] == cid].set_index('k_cosmo').reindex(K_VALUES)
        raw_heights = sub['f_BH_max'].values if 'f_BH_max' in sub.columns else np.full(len(K_VALUES), np.nan)
        classes = sub['exit_class'].values

        for j, k in enumerate(K_VALUES):
            cls = classes[j]
            val = raw_heights[j]
            if pd.isna(cls):
                ax.plot(j, 0.02, marker='x', color='black', ms=6)
                continue
            color = CLASS_COLORS.get(cls, '#000000')
            if pd.isna(val) or val <= 0:
                ax.bar(j, MIN_VISIBLE * 0.5, color=color, width=0.8)
            else:
                h = max(val, MIN_VISIBLE) if val < MIN_VISIBLE else val
                ax.bar(j, h, color=color, width=0.8)
                if val < MIN_VISIBLE:
                    ax.annotate(f"{val:.3f}", (j, h), textcoords="offset points",
                                xytext=(0, 2), ha='center', fontsize=6, rotation=90)

        ax.set_xticks(range(len(K_VALUES)))
        ax.set_xticklabels([f"{k:+.0f}" for k in K_VALUES])
        Mcl = clusters.loc[clusters['cluster_id'] == cid, 'Mcl_grid'].values[0]
        r = clusters.loc[clusters['cluster_id'] == cid, 'r_grid'].values[0]
        R = clusters.loc[clusters['cluster_id'] == cid, 'R_grid'].values[0]
        ax.set_title(f"Mcl={Mcl:.1e} r={r:.2g} R={R:.2g}", fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.tick_params(axis='both', labelsize=7)

    for j in range(len(picked), nrows * ncols):
        axes[j // ncols][j % ncols].axis('off')

    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c]) for c in ALL_CLASSES]
    handles.append(plt.Line2D([0], [0], marker='x', color='black', lw=0, ms=6, label='no data'))
    labels = ALL_CLASSES + ['no data']
    fig.legend(handles, labels, bbox_to_anchor=(1.0, 0.95), loc='upper left', fontsize=9)
    fig.suptitle(f'Individual clusters (fixed Z, Mcl, r, R, z_form): outcome and f_BH_max vs k\n'
                 f'bar color = exit_class, bar height = f_BH_max (floor at {MIN_VISIBLE} so tiny '
                 f'values stay visible; true value annotated when floored)  '
                 f'(n={len(picked)} clusters shown, sampled by {sort_by})', fontsize=10)
    path = os.path.join(outdir, 'figures', 'individual_clusters_vs_k.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Written: {path}  ({len(picked)} individual clusters)")


# ---------------------------------------------------------------------------
# 7) Scatter colored by k (JWST-Fig6-style)
# ---------------------------------------------------------------------------
def fig_scatter_colored_by_k(df, outdir, x_col='Mcl_grid', x_label='Mcl [Msun]',
                              y_col='f_BH_max', y_label='f_BH_max', logx=True):
    d = df.dropna(subset=[x_col, y_col, 'k_cosmo'])
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sc = ax.scatter(d[x_col], d[y_col], c=d['k_cosmo'], cmap='coolwarm',
                     vmin=-3, vmax=3, s=25, alpha=0.75, edgecolors='none')
    if logx:
        ax.set_xscale('log')
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(f'{y_label} vs {x_label}, colored by k  (n={len(d)} points)')
    ax.grid(alpha=0.3)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label('cosmological coupling k')
    path = os.path.join(outdir, 'figures', f'scatter_{y_col}_vs_{x_col}_by_k.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Written: {path}")


# ---------------------------------------------------------------------------
# 8) Wide table for manual inspection
# ---------------------------------------------------------------------------
def table_per_cluster_wide(df, outdir):
    metrics = ['exit_class', 'f_BH_max', 't_life']
    metrics = [m for m in metrics if m in df.columns]
    wide = None
    for m in metrics:
        piv = df.pivot_table(index='cluster_id', columns='k_cosmo', values=m, aggfunc='first')
        piv = piv.reindex(columns=K_VALUES)
        piv.columns = [f"{m}_k{k:+.1f}" for k in K_VALUES]
        wide = piv if wide is None else wide.join(piv)
    id_cols = df.drop_duplicates('cluster_id').set_index('cluster_id')[
        ['Z_grid', 'Mcl_grid', 'r_grid', 'R_grid', 'z_form_grid']]
    out = id_cols.join(wide)
    path = os.path.join(outdir, 'tables', 'per_cluster_wide.csv')
    out.to_csv(path)
    print(f"Written: {path}  ({len(out)} clusters)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', type=str, required=True)
    ap.add_argument('--outdir', type=str, default='analisi_by_cluster')
    args = ap.parse_args()

    os.makedirs(os.path.join(args.outdir, 'tables'), exist_ok=True)
    os.makedirs(os.path.join(args.outdir, 'figures'), exist_ok=True)

    df = load_summary(args.summary)
    df['cluster_id'] = cluster_id(df)
    n_clusters = df['cluster_id'].nunique()
    print(f"Loaded {len(df)} rows, {n_clusters} distinct physical clusters, "
          f"{df.groupby('cluster_id').size().mean():.1f} k-values/cluster on average")

    has_exit = 'exit_class' in df.columns
    has_fbh = 'f_BH_max' in df.columns

    # --- 1) the main requested view: survival vs each physical parameter ---
    if has_exit:
        fig_survival_vs_param(df, args.outdir, 'Mcl_grid', 'Mcl [Msun]')
        fig_survival_vs_param(df, args.outdir, 'r_grid', 'r [pc]')
        fig_survival_vs_param(df, args.outdir, 'R_grid', 'R_gal [pc]')
        fig_survival_vs_param(df, args.outdir, 'Z_grid', 'metallicity Z')

    # --- 2) per-cluster trajectories ---
    if has_fbh:
        fig_trajectories(df, 'f_BH_max', 'Peak BH mass fraction vs k (per cluster)',
                          'f_BH_max', args.outdir, 'trajectories_fBH_max.png')
    if 't_life' in df.columns and has_exit:
        mask = df['exit_class'].isin(DEATH_CLASSES)
        fig_trajectories(df, 't_life', 'Lifetime vs k (per cluster, dead only)',
                          't_life [Myr]', args.outdir, 'trajectories_t_life.png', subset_mask=mask)
    if 'N_BH_final' in df.columns and has_exit:
        mask = df['exit_class'] == 'SURVIVED'
        fig_trajectories(df, 'N_BH_final', 'Surviving BH count vs k (per cluster, survivors only)',
                          'N_BH_final', args.outdir, 'trajectories_N_BH_final.png',
                          subset_mask=mask, logy=True)

    # --- 3) outcome matrices, threshold curves, diagnostics ---
    if has_exit:
        fig_outcome_matrix(df, args.outdir)
        fig_outcome_matrix_by_param(df, args.outdir, param='Mcl_grid', param_label='Mcl [Msun]')
        fig_threshold_curve(df, args.outdir, param='Mcl_grid', param_label='Mcl [Msun]',
                             target_class='SURVIVED')
        fig_survival_vs_k_clean(df, args.outdir, target_class='SURVIVED')
        fig_bin_population_vs_k(df, args.outdir, param='Mcl_grid', param_label='Mcl [Msun]')
        fig_individual_clusters_panel(df, args.outdir, n_show=20, sort_by='Mcl_grid')

    # --- 4) scatter colored by k ---
    if has_fbh:
        fig_scatter_colored_by_k(df, args.outdir, x_col='Mcl_grid', x_label='Mcl [Msun]',
                                  y_col='f_BH_max', y_label='f_BH_max')

    table_per_cluster_wide(df, args.outdir)

    print("\nDone.")


if __name__ == '__main__':
    main()