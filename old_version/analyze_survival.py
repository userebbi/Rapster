"""
Analyze cluster survival / lifetime / characteristics as a function of the
cosmological coupling index k, from a make_summary.py output.

Usage:
    python3 analyze_survival.py --summary /path/to/output_grid/summary.txt --outdir analisi_fBH099

Produces, in --outdir:
    tables/outcomes_by_k.csv          exit_class counts and fractions per k
    tables/lifetime_by_k.csv          t_life / z_death stats per k (DEAD + STILLBORN, excl. BH_DOMINATED)
    tables/survivors_by_k.csv         final-state stats per k for SURVIVED clusters
    figures/survival_fraction_vs_k.png
    figures/lifetime_vs_k.png          (t_life and z_death side by side)
    figures/outcomes_stacked_vs_k.png
    figures/survivor_characteristics_vs_k.png

Notes on categories (see make_summary.py):
    SURVIVED      - reached z=0 today
    BH_DOMINATED  - hit the fBH_max ceiling (model-validity limit, not a death)
    DISSOLVED / GALAXY_CENTER / EVAPORATED - dynamical death, t_life is meaningful
    STILLBORN     - died before completing a single timestep (t_life = 0)

BH_DOMINATED clusters are excluded from lifetime statistics (they did not die;
the simulation stopped because it left the model's regime of validity), and
are reported as their own category everywhere else, as requested.
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

K_VALUES = [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
DEATH_CLASSES = ['DISSOLVED', 'GALAXY_CENTER', 'EVAPORATED', 'STILLBORN']
ALL_CLASSES = ['SURVIVED', 'BH_DOMINATED'] + DEATH_CLASSES

COLORS = {
    'SURVIVED': '#2ca02c',
    'BH_DOMINATED': '#9467bd',
    'DISSOLVED': '#d62728',
    'GALAXY_CENTER': '#ff7f0e',
    'EVAPORATED': '#1f77b4',
    'STILLBORN': '#7f7f7f',
}


def load_summary(path):
    with open(path) as f:
        header_line = f.readline().strip()
    # header looks like "# ID k_cosmo Z_grid ..."; the '#' is a stray token
    # that must NOT be counted as a column, since data rows don't have it.
    names = header_line.split()
    if names and names[0] == '#':
        names = names[1:]
    df = pd.read_csv(path, sep=r'\s+', comment='#', header=None, names=names)
    return df


def k_label(k):
    return f"{k:+.1f}"


def table_outcomes_by_k(df, outdir):
    rows = []
    for k in K_VALUES:
        sub = df[df['k_cosmo'] == k]
        n_total = len(sub)
        row = {'k': k, 'N_total': n_total}
        for cls in ALL_CLASSES:
            n = int((sub['exit_class'] == cls).sum())
            row[f'N_{cls}'] = n
            row[f'frac_{cls}'] = n / n_total if n_total > 0 else float('nan')
        rows.append(row)
    out = pd.DataFrame(rows)
    path = os.path.join(outdir, 'tables', 'outcomes_by_k.csv')
    out.to_csv(path, index=False)
    print(f"Written: {path}")
    return out


def table_lifetime_by_k(df, outdir):
    """Lifetime (t_life) and death redshift (z_death) stats per k,
    for clusters that actually died (DEATH_CLASSES), excluding BH_DOMINATED
    and SURVIVED."""
    dead = df[df['exit_class'].isin(DEATH_CLASSES)]
    cols = ['t_life_median', 't_life_q1', 't_life_q3', 't_life_mean']
    rows = []
    for k in K_VALUES:
        sub = dead[dead['k_cosmo'] == k]
        row = {'k': k, 'N': len(sub)}
        if len(sub) == 0:
            row.update({c: float('nan') for c in cols})
        else:
            t = sub['t_life'].dropna()
            row.update({
                't_life_median': t.median(), 't_life_q1': t.quantile(0.25),
                't_life_q3': t.quantile(0.75), 't_life_mean': t.mean(),
            })
        rows.append(row)
    out = pd.DataFrame(rows)
    path = os.path.join(outdir, 'tables', 'lifetime_by_k.csv')
    out.to_csv(path, index=False)
    print(f"Written: {path}")
    return out


def table_survivors_by_k(df, outdir):
    surv = df[df['exit_class'] == 'SURVIVED']
    cols = ['Mcl_final_median', 'N_BH_final_median', 'f_BH_final_median',
            'f_BH_max_median', 'mBH_max_final_median']
    rows = []
    for k in K_VALUES:
        sub = surv[surv['k_cosmo'] == k]
        row = {'k': k, 'N': len(sub)}
        if len(sub) == 0:
            row.update({c: float('nan') for c in cols})
        else:
            row.update({
                'Mcl_final_median': sub['Mcl_final'].median(),
                'N_BH_final_median': sub['N_BH_final'].median(),
                'f_BH_final_median': sub['f_BH_final'].median(),
                'f_BH_max_median': sub['f_BH_max'].median(),
                'mBH_max_final_median': sub['mBH_max_final'].median(),
            })
        rows.append(row)
    out = pd.DataFrame(rows)
    path = os.path.join(outdir, 'tables', 'survivors_by_k.csv')
    out.to_csv(path, index=False)
    print(f"Written: {path}")
    return out


def fig_survival_fraction(outcomes, outdir):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(outcomes['k'], outcomes['frac_SURVIVED'], 'o-', color=COLORS['SURVIVED'], lw=2, label='Survived to z=0')
    ax.plot(outcomes['k'], outcomes['frac_BH_DOMINATED'], 's--', color=COLORS['BH_DOMINATED'], lw=1.5, label='BH-dominated (fBH_max)')
    ax.set_xlabel('cosmological coupling k')
    ax.set_ylabel('fraction of clusters')
    ax.set_title('Survival fraction vs coupling k')
    ax.legend()
    ax.grid(alpha=0.3)
    path = os.path.join(outdir, 'figures', 'survival_fraction_vs_k.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Written: {path}")


def fig_lifetime_vs_k(df, outdir):
    dead = df[df['exit_class'].isin(DEATH_CLASSES)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    data_t = [dead[dead['k_cosmo'] == k]['t_life'].dropna().values for k in K_VALUES]
    axes[0].boxplot(data_t, positions=K_VALUES, widths=0.4, showfliers=False)
    axes[0].set_xlabel('cosmological coupling k')
    axes[0].set_ylabel('lifetime t_life [Myr]')
    axes[0].set_title('Cluster lifetime vs k (dead clusters only)')
    axes[0].grid(alpha=0.3)

    zcol = 'z_death' if 'z_death' in dead.columns else 'z_final'
    data_z = [dead[dead['k_cosmo'] == k][zcol].dropna().values for k in K_VALUES]
    axes[1].boxplot(data_z, positions=K_VALUES, widths=0.4, showfliers=False)
    axes[1].set_xlabel('cosmological coupling k')
    axes[1].set_ylabel('redshift at death')
    axes[1].set_title('Death redshift vs k (dead clusters only)')
    axes[1].grid(alpha=0.3)

    path = os.path.join(outdir, 'figures', 'lifetime_vs_k.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Written: {path}")


def fig_outcomes_stacked(outcomes, outdir):
    fig, ax = plt.subplots(figsize=(7, 5))
    bottom = np.zeros(len(K_VALUES))
    ks = outcomes['k'].values
    for cls in ALL_CLASSES:
        vals = outcomes[f'N_{cls}'].values
        ax.bar([k_label(k) for k in ks], vals, bottom=bottom, label=cls, color=COLORS[cls])
        bottom += vals
    ax.set_xlabel('cosmological coupling k')
    ax.set_ylabel('number of clusters (out of 70)')
    ax.set_title('Outcome mix vs coupling k')
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    path = os.path.join(outdir, 'figures', 'outcomes_stacked_vs_k.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Written: {path}")


def fig_survivor_characteristics(survivors, outdir):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    axes[0].plot(survivors['k'], survivors['Mcl_final_median'], 'o-', color=COLORS['SURVIVED'])
    axes[0].set_xlabel('k'); axes[0].set_ylabel('median Mcl_final [Msun]')
    axes[0].set_title('Surviving cluster mass vs k')
    axes[0].grid(alpha=0.3)

    axes[1].plot(survivors['k'], survivors['N_BH_final_median'], 'o-', color='#1f77b4')
    axes[1].set_xlabel('k'); axes[1].set_ylabel('median N_BH_final')
    axes[1].set_title('Surviving BH number vs k')
    axes[1].grid(alpha=0.3)

    axes[2].plot(survivors['k'], survivors['f_BH_final_median'], 'o-', color='#9467bd', label='f_BH final')
    axes[2].plot(survivors['k'], survivors['f_BH_max_median'], 's--', color='#e377c2', label='f_BH peak')
    axes[2].set_xlabel('k'); axes[2].set_ylabel('BH mass fraction')
    axes[2].set_title('Surviving cluster BH fraction vs k')
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    path = os.path.join(outdir, 'figures', 'survivor_characteristics_vs_k.png')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Written: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', type=str, required=True, help='path to summary.txt')
    ap.add_argument('--outdir', type=str, default='analisi_survival', help='output directory')
    args = ap.parse_args()

    os.makedirs(os.path.join(args.outdir, 'tables'), exist_ok=True)
    os.makedirs(os.path.join(args.outdir, 'figures'), exist_ok=True)

    df = load_summary(args.summary)
    print(f"Loaded {len(df)} rows from {args.summary}")
    print("exit_class counts:")
    print(df['exit_class'].value_counts())

    outcomes = table_outcomes_by_k(df, args.outdir)
    lifetime = table_lifetime_by_k(df, args.outdir)
    survivors = table_survivors_by_k(df, args.outdir)

    fig_survival_fraction(outcomes, args.outdir)
    fig_lifetime_vs_k(df, args.outdir)
    fig_outcomes_stacked(outcomes, args.outdir)
    fig_survivor_characteristics(survivors, args.outdir)

    print("\nDone. Tables in", os.path.join(args.outdir, 'tables'))
    print("Figures in", os.path.join(args.outdir, 'figures'))


if __name__ == '__main__':
    main()
