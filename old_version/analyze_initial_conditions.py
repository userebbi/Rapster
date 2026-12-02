"""
Initial conditions of the clusters, split by what happens to them:
  stillborn                  zero evolution rows (die inside the first timestep) at every k
  dies before BH formation   last recorded time < tBH_form at every k (k cannot act)
  lives past BH formation    everything else: the coupling can act

    python3 analyze_initial_conditions.py [--summary S] [--outdir O]

Figures (PNG 300 dpi + PDF), table and printout:
  9_death_map_Mcl_R           left: R vs Mcl with the dynamical-friction timescales t_df = dt_min and
                              t_df = tBH_form; right: r_h / r_Jacobi vs Mcl (tidal filling)
  10_initial_conditions_ecdf  empirical distribution of each initial parameter per group
  clusters_by_fate.csv        one row per cluster with its group and derived quantities

Derived quantities use the formulas of cluster_evolution.py:
  t_df = 0.45e3 (R/1e3)^2 v_gal / (Mcl/1e5) / 2          [Myr]
  r_J  = (G Mcl R^2 / (3 v_gal^2))^(1/3),  G = 1/232      [pc]
v_gal = 220 km/s is assumed (the grid does not store it); change with --v-gal.
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

G_NEWTON = 1.0 / 232.0
KEYCOLS = ['Z_grid', 'Mcl_grid', 'r_grid', 'R_grid', 'z_form_grid']
GROUPS = ['stillborn', 'dies before BH formation', 'lives past BH formation']
GCOL = {GROUPS[0]: '#6c757d', GROUPS[1]: '#e76f51', GROUPS[2]: '#2a6f97'}
PARAMS = [('Mcl_grid', 'Initial mass  [M$_\\odot$]', True),
          ('r_grid', 'Half-mass radius  $r_h$  [pc]', True),
          ('R_grid', 'Galactocentric radius  $R$  [pc]', True),
          ('Z_grid', 'Metallicity  $Z$', True),
          ('z_form_grid', 'Formation redshift  $z_{form}$', False)]


def set_style():
    plt.rcParams.update({
        'font.size': 13, 'axes.linewidth': 1.3, 'axes.labelsize': 15,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'legend.frameon': False, 'savefig.facecolor': 'white'})


def save(fig, outdir, name):
    fig.savefig(os.path.join(outdir, name + '.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(outdir, name + '.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f"Written: {os.path.join(outdir, name)}.png / .pdf")


def load_summary(path):
    with open(path) as f:
        h = f.readline().split()
    names = h[1:] if h and h[0] == '#' else h
    return pd.read_csv(path, sep=r'\s+', skiprows=1, header=None, names=names)


def per_cluster(df, tbh, v_gal):
    df = df[~df['exit_reason'].astype(str).str.contains('INCOMPLETE|UNKNOWN')]
    c = df.groupby(KEYCOLS).agg(
        maxlife=('t_life', 'max'),
        still=('exit_class', lambda s: bool((s == 'STILLBORN').all())),
        cls=('exit_class', lambda s: s.mode().iat[0])).reset_index()
    c['group'] = np.where(c['still'], GROUPS[0], np.where(c['maxlife'] < tbh, GROUPS[1], GROUPS[2]))
    c['t_df'] = 0.45e3 * (c['R_grid'] / 1e3) ** 2 * v_gal / (c['Mcl_grid'] / 1e5) / 2
    c['rJ'] = (G_NEWTON * c['Mcl_grid'] * c['R_grid'] ** 2 / (3 * v_gal ** 2)) ** (1 / 3)
    c['rh_rJ'] = c['r_grid'] / c['rJ']
    return c


def fig_map(c, outdir, tbh, dt_min, v_gal):
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    ax = axes[0]
    for g in GROUPS[::-1]:
        s = c[c['group'] == g]
        ax.scatter(s['Mcl_grid'], s['R_grid'], s=34 if g != GROUPS[2] else 26, color=GCOL[g],
                   alpha=0.75, edgecolors='white', linewidths=0.4, label=f"{g}  (N={len(s)})",
                   zorder=3 + GROUPS.index(g) * -1 + 2)
    m = np.logspace(np.log10(c['Mcl_grid'].min()), np.log10(c['Mcl_grid'].max()), 100)
    for T, ha in ((dt_min, 'left'), (tbh, 'left')):
        Rl = 1e3 * np.sqrt(T * 2 * (m / 1e5) / (0.45e3 * v_gal))
        ax.plot(m, Rl, '--', color='black', lw=1.3, zorder=1)
        ok = (Rl > c['R_grid'].min()) & (Rl < c['R_grid'].max())
        if ok.any():
            i = np.where(ok)[0][-1]
            ax.text(m[i], Rl[i] * 1.25, f"$t_{{df}}$ = {T:g} Myr", fontsize=11, ha='right', va='bottom')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('Initial mass  $M_{cl}$  [M$_\\odot$]'); ax.set_ylabel('Galactocentric radius  $R$  [pc]')
    ax.set_title('Dynamical friction', loc='left', fontsize=17, fontweight='bold')
    ax.set_ylim(c['R_grid'].min() * 0.7, c['R_grid'].max() * 1.5)
    ax = axes[1]
    for g in GROUPS[::-1]:
        s = c[c['group'] == g]
        ax.scatter(s['Mcl_grid'], s['rh_rJ'], s=34 if g != GROUPS[2] else 26, color=GCOL[g],
                   alpha=0.75, edgecolors='white', linewidths=0.4)
    ax.axhline(1, color='black', ls='--', lw=1.3, zorder=1)
    ax.text(c['Mcl_grid'].max(), 1.1, '$r_h = r_J$', ha='right', va='bottom', fontsize=11)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('Initial mass  $M_{cl}$  [M$_\\odot$]'); ax.set_ylabel('$r_h$ / $r_J$  (tidal filling)')
    ax.set_title('Tidal field', loc='left', fontsize=17, fontweight='bold')
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=[0, 0.11, 1, 1], w_pad=3)
    fig.legend(h, l[::1], loc='lower center', ncol=3, fontsize=13, markerscale=1.5, bbox_to_anchor=(0.5, 0.03))
    fig.text(0.5, 0.0, f"$t_{{df}}$ and $r_J$ from the formulas in cluster_evolution.py, v$_{{gal}}$ = {v_gal:g} km/s; "
             f"{len(c)} clusters", ha='center', va='bottom', fontsize=10.5, color='#666666')
    save(fig, outdir, '9_death_map_Mcl_R')


def fig_ecdf(c, outdir):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for ax, (col, lab, logx) in zip(axes.flat, PARAMS):
        for g in GROUPS:
            v = np.sort(c.loc[c['group'] == g, col].to_numpy())
            if len(v):
                ax.step(v, np.arange(1, len(v) + 1) / len(v), where='post', color=GCOL[g], lw=2.8)
        if logx:
            ax.set_xscale('log')
        ax.set_xlabel(lab); ax.set_ylabel('Fraction of clusters')
        ax.set_ylim(0, 1.02); ax.grid(axis='y', color='#eeeeee', lw=1); ax.set_axisbelow(True)
    ax = axes.flat[-1]
    ax.axis('off')
    for i, g in enumerate(GROUPS):
        ax.plot([], [], color=GCOL[g], lw=3.5, label=f"{g}  (N={int((c['group'] == g).sum())})")
    ax.legend(loc='center', fontsize=14)
    fig.tight_layout()
    save(fig, outdir, '10_initial_conditions_ecdf')


def main():
    R = '/mnt/nfs/DataStudents/ilaria.usai/Rapster270'
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', default=f'{R}/summary_smafix_all.txt')
    ap.add_argument('--outdir', default=f'{R}/initial_conditions')
    ap.add_argument('--tbh-form', type=float, default=3.5)
    ap.add_argument('--dt-min', type=float, default=0.1)
    ap.add_argument('--v-gal', type=float, default=220.0)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    set_style()

    c = per_cluster(load_summary(args.summary), args.tbh_form, args.v_gal)
    c.to_csv(os.path.join(args.outdir, 'clusters_by_fate.csv'), index=False)
    print(f"{len(c)} clusters\n")
    cols = ['Mcl_grid', 'r_grid', 'R_grid', 'Z_grid', 'z_form_grid', 't_df', 'rh_rJ']
    rows = []
    for g in GROUPS:
        s = c[c['group'] == g]
        row = {'group': g, 'N': len(s)}
        for col in cols:
            q = s[col].quantile([.16, .5, .84]).to_numpy() if len(s) else [np.nan] * 3
            row[col] = f"{q[1]:.3g} [{q[0]:.2g}-{q[2]:.2g}]"
        row['t_df<dt_min'] = f"{100 * (s['t_df'] < args.dt_min).mean():.0f}%" if len(s) else '-'
        row['t_df<tBH'] = f"{100 * (s['t_df'] < args.tbh_form).mean():.0f}%" if len(s) else '-'
        row['rh>rJ'] = f"{100 * (s['rh_rJ'] > 1).mean():.0f}%" if len(s) else '-'
        rows.append(row)
    print("median [16%-84%] of each initial parameter, per group")
    print(pd.DataFrame(rows).set_index('group').T.to_string())
    e = c[c['group'] == GROUPS[1]]
    print(f"\nHow the {len(e)} 'dies before BH formation' clusters end:")
    print(e['cls'].value_counts().to_string())

    fig_map(c, args.outdir, args.tbh_form, args.dt_min, args.v_gal)
    fig_ecdf(c, args.outdir)


if __name__ == '__main__':
    main()
