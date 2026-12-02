"""
Final state of the clusters that reach z = 0, and which initial conditions get them there.

    python3 analyze_final_state.py [--summary S] [--outdir O]
                                   [--from-evolution --griddirs D1 D2 ...]

Uses the summary columns it finds: every column ending in `_final` (except t_final, z_final) plus
f_BH_max and, when Mcl_final exists, the retained mass fraction Mcl_final/Mcl_grid. The list found is
printed at the start. With --from-evolution the last row of each SURVIVED run's evolution file is
read to fill in whichever of Mcl_final, rh_final, Rgal_final, N_BH_final, mBH_avg_final, mBH_max_final
the summary lacks (run folders are matched to the summary rows within the rounding of the tag).

Figures (PNG 300 dpi + PDF), in --outdir:
  11_final_state_vs_k      each final property of the survivors, one dot per cluster, by k
  12_survival_map          initial conditions (Mcl-R and Mcl-r) coloured by outcome, at k = -3, 0, +3
  final_state_by_k.csv     n, median and 16-84% range of every property at each k

Survivors reach z = 0; BH-dominated runs stop earlier and are not included. The maps use only
clusters in which k can act (not stillborn, last recorded time >= tBH_form at some k).
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

K_VALUES = [-3, -2, -1, 0, 1, 2, 3]
K_COLORS = {-3: '#40004b', -2: '#762a83', -1: '#9970ab', 0: '#000000',
            1: '#5aae61', 2: '#1b7837', 3: '#00441b'}
K_LABELS = ['\u22123', '\u22122', '\u22121', '0', '+1', '+2', '+3']
KEYCOLS = ['Z_grid', 'Mcl_grid', 'r_grid', 'R_grid', 'z_form_grid']
LABELS = {'Mcl_final': 'Cluster mass  [M$_\\odot$]', 'Mcl_frac': 'Retained mass  $M_{cl}/M_{cl,0}$',
          'rh_final': 'Half-mass radius  [pc]', 'Rgal_final': 'Galactocentric radius  [pc]',
          'N_BH_final': 'Number of BHs', 'mBH_avg_final': 'Mean BH mass  [M$_\\odot$]',
          'mBH_max_final': 'Maximum BH mass  [M$_\\odot$]', 'f_BH_final': 'BH mass fraction',
          'f_BH_max': 'Peak BH mass fraction'}
ORDER = ['Mcl_final', 'Mcl_frac', 'rh_final', 'Rgal_final', 'N_BH_final', 'mBH_avg_final',
         'mBH_max_final', 'f_BH_final', 'f_BH_max']
EVO_MAP = {'M_cl': 'Mcl_final', 'r_h': 'rh_final', 'R_gal': 'Rgal_final', 'N_BH': 'N_BH_final',
           'mBH_avg': 'mBH_avg_final', 'mBH_max': 'mBH_max_final'}
OUT_COL = {'SURVIVED': '#2a6f97', 'BH_DOMINATED': '#e76f51', 'GALAXY_CENTER': '#f4a261',
           'DISSOLVED': '#adb5bd', 'EVAPORATED': '#adb5bd'}
OUT_LAB = {'SURVIVED': 'survives to z = 0', 'BH_DOMINATED': 'BH-dominated',
           'GALAXY_CENTER': 'sinks to galactic centre', 'DISSOLVED': 'dissolves / BHs evaporate'}


def set_style():
    plt.rcParams.update({
        'font.size': 13, 'axes.linewidth': 1.3, 'axes.labelsize': 14,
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


# ---- run folders (same matching as the other scripts) ----
def parse_tag(name):
    p = name.split('_')
    return (int(round(float(p[0][1:]))), float(p[1][1:]), float(p[2][3:]),
            float(p[3][1:]), float(p[4][1:]), float(p[5][2:]))


def index_runs(griddirs):
    runs = []
    for g in griddirs:
        if not os.path.isdir(g):
            continue
        for d in os.listdir(g):
            if os.path.isdir(os.path.join(g, d)) and not d.endswith(('.FAILED', '.TIMEOUT')):
                try:
                    runs.append(parse_tag(d) + (os.path.join(g, d), d))
                except (ValueError, IndexError):
                    pass
    return runs


def match_run(runs, k, Z, Mcl, r, R, zf):
    best, bd = None, 1e9
    for kk, z_, m_, r_, R2, f_, path, name in runs:
        if kk == k and (abs(z_ - Z) <= 6e-3 * abs(Z) and abs(m_ - Mcl) <= 6e-3 * abs(Mcl)
                        and abs(r_ - r) <= 6e-4 + 1e-3 * r and abs(R2 - R) <= 0.06 + 1e-3 * R
                        and abs(f_ - zf) <= 7e-4):
            dist = abs(z_ / Z - 1) + abs(m_ / Mcl - 1) + abs(r_ / r - 1) + abs(R2 / R - 1)
            if dist < bd:
                best, bd = (path, name), dist
    return best


def last_row(path):
    with open(path, 'rb') as f:
        header = f.readline().decode(errors='replace').lstrip('#').split()
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - 16384))
        tail = f.read().decode(errors='replace').strip().splitlines()
    return header, tail[-1].split()


def add_from_evolution(surv, griddirs):
    runs = index_runs(griddirs)
    new = {v: [] for v in EVO_MAP.values() if v not in surv.columns or surv[v].isna().all()}
    if not new:
        return surv
    miss = 0
    for r in surv.itertuples(index=False):
        rr = r._asdict()
        m = match_run(runs, int(round(rr['k_cosmo'])), rr['Z_grid'], rr['Mcl_grid'], rr['r_grid'],
                      rr['R_grid'], rr['z_form_grid'])
        vals = {}
        if m:
            try:
                header, row = last_row(os.path.join(m[0], f"evolution_{m[1]}.txt"))
                for src, dst in EVO_MAP.items():
                    if dst in new and src in header and header.index(src) < len(row):
                        vals[dst] = float(row[header.index(src)])
            except (OSError, ValueError, IndexError):
                pass
        miss += 0 if vals else 1
        for dst in new:
            new[dst].append(vals.get(dst, np.nan))
    for dst, v in new.items():
        surv[dst] = v
    print(f"--from-evolution: read {len(surv) - miss} of {len(surv)} survivors, added {sorted(new)}")
    return surv


def final_columns(surv):
    cols = [c for c in ORDER if c in surv.columns]
    cols += [c for c in surv.columns if c.endswith('_final') and c not in ORDER and c not in ('t_final', 'z_final')]
    out = []
    for c in cols:
        if c in out or not pd.api.types.is_numeric_dtype(surv[c]) or not surv[c].notna().any():
            continue
        v = surv[c].dropna().to_numpy(float)
        if len(v) > 1 and (v.max() - v.min()) <= 1e-3 * max(abs(np.median(v)), 1e-30):
            print(f"  skipping {c}: constant ({np.median(v):.4g})")
            continue
        if len(v) > 5 and (np.percentile(v, 84) - np.percentile(v, 16)) < 0.02 * max(abs(np.median(v)), 1e-30):
            print(f"  skipping {c}: almost constant ({np.median(v):.4g}, 16-84% range under 2% of the median)")
            continue
        out.append(c)
    return out


# ---- figures ----
def fig_final_vs_k(surv, cols, outdir, footer):
    n = len(cols)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.3 * nrows), squeeze=False)
    rng = np.random.default_rng(5)
    rows = []
    for ax, col in zip(axes.flat, cols):
        allv = surv[col].dropna().to_numpy(float)
        logy = len(allv) > 0 and (allv > 0).all() and allv.max() / allv.min() > 30
        for k in K_VALUES:
            v = surv.loc[surv['k_int'] == k, col].dropna().to_numpy(float)
            if len(v) == 0:
                continue
            c = K_COLORS[k]
            ax.scatter(k + rng.uniform(-0.25, 0.25, len(v)), v, s=30, color=c, alpha=0.55, edgecolors='none', zorder=2)
            q1, med, q3 = np.percentile(v, [16, 50, 84])
            ax.plot([k, k], [q1, q3], color=c, lw=6, alpha=0.3, solid_capstyle='round', zorder=3)
            ax.plot(k, med, 'D', ms=9, mfc=c, mec='white', mew=1.5, zorder=4)
            rows.append(dict(property=col, k=k, n=len(v), median=med, p16=q1, p84=q3))
        if logy:
            ax.set_yscale('log')
        ax.set_xticks(K_VALUES); ax.set_xticklabels(K_LABELS)
        for lbl, k in zip(ax.get_xticklabels(), K_VALUES):
            lbl.set_color(K_COLORS[k]); lbl.set_fontweight('bold')
        ax.set_xlim(-3.6, 3.6)
        ax.set_xlabel('Cosmological coupling  $k$'); ax.set_ylabel(LABELS.get(col, col))
        ax.grid(axis='y', color='#eeeeee', lw=1); ax.set_axisbelow(True)
        for k in K_VALUES:
            ax.text(k, 1.0, f"n={int((surv['k_int'] == k).sum())}", transform=ax.get_xaxis_transform(),
                    ha='center', va='bottom', fontsize=8.5, color='#999999')
    for ax in list(axes.flat)[n:]:
        ax.axis('off')
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.text(0.5, 0.0, f"{footer}   \u00b7   diamond = median, bar = 16\u201384% range", ha='center', va='bottom',
             fontsize=10.5, color='#666666')
    save(fig, outdir, '11_final_state_vs_k')
    return pd.DataFrame(rows)


def fig_survival_map(df, outdir, ks=(-3, 0, 3)):
    fig, axes = plt.subplots(2, len(ks), figsize=(5.6 * len(ks), 9.2), sharex=True)
    for j, k in enumerate(ks):
        s = df[df['k_int'] == k]
        for i, (ycol, ylab) in enumerate((('R_grid', 'Galactocentric radius  $R$  [pc]'),
                                          ('r_grid', 'Half-mass radius  $r_h$  [pc]'))):
            ax = axes[i, j]
            for cls in ('DISSOLVED', 'EVAPORATED', 'GALAXY_CENTER', 'BH_DOMINATED', 'SURVIVED'):
                t = s[s['exit_class'] == cls]
                ax.scatter(t['Mcl_grid'], t[ycol], s=40 if cls == 'SURVIVED' else 26, color=OUT_COL[cls],
                           alpha=0.9 if cls == 'SURVIVED' else 0.7, edgecolors='white', linewidths=0.4,
                           zorder=3 if cls == 'SURVIVED' else 2)
            ax.set_xscale('log'); ax.set_yscale('log')
            if i == 1:
                ax.set_xlabel('Initial mass  $M_{cl}$  [M$_\\odot$]')
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 0:
                ax.set_title(f"$k$ = {K_LABELS[K_VALUES.index(k)]}", loc='left', fontsize=18,
                             fontweight='bold', color=K_COLORS[k])
    h = [Line2D([0], [0], marker='o', color='w', markerfacecolor=OUT_COL[c], markersize=11, label=l)
         for c, l in OUT_LAB.items()]
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    fig.legend(handles=h, loc='lower center', ncol=4, fontsize=13, bbox_to_anchor=(0.5, 0.0))
    save(fig, outdir, '12_survival_map')


def main():
    R = '/mnt/nfs/DataStudents/ilaria.usai/Rapster270'
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', default=f'{R}/summary_smafix_all.txt')
    ap.add_argument('--outdir', default=f'{R}/final_state')
    ap.add_argument('--from-evolution', action='store_true')
    ap.add_argument('--griddirs', nargs='+', default=[f'{R}/grid_fBH099_smafix/output_grid',
                    f'{R}/grid_fBH099_smafix_b2/output_grid', f'{R}/grid_fBH099_smafix_b3/output_grid',
                    f'{R}/grid_fBH099_smafix_b4/output_grid', f'{R}/grid_fBH099_smafix_b5/output_grid'])
    ap.add_argument('--tbh-form', type=float, default=3.5)
    ap.add_argument('--skip', nargs='*', default=[],
                    help='final-state columns to leave out of figure 11, e.g. --skip mBH_max_final')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    set_style()

    df = load_summary(args.summary)
    df = df[~df['exit_reason'].astype(str).str.contains('INCOMPLETE|UNKNOWN')].copy()
    df['k_int'] = df['k_cosmo'].round().astype(int)
    print(f"summary columns: {list(df.columns)}\n")

    surv = df[df['exit_class'] == 'SURVIVED'].copy()
    if args.from_evolution:
        surv = add_from_evolution(surv, args.griddirs)
    if 'Mcl_final' in surv.columns:
        surv['Mcl_frac'] = surv['Mcl_final'] / surv['Mcl_grid']
    cols = final_columns(surv)
    cols = [c for c in cols if c not in args.skip]
    print(f"{len(surv)} survivors; final-state properties used: {cols}")
    print("survivors per k:", {k: int((surv["k_int"] == k).sum()) for k in K_VALUES})
    if not cols:
        print("No final-state columns found: rerun with --from-evolution")
    else:
        ns = [int((surv['k_int'] == k).sum()) for k in K_VALUES]
        footer = "survivors per k: " + ", ".join(f"{k:+d}: {n}" for k, n in zip(K_VALUES, ns))
        table = fig_final_vs_k(surv, cols, args.outdir, footer)
        table.to_csv(os.path.join(args.outdir, 'final_state_by_k.csv'), index=False)
        piv = table.pivot(index='property', columns='k', values='median')
        print("\nmedian at each k:")
        print(piv.reindex([c for c in cols if c in piv.index]).to_string(float_format=lambda v: f'{v:.3g}'))

    ok = df[df['exit_class'] != 'STILLBORN']
    ok = ok[ok.groupby(KEYCOLS)['t_life'].transform('max') >= args.tbh_form]
    print(f"\nmaps: {ok[KEYCOLS].drop_duplicates().shape[0]} clusters in which k can act")
    fig_survival_map(ok, args.outdir)


if __name__ == '__main__':
    main()
