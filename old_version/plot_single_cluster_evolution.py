"""
One cluster, seven values of k: how its evolution and lifetime change.

    python3 plot_single_cluster_evolution.py [--summary S] [--griddirs D1 D2 ...] [--outdir O]
                                             [--pick story|median] [--mcl VALUE]

The cluster is chosen among the clusters run at all 7 k (not stillborn):
  --pick story   (default) among those whose fate takes at least 3 different values as k
                 varies, the one with Mcl closest to the median of the sample;
  --pick median  the cluster with the median Mcl;
  --mcl VALUE    overrides the choice: the cluster whose Mcl is closest to VALUE.

Figures (PNG 300 dpi + PDF) in --outdir:
  7_single_cluster_evolution   Mcl, N_BH, mean BH mass, maximum BH mass and cumulative
                               mergers vs time, one line per k, marker = how the run ended
  8_single_cluster_by_k        lifetime, final mean and maximum BH mass and total mergers vs k

The run folder of each (cluster, k) is found by matching the folder tag to the summary
parameters within the rounding used in the tag. mBH_avg averages over ALL BHs (singles,
binaries and pairs). Curves end one timestep before the exit condition (the last state
is not written to the evolution file).
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = '/mnt/nfs/DataStudents/ilaria.usai/Rapster270'
DEFAULT_GRIDDIRS = [f'{R}/grid_fBH099_smafix/output_grid', f'{R}/grid_fBH099_smafix_b2/output_grid',
                    f'{R}/grid_fBH099_smafix_b3/output_grid', f'{R}/grid_fBH099_smafix_b4/output_grid',
                    f'{R}/grid_fBH099_smafix_b5/output_grid']
K_VALUES = [-3, -2, -1, 0, 1, 2, 3]
K_COLORS = {-3: '#40004b', -2: '#762a83', -1: '#9970ab', 0: '#000000',
            1: '#5aae61', 2: '#1b7837', 3: '#00441b'}
K_LABELS = ['\u22123', '\u22122', '\u22121', '0', '+1', '+2', '+3']
MARK = {'SURVIVED': ('*', 300, 'Survives to z = 0'), 'BH_DOMINATED': ('D', 120, 'BH-dominated'),
        'DISSOLVED': ('X', 190, 'Dissolves'), 'GALAXY_CENTER': ('v', 170, 'Sinks to galactic centre'),
        'EVAPORATED': ('s', 130, 'BH subsystem evaporates')}
KEYCOLS = ['Z_grid', 'Mcl_grid', 'r_grid', 'R_grid', 'z_form_grid']


def set_style():
    plt.rcParams.update({
        'font.size': 13, 'axes.linewidth': 1.3, 'axes.labelsize': 14,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.frameon': False,
        'savefig.facecolor': 'white'})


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


def match_run(runs, k, Z, Mcl, r, R_, zf):
    best, bd = None, 1e9
    for kk, z_, m_, r_, R2, f_, path, name in runs:
        if kk == k and (abs(z_ - Z) <= 6e-3 * abs(Z) and abs(m_ - Mcl) <= 6e-3 * abs(Mcl)
                        and abs(r_ - r) <= 6e-4 + 1e-3 * r and abs(R2 - R_) <= 0.06 + 1e-3 * R_
                        and abs(f_ - zf) <= 7e-4):
            dist = abs(z_ / Z - 1) + abs(m_ / Mcl - 1) + abs(r_ / r - 1) + abs(R2 / R_ - 1)
            if dist < bd:
                best, bd = (path, name), dist
    return best


def select_sample(df):
    bad = df['exit_reason'].astype(str).str.contains('INCOMPLETE|UNKNOWN')
    df = df[~bad].copy()
    df['k_int'] = df['k_cosmo'].round().astype(int)
    nk = df.groupby(KEYCOLS)['k_int'].transform('nunique')
    df = df[(nk == 7) & (df['exit_class'] != 'STILLBORN')]
    # a cluster is stillborn at every k or at none, but keep only clusters with no stillborn row
    return df


def pick_cluster(df, mode, mcl):
    g = df.groupby(KEYCOLS).agg(nclass=('exit_class', 'nunique'), n=('k_int', 'nunique')).reset_index()
    g = g[g['n'] == 7]
    target = mcl if mcl else g['Mcl_grid'].median()
    pool = g
    if mode == 'story' and not mcl:
        for need in (3, 2):
            pool = g[g['nclass'] >= need]
            if len(pool):
                break
        print(f"{len(pool)} of {len(g)} clusters have >= {need} different fates across k")
    idx = (np.log10(pool['Mcl_grid']) - np.log10(target)).abs().idxmin()
    return pool.loc[idx]


def load_evolution(path):
    with open(path) as f:
        header = f.readline().lstrip('#').split()
    need = ['t', 'M_cl', 'N_BH', 'mBH_avg', 'mBH_max', 'r_h', 'N_me']
    try:
        idx = [header.index(n) for n in need]
        data = np.loadtxt(path, comments='#', usecols=idx, ndmin=2)
    except (ValueError, OSError):
        return None
    if data.size == 0:
        return None
    return {n: data[:, i] for i, n in enumerate(need)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', default=f'{R}/summary_smafix_all.txt')
    ap.add_argument('--griddirs', nargs='+', default=DEFAULT_GRIDDIRS)
    ap.add_argument('--outdir', default=f'{R}/single_cluster')
    ap.add_argument('--pick', choices=['story', 'median'], default='story')
    ap.add_argument('--mcl', type=float, default=None)
    ap.add_argument('--hide-max-mass', action='store_true',
                    help='drop the maximum-BH-mass panel from figures 7 and 8')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    set_style()

    df = select_sample(load_summary(args.summary))
    c = pick_cluster(df, args.pick, args.mcl)
    sel = df.copy()
    for col in KEYCOLS:
        sel = sel[np.isclose(sel[col], c[col], rtol=1e-9, atol=0)]
    sel = sel.set_index('k_int').sort_index()
    title = (f"$M_{{cl}}$ = {c['Mcl_grid']:.2e} M$_\\odot$,  $r$ = {c['r_grid']:.3g} pc,  "
             f"$R$ = {c['R_grid']:.4g} pc,  $Z$ = {c['Z_grid']:.2e},  $z_{{form}}$ = {c['z_form_grid']:.3f}")
    print("Selected cluster:", title.replace('$', '').replace('\\odot', 'sun'))
    print("  fate at each k:", {k: sel.loc[k, 'exit_class'] for k in sel.index})

    runs = index_runs(args.griddirs)
    ev, info = {}, {}
    for k in K_VALUES:
        row = sel.loc[k]
        m = match_run(runs, k, row['Z_grid'], row['Mcl_grid'], row['r_grid'], row['R_grid'], row['z_form_grid'])
        if m is None:
            print(f"  k={k:+d}: run folder NOT FOUND")
            continue
        path, name = m
        e = load_evolution(os.path.join(path, f"evolution_{name}.txt"))
        if e is None:
            print(f"  k={k:+d}: evolution file empty/unreadable ({name})")
            continue
        ev[k] = e
        info[k] = dict(cls=row['exit_class'], life=row['t_life'] / 1000.0)
        print(f"  k={k:+d}: {len(e['t'])} rows, t_end = {e['t'][-1] / 1000:.2f} Gyr, {row['exit_class']}")
    if not ev:
        sys.exit("No evolution files found: check --griddirs")

    # ------------------------------------------------------------ figure 7: time evolution
    panels = [('M_cl', 'Cluster mass  [M$_\\odot$]', True), ('N_BH', 'Number of BHs', True),
              ('mBH_avg', 'Mean BH mass  [M$_\\odot$]', True), ('mBH_max', 'Maximum BH mass  [M$_\\odot$]', True),
              ('N_me', 'Cumulative mergers', True)]
    if args.hide_max_mass:
        panels = [p_ for p_ in panels if p_[0] != 'mBH_max']
    fig, axes = plt.subplots(len(panels), 1, figsize=(10.5, 2.8 * len(panels)), sharex=True)
    for ax, (col, lab, logy) in zip(axes, panels):
        for k in K_VALUES:
            if k not in ev:
                continue
            t = ev[k]['t'] / 1000.0
            y = ev[k][col].astype(float)
            ok = (t > 0) & ((y > 0) if logy else np.isfinite(y))
            if not ok.any():
                continue
            ax.plot(t[ok], y[ok], color=K_COLORS[k], lw=2.6, solid_capstyle='round', zorder=3)
            mk, ms, _ = MARK.get(info[k]['cls'], ('o', 120, ''))
            ax.scatter(t[ok][-1], y[ok][-1], marker=mk, s=ms, color=K_COLORS[k], edgecolor='white',
                       linewidth=1.5, zorder=5)
        ax.set_ylabel(lab)
        if logy:
            ax.set_yscale('log')
        ax.set_xscale('log')
        ax.grid(axis='y', color='#eeeeee', lw=1); ax.set_axisbelow(True)
    axes[-1].set_xlabel('Time since cluster formation  [Gyr]')
    kh = [Line2D([0], [0], color=K_COLORS[k], lw=3.5, label=K_LABELS[K_VALUES.index(k)]) for k in K_VALUES if k in ev]
    leg = axes[0].legend(handles=kh, title='coupling  $k$', loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=12)
    for txt, k in zip(leg.get_texts(), [k for k in K_VALUES if k in ev]):
        txt.set_color(K_COLORS[k]); txt.set_fontweight('bold')
    used = sorted({v['cls'] for v in info.values()}, key=list(MARK).index)
    mh = [Line2D([0], [0], marker=MARK[u][0], color='#666666', lw=0, markersize=11 if u != 'SURVIVED' else 15,
                 label=MARK[u][2]) for u in used if u in MARK]
    axes[2].legend(handles=mh, title='how the run ends', loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize=11)
    fig.suptitle(title, fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    save(fig, args.outdir, '7_single_cluster_evolution')

    # ------------------------------------------------------------ figure 8: summary vs k
    quantities = [('Lifetime  [Gyr]', lambda k: info[k]['life'], False),
                  ('Final mean BH mass  [M$_\\odot$]', lambda k: ev[k]['mBH_avg'][-1], False),
                  ('Final maximum BH mass  [M$_\\odot$]', lambda k: ev[k]['mBH_max'][-1], False),
                  ('Total mergers', lambda k: ev[k]['N_me'][-1], False)]
    if args.hide_max_mass:
        quantities = [q for q in quantities if 'maximum' not in q[0]]
    fig, axes = plt.subplots(1, len(quantities), figsize=(4.25 * len(quantities), 4.6))
    ks = [k for k in K_VALUES if k in ev]
    for ax, (lab, fn, _) in zip(axes, quantities):
        vals = np.array([fn(k) for k in ks], float)
        ax.bar(ks, vals, width=0.72, color=[K_COLORS[k] for k in ks], edgecolor='white', linewidth=1.4, zorder=3)
        top = np.nanmax(vals) if np.isfinite(vals).any() else 1
        for k, v in zip(ks, vals):
            mk, ms, _ = MARK.get(info[k]['cls'], ('o', 120, ''))
            ax.scatter(k, v + 0.07 * top, marker=mk, s=ms * 0.75, color=K_COLORS[k], zorder=5)
        ax.set_ylim(0, top * 1.22)
        ax.set_xticks(K_VALUES); ax.set_xticklabels(K_LABELS)
        for lbl, k in zip(ax.get_xticklabels(), K_VALUES):
            lbl.set_color(K_COLORS[k]); lbl.set_fontweight('bold')
        ax.set_xlabel('Cosmological coupling  $k$'); ax.set_ylabel(lab)
        ax.grid(axis='y', color='#eeeeee', lw=1); ax.set_axisbelow(True)
    fig.suptitle(title, fontsize=13, y=1.03)
    fig.tight_layout()
    save(fig, args.outdir, '8_single_cluster_by_k')


if __name__ == '__main__':
    main()
