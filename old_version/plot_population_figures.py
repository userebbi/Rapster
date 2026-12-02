"""
Population figures vs cosmological coupling k: masses of merging BHs, cluster
lifetime (survival curves) and BBH merger rate.

    python3 plot_population_figures.py --summary S --catalog-dir D --outdir O

Inputs: the merged summary and the folder written by extract_catalog.py.
Same sample rules as plot_talk_figures.py: incomplete runs dropped, only clusters
run at all 7 k (unless --allow-partial), STILLBORN clusters excluded.

Figures (PNG 300 dpi + PDF):
  4_merging_BH_masses_vs_k        ridgelines of primary mass m1 and chirp mass
  5_cluster_lifetime_vs_k         Kaplan-Meier survival curves (time since formation)
  6_merger_rate_vs_lookback       merger rate vs lookback time, per unit exposure
  population_summary_by_k.csv     the numbers

Definitions
  * Lifetime: time from formation until the cluster stops being a normal cluster: it
    dissolves, sinks to the galactic centre, its BH subsystem evaporates, or (default)
    it becomes BH-dominated and the run stops at the model-validity ceiling. Clusters
    reaching z=0 are censored at that time. With --bhdom-as censored the BH-dominated
    runs are instead censored where they stop; that is the treatment of a competing risk
    as independent censoring and it biases the high-k curves upward, so use it only as
    a cross-check.
  * Merger rate: mergers found in a lookback-time bin divided by the exposure of the
    sample in that bin (sum over clusters of the time each was being simulated), per unit
    of initial cluster mass (10^6 Msun) by default, or per cluster with --norm cluster.
    It is a property of the sampled clusters, not a volumetric rate (Gpc^-3 yr^-1): the
    grid is not weighted by any cluster mass function or formation history.
"""
import argparse
import math
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

K_VALUES = [-3, -2, -1, 0, 1, 2, 3]
K_COLORS = {-3: '#40004b', -2: '#762a83', -1: '#9970ab', 0: '#000000',
            1: '#5aae61', 2: '#1b7837', 3: '#00441b'}
K_LABELS = ['\u22123', '\u22122', '\u22121', '0', '+1', '+2', '+3']
DEATH = ['DISSOLVED', 'GALAXY_CENTER', 'EVAPORATED']
KEYCOLS = ['Z_grid', 'Mcl_grid', 'r_grid', 'R_grid', 'z_form_grid']


def set_style():
    plt.rcParams.update({
        'font.size': 14, 'axes.linewidth': 1.3, 'axes.labelsize': 16,
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'xtick.major.size': 6, 'ytick.major.size': 6,
        'xtick.major.width': 1.3, 'ytick.major.width': 1.3,
        'xtick.labelsize': 14, 'ytick.labelsize': 14,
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


def ckey(z, m, r, R, zf):
    return (round(z, 8), round(m, 2), round(r, 4), round(R, 2), round(zf, 4))


def select_sample(df, allow_partial, tbh=None):
    n0 = len(df)
    bad = df['exit_reason'].astype(str).str.contains('INCOMPLETE|UNKNOWN') | (df['exit_class'] == 'UNKNOWN')
    df = df[~bad].copy()
    df['k_int'] = df['k_cosmo'].round().astype(int)
    print(f"Loaded {n0} rows; dropped {n0 - len(df)} incomplete/unknown runs")
    if not allow_partial:
        nk = df.groupby(KEYCOLS)['k_int'].transform('nunique')
        print(f"Dropped {df[nk < 7][KEYCOLS].drop_duplicates().shape[0]} clusters lacking some k")
        df = df[nk == 7]
    nsb = int((df['exit_class'] == 'STILLBORN').sum())
    df = df[df['exit_class'] != 'STILLBORN'].copy()
    print(f"Excluded {nsb} STILLBORN rows")
    if tbh is not None:
        before = df[KEYCOLS].drop_duplicates().shape[0]
        df = df[df.groupby(KEYCOLS)['t_life'].transform('max') >= tbh].copy()
        print(f"Excluded {before - df[KEYCOLS].drop_duplicates().shape[0]} further clusters that end before "
              f"BH formation (t < {tbh} Myr) at every k")
    return df


# ----------------------------------------------------------------------------
def ridgeline(ax, values, weights, title, ticks, bins=70, amp=1.9, sigma=1.2):
    allx = np.log10(np.concatenate([v for v in values.values() if len(v)]))
    lo, hi = np.percentile(allx, [0.2, 99.8])
    pad = 0.05 * (hi - lo)
    edges = np.linspace(lo - pad, hi + pad, bins + 1)
    xc = 0.5 * (edges[1:] + edges[:-1])
    dens, meds = {}, {}
    for k in K_VALUES:
        v = values[k]
        if len(v) == 0:
            continue
        d, _ = np.histogram(np.log10(v), bins=edges, weights=weights[k], density=True)
        dens[k] = gaussian_filter1d(d, sigma)
        srt = np.argsort(v)
        cw = np.cumsum(weights[k][srt])
        meds[k] = v[srt][np.searchsorted(cw, 0.5 * cw[-1])]
    dmax = max(d.max() for d in dens.values())
    for i, k in enumerate(K_VALUES):
        if k not in dens:
            continue
        y = dens[k] / dmax * amp
        z = 3 + (len(K_VALUES) - i)
        ax.fill_between(xc, i, i + y, color=K_COLORS[k], alpha=0.9, lw=0, zorder=z)
        ax.plot(xc, i + y, color='white', lw=1.6, zorder=z + 0.1)
        ymed = np.interp(np.log10(meds[k]), xc, y)
        ax.plot(np.log10(meds[k]), i + ymed, 'o', ms=9.5, mfc='white', mec=K_COLORS[k], mew=2.4, zorder=30)
        ax.text(hi + pad * 1.2, i + 0.08,
                f"median {meds[k]:.0f} M$_\\odot$  \u00b7  N={len(values[k]) / 1e3:.0f}k",
                fontsize=10.5, color='#555555', ha='right', va='bottom', zorder=31,
                bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    ax.set_yticks(range(len(K_VALUES)))
    ax.set_yticklabels(K_LABELS)
    for lbl, k in zip(ax.get_yticklabels(), K_VALUES):
        lbl.set_color(K_COLORS[k]); lbl.set_fontweight('bold')
    ax.set_ylabel('Cosmological coupling  $k$')
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    tk = [t for t in ticks if lo - pad <= np.log10(t) <= hi + pad]
    ax.set_xticks(np.log10(tk)); ax.set_xticklabels([f"{t:g}" for t in tk])
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(-0.1, len(K_VALUES) - 1 + amp + 0.3)
    ax.set_title(title, loc='left', fontsize=18, fontweight='bold', pad=12)
    ax.grid(axis='x', color='#eeeeee', lw=1, zorder=0)
    ax.set_axisbelow(True)


def fig_masses(cat, outdir, weight_mode, footer):
    m1 = np.maximum(cat['m1'], cat['m2']).astype(np.float64)
    m2 = np.minimum(cat['m1'], cat['m2']).astype(np.float64)
    chirp = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2
    vals1, valsc, w = {}, {}, {}
    for k in K_VALUES:
        s = cat['k'] == k
        vals1[k], valsc[k] = m1[s], chirp[s]
        if weight_mode == 'cluster':
            cid = cat['cid'][s]
            cnt = np.bincount(cid, minlength=cid.max() + 1 if len(cid) else 1)
            w[k] = 1.0 / cnt[cid] if len(cid) else np.empty(0)
        else:
            w[k] = np.ones(s.sum())
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    ridgeline(axes[0], vals1, w, 'Primary mass  $m_1$', [3, 10, 30, 100, 300, 1000])
    ridgeline(axes[1], valsc, w, 'Chirp mass  $\\mathcal{M}$', [3, 10, 30, 100, 300])
    axes[0].set_xlabel('Merging BH mass  [M$_\\odot$]')
    axes[1].set_xlabel('Chirp mass  [M$_\\odot$]')
    axes[1].set_ylabel('')
    fig.tight_layout(rect=[0, 0.05, 1, 1], w_pad=3)
    note = ("each cluster weighted equally" if weight_mode == 'cluster' else "all mergers pooled")
    fig.text(0.5, 0.005, f"{footer}   \u00b7   {note}   \u00b7   dot = median",
             ha='center', va='bottom', fontsize=11, color='#666666')
    save(fig, outdir, '4_merging_BH_masses_vs_k')
    return m1, chirp


# ----------------------------------------------------------------------------
def km_curve(dur, event):
    """Kaplan-Meier estimate. Returns the event times, the survival after each, and the number of
    clusters at risk just before each (the first entry is the whole sample, at t = 0)."""
    order = np.argsort(dur)
    d, e = dur[order], event[order]
    n, s, i = len(d), 1.0, 0
    t_out, s_out, r_out = [0.0], [1.0], [n]
    while i < n:
        j = i
        deaths = 0
        while j < n and d[j] == d[i]:
            deaths += e[j]; j += 1
        if deaths > 0:
            s *= 1 - deaths / (n - i)
            t_out.append(d[i]); s_out.append(s); r_out.append(n - i)
        i = j
    return np.array(t_out), np.array(s_out), np.array(r_out)


def fig_lifetime(df, outdir, bhdom_as, footer, min_observable=20, age_gyr=None):
    """Kaplan-Meier curves. Survivors are censored at their age at z = 0 (11-13.4 Gyr, set by z_form),
    so beyond ~13 Gyr only the few oldest clusters can still be observed and the estimate becomes noisy.
    Each curve therefore ends at the age of the min_observable-th oldest cluster; the cut depends on the
    ages only, not on how many clusters have died, so curves in which nearly all clusters die early
    (large k) are drawn in full."""
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    rows = []
    cuts = []
    xmax = df['t_life'].max() / 1000 * 1.05
    xmin = max(df.loc[df['t_life'] > 0, 't_life'].min() / 1000 / 2, 1e-3)
    for k in K_VALUES:
        s = df[df['k_int'] == k]
        dur = s['t_life'].to_numpy(float) / 1000.0
        ev = s['exit_class'].isin(DEATH + (['BH_DOMINATED'] if bhdom_as == 'event' else [])).to_numpy(int)
        t, S, risk = km_curve(dur, ev)
        t[0] = xmin
        t_end = xmax
        if min_observable > 0 and age_gyr is not None:
            ages = np.sort(age_gyr[df['k_int'] == k].to_numpy(float))[::-1]
            if len(ages) >= min_observable:
                t_end = min(ages[min_observable - 1], xmax)
                keep = t <= t_end
                t, S = t[keep], S[keep]
                cuts.append(t_end)
        t = np.append(t, t_end); S = np.append(S, S[-1])
        print(f"  KM k={k:+d}: curve ends at {t_end:.2f} Gyr, S = {100 * S[-1]:.1f}%")
        ax.step(t, S * 100, where='post', color=K_COLORS[k], lw=3.2, label=K_LABELS[K_VALUES.index(k)], solid_capstyle='round')
        below = np.where(S <= 0.5)[0]
        rows.append(dict(k=k, n=len(s), deaths=int(ev.sum()),
                         median_lifetime_Gyr=t[below[0]] if len(below) else np.nan))
    ax.set_xscale('log')
    ax.set_xlim(xmin, xmax); ax.set_ylim(0, 103)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100, decimals=0))
    ax.set_xlabel('Time since cluster formation  [Gyr]')
    ax.set_ylabel('Clusters still standing')
    ax.grid(axis='y', color='#eeeeee', lw=1); ax.set_axisbelow(True)
    leg = ax.legend(title='coupling  $k$', loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=13, title_fontsize=13)
    for txt, k in zip(leg.get_texts(), K_VALUES):
        txt.set_color(K_COLORS[k]); txt.set_fontweight('bold')
    cens = ("a cluster ends when it dissolves, sinks, evaporates or becomes BH-dominated; "
            "those reaching z = 0 are censored") if bhdom_as == 'event' else \
        ("BH-dominated runs censored where they stop: this biases the high-k curves upward "
         "(competing risk)")
    if cuts:
        footer = (f"{footer}   \u00b7   curves end at {min(cuts):.1f} Gyr, "
                  f"where fewer than {min_observable} clusters are old enough to be observed")
    fig.text(0.5, -0.005, f"Kaplan\u2013Meier estimate   \u00b7   {cens}   \u00b7   {footer}",
             ha='center', va='top', fontsize=10.5, color='#666666')
    save(fig, outdir, '5_cluster_lifetime_vs_k')
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
def fig_rate(df, cat, lb_z, lb_myr, outdir, norm, bin_gyr, min_exposure, footer):
    z2gyr = lambda z: np.interp(z, lb_z, lb_myr) / 1000.0
    gyr2z = lambda g: np.interp(g, lb_myr / 1000.0, lb_z)
    edges = np.arange(0, 13.9 + bin_gyr, bin_gyr)
    mid = 0.5 * (edges[1:] + edges[:-1])
    fig, ax = plt.subplots(figsize=(11, 6.2))
    rows = []
    for k in K_VALUES:
        s = df[df['k_int'] == k]
        L0 = z2gyr(s['z_form_grid'].to_numpy(float))
        L1 = np.clip(L0 - s['t_life'].to_numpy(float) / 1000.0, 0, None)
        w = s['Mcl_grid'].to_numpy(float) / 1e6 if norm == 'mass' else np.ones(len(s))
        expo = np.array([np.sum(w * np.clip(np.minimum(b, L0) - np.maximum(a, L1), 0, None))
                         for a, b in zip(edges[:-1], edges[1:])])
        sel = cat['k'] == k
        n, _ = np.histogram(z2gyr(cat['z'][sel].astype(float)), bins=edges)
        ok = expo >= min_exposure
        rate = np.where(ok, n / np.where(ok, expo, 1), np.nan)
        err = np.where(ok, np.sqrt(n) / np.where(ok, expo, 1), np.nan)
        pos = ok & (rate > 0)
        ax.fill_between(mid[pos], np.maximum(rate[pos] - err[pos], rate[pos] * 0.05), rate[pos] + err[pos],
                        color=K_COLORS[k], alpha=0.16, lw=0)
        ax.plot(mid[pos], rate[pos], '-o', color=K_COLORS[k], lw=2.8, ms=6.5, mec='white', mew=1.0,
                label=K_LABELS[K_VALUES.index(k)])
        rows.append(dict(k=k, mergers=int(n.sum()), exposure=float(expo.sum())))
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=[1, 2, 5]))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(14, 0)
    ax.set_xlabel('Lookback time  [Gyr]')
    ax.set_ylabel('Mergers per $10^6\\,M_\\odot$ per Gyr' if norm == 'mass' else 'Mergers per cluster per Gyr')
    sec = ax.secondary_xaxis('top', functions=(gyr2z, z2gyr))
    sec.set_xlabel('Redshift', labelpad=8)
    sec.set_xticks([0, 0.5, 1, 2, 3, 5])
    sec.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
    ax.grid(axis='y', color='#eeeeee', lw=1); ax.set_axisbelow(True)
    leg = ax.legend(title='coupling  $k$', loc='center left', bbox_to_anchor=(1.02, 0.5), fontsize=13, title_fontsize=13)
    for txt, k in zip(leg.get_texts(), K_VALUES):
        txt.set_color(K_COLORS[k]); txt.set_fontweight('bold')
    expo_txt = "per unit initial cluster mass" if norm == 'mass' else "per cluster"
    fig.text(0.5, -0.005, f"Mergers inside the simulated clusters, {expo_txt}, per unit time each cluster was simulated"
             f"   \u00b7   band = Poisson 1\u03c3   \u00b7   {footer}", ha='center', va='top', fontsize=10, color='#666666')
    save(fig, outdir, '6_merger_rate_vs_lookback')
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
def main():
    R = '/mnt/nfs/DataStudents/ilaria.usai/Rapster270'
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', default=f'{R}/summary_smafix_all.txt')
    ap.add_argument('--catalog-dir', default=f'{R}/catalog')
    ap.add_argument('--outdir', default=f'{R}/population_figures')
    ap.add_argument('--weight', choices=['pooled', 'cluster'], default='pooled')
    ap.add_argument('--norm', choices=['mass', 'cluster'], default='mass')
    ap.add_argument('--bhdom-as', choices=['censored', 'event'], default='event')
    ap.add_argument('--bin-gyr', type=float, default=1.0)
    ap.add_argument('--min-observable', type=int, default=20,
                    help='end each lifetime curve at the age of this many-th oldest cluster, beyond which '
                         'too few clusters can still be observed (0 = never)')
    ap.add_argument('--min-exposure', type=float, default=None,
                    help='minimum exposure per bin (default 0.5 cluster-Gyr, or 0.5e-1 M-units with --norm mass)')
    ap.add_argument('--allow-partial', action='store_true')
    ap.add_argument('--exclude-pre-bh', action='store_true',
                    help='exclude clusters ending before BH formation at every k (their fate cannot depend on k)')
    ap.add_argument('--tbh-form', type=float, default=3.5, help='BH formation time [Myr]')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    set_style()

    df = select_sample(load_summary(args.summary), args.allow_partial,
                       args.tbh_form if args.exclude_pre_bh else None)
    ns = [int((df['k_int'] == k).sum()) for k in K_VALUES]
    footer = f"{min(ns)} clusters per k" if min(ns) == max(ns) else f"{min(ns)}\u2013{max(ns)} clusters per k"
    if args.exclude_pre_bh:
        footer += "   \u00b7   clusters ending before BH formation excluded"

    c = np.load(os.path.join(args.catalog_dir, 'mergers_catalog.npz'))
    cl = pd.read_csv(os.path.join(args.catalog_dir, 'clusters.csv'))
    lb = pd.read_csv(os.path.join(args.catalog_dir, 'lookback_table.csv'))
    cidmap = {ckey(*r): int(i) for i, *r in cl[['cid'] + KEYCOLS].itertuples(index=False)}
    df['cid'] = [cidmap.get(ckey(*r), -1) for r in df[KEYCOLS].itertuples(index=False)]
    print(f"{int((df['cid'] < 0).sum())} sample rows have no cluster in the catalogue")
    valid = np.zeros((len(cl), 7), bool)
    for cid, k in zip(df['cid'], df['k_int']):
        if cid >= 0:
            valid[cid, k + 3] = True
    keep = valid[c['cid'], c['k'].astype(int) + 3]
    cat = {n: c[n][keep] for n in c.files}
    print(f"{int(keep.sum()):,} of {len(keep):,} catalogued mergers belong to the selected sample")

    m1, chirp = fig_masses(cat, args.outdir, args.weight, footer)
    df['age_gyr'] = np.interp(df['z_form_grid'].to_numpy(float), lb['z'].to_numpy(), lb['lookback_Myr'].to_numpy()) / 1000.0
    life = fig_lifetime(df, args.outdir, args.bhdom_as, footer, args.min_observable, df['age_gyr'])
    min_expo = args.min_exposure if args.min_exposure is not None else (0.05 if args.norm == 'mass' else 0.5)
    rate = fig_rate(df, cat, lb['z'].to_numpy(), lb['lookback_Myr'].to_numpy(), args.outdir,
                    args.norm, args.bin_gyr, min_expo, footer)

    def wmedian(v, w):
        o = np.argsort(v)
        cw = np.cumsum(w[o])
        return float(v[o][np.searchsorted(cw, 0.5 * cw[-1])])

    rows = []
    for k in K_VALUES:
        s = cat['k'] == k
        row = dict(k=k, clusters=int((df['k_int'] == k).sum()), mergers=int(s.sum()))
        if s.any():
            cid = cat['cid'][s]
            cnt = np.bincount(cid)
            w = 1.0 / cnt[cid]                       # every cluster counts once
            row.update(median_m1=float(np.median(m1[s])), p90_m1=float(np.percentile(m1[s], 90)),
                       frac_m1_above_60=float(np.mean(m1[s] > 60)), median_chirp=float(np.median(chirp[s])),
                       median_m1_eq=wmedian(m1[s].astype(float), w),
                       frac_m1_above_60_eq=float((w * (m1[s] > 60)).sum() / w.sum()),
                       median_chirp_eq=wmedian(chirp[s].astype(float), w),
                       top5_share=float(np.sort(cnt)[::-1][:5].sum() / cnt.sum()))
        rows.append(row)
    out = pd.DataFrame(rows).merge(life[['k', 'deaths', 'median_lifetime_Gyr']], on='k').merge(
        rate[['k', 'exposure']], on='k')
    out.to_csv(os.path.join(args.outdir, 'population_summary_by_k.csv'), index=False)
    print(out.to_string(index=False, float_format=lambda v: f'{v:.3g}'))


if __name__ == '__main__':
    main()