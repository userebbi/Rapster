"""
Extract a compact catalogue of BBH mergers from the per-run mergers_<tag>.txt files.

    python3 extract_catalog.py [--summary S] [--grid NAME=DIR ...] [--outdir D] [--ncpu 8]

Reads the merged summary (from merge_summaries.py), finds the run folder of every
(cluster, k) row (matching the folder tag to the summary parameters within the
rounding used in the tag), reads columns channel, m1, m2, mRem, z of its mergers
file and writes in --outdir:

    mergers_catalog.npz   k, cid, m1, m2, mrem, z, ch   (one entry per merger)
    clusters.csv          cid and the initial conditions of each physical cluster
    lookback_table.csv    z -> lookback time [Myr] from Rapster's Planck18 table

STILLBORN and incomplete runs are skipped. Run inside the Rapster virtualenv.
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = '/mnt/nfs/DataStudents/ilaria.usai/Rapster270'
DEFAULT_GRIDS = {'smafix': f'{ROOT}/grid_fBH099_smafix/output_grid',
                 'b2': f'{ROOT}/grid_fBH099_smafix_b2/output_grid',
                 'b3': f'{ROOT}/grid_fBH099_smafix_b3/output_grid',
                 'b4': f'{ROOT}/grid_fBH099_smafix_b4/output_grid',
                 'b5': f'{ROOT}/grid_fBH099_smafix_b5/output_grid'}
NEED = ['channel', 'm1', 'm2', 'mRem', 'z']


def parse_tag(name):
    p = name.split('_')
    return (int(round(float(p[0][1:]))), float(p[1][1:]), float(p[2][3:]),
            float(p[3][1:]), float(p[4][1:]), float(p[5][2:]))      # k Z Mcl r R zf


def index_runs(gdir):
    runs = []
    for d in os.listdir(gdir):
        p = os.path.join(gdir, d)
        if not os.path.isdir(p) or d.endswith('.FAILED') or d.endswith('.TIMEOUT'):
            continue
        try:
            runs.append(parse_tag(d) + (d,))
        except (ValueError, IndexError):
            pass
    return runs


def match_run(runs, k, Z, Mcl, r, R, zf):
    """Folder whose tag equals the parameters up to the tag's rounding."""
    best, bd = None, 1e9
    for kk, z_, m_, r_, R_, f_, name in runs:
        if kk != k:
            continue
        if (abs(z_ - Z) <= 6e-3 * abs(Z) and abs(m_ - Mcl) <= 6e-3 * abs(Mcl)
                and abs(r_ - r) <= 6e-4 + 1e-3 * r and abs(R_ - R) <= 0.06 + 1e-3 * R
                and abs(f_ - zf) <= 7e-4):
            dist = abs(z_ / Z - 1) + abs(m_ / Mcl - 1) + abs(r_ / r - 1) + abs(R_ / R - 1)
            if dist < bd:
                best, bd = name, dist
    return best


def read_run(task):
    path, cid, k = task
    empty = (k, cid, *(np.empty(0, np.float32) for _ in range(4)), np.empty(0, np.int8))
    try:
        with open(path) as f:
            header = f.readline().lstrip('#').split()
        idx = [header.index(n) for n in NEED]
        df = pd.read_csv(path, sep=r'\s+', skiprows=1, header=None, usecols=idx)[idx]
    except (pd.errors.EmptyDataError, ValueError, OSError):
        return empty
    a = df.to_numpy(dtype=np.float64)
    return (k, cid, a[:, 1].astype(np.float32), a[:, 2].astype(np.float32),
            a[:, 3].astype(np.float32), a[:, 4].astype(np.float32), a[:, 0].astype(np.int8))


def load_summary(path):
    with open(path) as f:
        h = f.readline().split()
    names = h[1:] if h and h[0] == '#' else h
    return pd.read_csv(path, sep=r'\s+', skiprows=1, header=None, names=names)


def write_lookback(outdir):
    try:
        from rapster.functions import lookback_interp
    except Exception as e:
        sys.exit(f"Cannot import rapster ({e}). Activate the Rapster virtualenv first.")
    zs = np.concatenate([np.arange(0, 2, 0.005), np.arange(2, 20.0001, 0.02)])
    lb = np.array([float(lookback_interp(z)) for z in zs])
    pd.DataFrame({'z': zs, 'lookback_Myr': lb}).to_csv(os.path.join(outdir, 'lookback_table.csv'), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', default=f'{ROOT}/summary_smafix_all.txt')
    ap.add_argument('--grid', nargs='*', default=[f'{n}={p}' for n, p in DEFAULT_GRIDS.items()],
                    help='NAME=output_grid_dir, NAME matches the summary column `batch`')
    ap.add_argument('--outdir', default=f'{ROOT}/catalog')
    ap.add_argument('--ncpu', type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    grids = dict(g.split('=', 1) for g in args.grid)

    df = load_summary(args.summary)
    bad = df['exit_reason'].astype(str).str.contains('INCOMPLETE|UNKNOWN') | (df['exit_class'] == 'STILLBORN')
    print(f"{len(df)} summary rows; using {int((~bad).sum())} (skipping stillborn/incomplete)")
    df = df[~bad].copy()
    if 'batch' not in df.columns:
        df['batch'] = list(grids)[0]

    index = {b: index_runs(p) for b, p in grids.items()}
    cl_id, cl_rows, tasks, missing = {}, [], [], []
    for r in df.itertuples(index=False):
        rr = r._asdict()
        key = (round(rr['Z_grid'], 8), round(rr['Mcl_grid'], 2), round(rr['r_grid'], 4),
               round(rr['R_grid'], 2), round(rr['z_form_grid'], 4))
        if key not in cl_id:
            cl_id[key] = len(cl_id)
            cl_rows.append((cl_id[key], rr['Z_grid'], rr['Mcl_grid'], rr['r_grid'], rr['R_grid'], rr['z_form_grid']))
        k = int(round(rr['k_cosmo']))
        name = match_run(index[rr['batch']], k, rr['Z_grid'], rr['Mcl_grid'], rr['r_grid'],
                         rr['R_grid'], rr['z_form_grid'])
        path = os.path.join(grids[rr['batch']], name or '_', f'mergers_{name}.txt')
        if name is None or not os.path.exists(path):
            missing.append((rr['batch'], k, key))
            continue
        tasks.append((path, cl_id[key], k))
    print(f"{len(tasks)} mergers files to read, {len(missing)} runs without a matching folder/file")

    t0, parts = time.time(), []
    with Pool(args.ncpu) as pool:
        for i, res in enumerate(pool.imap(read_run, tasks, chunksize=4), 1):
            parts.append(res)
            if i % 100 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} files, {sum(len(p[2]) for p in parts):,} mergers, {time.time()-t0:.0f}s", flush=True)

    cat = dict(
        k=np.concatenate([np.full(len(p[2]), p[0], np.int8) for p in parts]),
        cid=np.concatenate([np.full(len(p[2]), p[1], np.int32) for p in parts]),
        m1=np.concatenate([p[2] for p in parts]), m2=np.concatenate([p[3] for p in parts]),
        mrem=np.concatenate([p[4] for p in parts]), z=np.concatenate([p[5] for p in parts]),
        ch=np.concatenate([p[6] for p in parts]))
    np.savez_compressed(os.path.join(args.outdir, 'mergers_catalog.npz'), **cat)
    pd.DataFrame(cl_rows, columns=['cid', 'Z_grid', 'Mcl_grid', 'r_grid', 'R_grid', 'z_form_grid']).to_csv(
        os.path.join(args.outdir, 'clusters.csv'), index=False)
    write_lookback(args.outdir)
    print(f"\nWritten {args.outdir}: {len(cat['k']):,} mergers from {len(cl_id)} clusters")
    for k in sorted(set(cat['k'].tolist())):
        print(f"  k={k:+d}: {(cat['k'] == k).sum():,} mergers")
    for b, k, key in missing[:10]:
        print("  missing:", b, k, key)


if __name__ == '__main__':
    main()
