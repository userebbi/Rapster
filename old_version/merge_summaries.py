"""
Merge several make_summary.py outputs into one file.

    python3 merge_summaries.py                    # the five smafix grids, all-7-k filter on each, -> summary_5batch.txt
    python3 merge_summaries.py --complete-only b3 --out merged.txt

For the grids named in --complete-only, keep only physical clusters (same Z, Mcl,
r, R, z_form) that have a valid row at ALL 7 values of k; every row of a cluster
missing some k (timeouts or failures skipped by make_summary) is dropped.
Other grids are copied as they are.

A last column `batch` records which grid each row comes from (the per-grid IDs
restart from 1, so they are not unique in the merged file).
"""
import argparse
import sys
from collections import defaultdict

ROOT = '/mnt/nfs/DataStudents/ilaria.usai/Rapster270'
DEFAULT_NAMES = ['smafix', 'b2', 'b3', 'b4', 'b5']
DEFAULT_PATHS = [f'{ROOT}/grid_fBH099_smafix/output_grid/summary.txt',
                 f'{ROOT}/grid_fBH099_smafix_b2/output_grid/summary.txt',
                 f'{ROOT}/grid_fBH099_smafix_b3/output_grid/summary.txt',
                 f'{ROOT}/grid_fBH099_smafix_b4/output_grid/summary.txt',
                 f'{ROOT}/grid_fBH099_smafix_b5/output_grid/summary.txt']
KEYS = ['Z_grid', 'Mcl_grid', 'r_grid', 'R_grid', 'z_form_grid']
N_K = 7


def read_summary(path):
    with open(path) as f:
        header = f.readline().split()
        names = header[1:] if header and header[0] == '#' else header
        rows = []
        for ln, line in enumerate(f, 2):
            if not line.strip() or line.startswith('#'):
                continue
            p = line.split()
            if len(p) != len(names):
                sys.exit(f"{path}: line {ln} has {len(p)} fields, header has {len(names)}")
            rows.append(p)
    return names, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', nargs='+', default=DEFAULT_PATHS)
    ap.add_argument('--names', nargs='+', default=DEFAULT_NAMES)
    ap.add_argument('--complete-only', nargs='*', default=None,
                    help='names of the inputs to which the all-7-k filter is applied (default: all of them)')
    ap.add_argument('--out', default=f'{ROOT}/summary_5batch.txt')
    args = ap.parse_args()
    if args.complete_only is None:
        args.complete_only = list(args.names)
    if len(args.inputs) != len(args.names):
        sys.exit("--inputs and --names must have the same length")

    header = None
    merged = []
    print(f"{'batch':8s} {'rows in':>8s} {'rows out':>9s} {'clusters out':>13s}")
    for name, path in zip(args.names, args.inputs):
        names, rows = read_summary(path)
        if header is None:
            header = names
        elif names != header:
            sys.exit(f"{path}: header differs from the first file (different make_summary version?)")
        idx = {n: i for i, n in enumerate(names)}
        key = lambda r: tuple(r[idx[k]] for k in KEYS)
        incomplete = lambda r: 'INCOMPLETE' in r[idx['exit_reason']] or r[idx['exit_reason']] == 'UNKNOWN'

        n_in = len(rows)
        dropped = []
        if name in args.complete_only:
            ks, total = defaultdict(set), defaultdict(int)
            for r in rows:
                total[key(r)] += 1
                if not incomplete(r):
                    ks[key(r)].add(round(float(r[idx['k_cosmo']])))
            good = {c for c in total if len(ks[c]) == N_K}
            dropped = [(c, sorted(ks[c]), total[c]) for c in total if c not in good]
            rows = [r for r in rows if key(r) in good]
        print(f"{name:8s} {n_in:8d} {len(rows):9d} {len({key(r) for r in rows}):13d}")
        for c, kk, n in dropped:
            print(f"    dropped: Z={c[0]} Mcl={c[1]} r={c[2]} R={c[3]} zf={c[4]}   "
                  f"valid k: {kk if kk else 'none'} ({n} rows)")
        n_inc = sum(1 for r in rows if incomplete(r))
        if n_inc:
            print(f"    note: {n_inc} rows are RUNNING/INCOMPLETE and were kept "
                  f"(make_summary tags them STILLBORN)")
        merged += [r + [name] for r in rows]

    with open(args.out, 'w') as f:
        f.write('# ' + ' '.join(header + ['batch']) + '\n')
        for r in merged:
            f.write(' '.join(r) + '\n')
    idx = {n: i for i, n in enumerate(header)}
    per_k = defaultdict(int)
    for r in merged:
        per_k[round(float(r[idx['k_cosmo']]))] += 1
    print(f"\nWritten {args.out}: {len(merged)} rows, "
          f"{len({tuple(r[idx[k]] for k in KEYS) for r in merged})} distinct clusters")
    print("rows per k:", dict(sorted(per_k.items())))


if __name__ == '__main__':
    main()
