"""
Re-run every FAILED simulation of one or more Rapster grids, one at a time.

    python3 rerun_failed.py                      # the three smafix grids
    python3 rerun_failed.py --grids DIR [DIR ..] # other grids
    python3 rerun_failed.py --dry-run            # only print what would run

For each <grid>/output_grid/<tag>.FAILED the run_cluster command is rebuilt from
the directory tag (k, Z, Mcl, r, R, z_form; N = Mcl/0.586 and n_c = 0.53*N/r^3,
the same formulas used for the grid) and run ALONE in a scratch directory.
Only if it reaches "END OF SIMULATION" the .FAILED folder is replaced by the new
output; a run that fails again leaves the original .FAILED folder untouched.
TIMEOUT folders are ignored.

Caveat: the tag rounds the parameters (Mcl to 3 significant figures, r to 3
decimals, R to 1 decimal ...), so a rebuilt run differs from the grid run by
about 0.1% in its initial conditions. Recovered runs are equivalent draws, not
bit-identical repeats.

Run it inside the Rapster virtualenv (it imports rapster to report fBH_max).
"""
import argparse
import glob
import inspect
import os
import shutil
import subprocess
import sys
import time

M_AVG = 0.586
ROOT = '/mnt/nfs/DataStudents/ilaria.usai/Rapster270'
DEFAULT_GRIDS = [f'{ROOT}/grid_fBH099_smafix',
                 f'{ROOT}/grid_fBH099_smafix_b2',
                 f'{ROOT}/grid_fBH099_smafix_b3']


def _to_text(x):
    if x is None:
        return ''
    if isinstance(x, bytes):
        return x.decode('utf-8', errors='replace')
    return x


def parse_tag(tag):
    p = tag.split('_')
    return (float(p[0][1:]), float(p[1][1:]), float(p[2][3:]),
            float(p[3][1:]), float(p[4][1:]), float(p[5][2:]))   # k Z Mcl r R zf


def build_cmd(tag, outdir, seed, tmax):
    k, Z, Mcl, r, R, zf = parse_tag(tag)
    N = int(round(Mcl / M_AVG))
    n = 0.53 * N / r**3
    return [sys.executable, '-m', 'rapster.run_cluster',
            '-Z', f'{Z:.6g}', '-N', str(N), '-r', f'{r:.6g}', '-n', f'{n:.6e}',
            '-R', f'{R:.6g}', '-z', f'{zf:.6f}', '-k', f'{k:g}', '-S', str(seed),
            '-tM', f'{tmax:.1f}', '-P', '0', '-Hi', '0', '-BOi', '0',
            '-RF', outdir, '-MF', f'mergers_{tag}', '-EF', f'evolution_{tag}']


def env_report(expect_fbh, force):
    try:
        import rapster.constants as C
        import rapster.cluster_evolution as CE
    except Exception as e:
        sys.exit(f"Cannot import rapster ({e}). Activate the Rapster virtualenv first.")
    src = inspect.getsource(CE.update_cluster)
    guard = any(s in src for s in ('rh <= 0', 'rh<=0', 'rh < 0', 'rh<0'))
    print(f"fBH_max = {C.fBH_max}   |   guard on rh<=0 in update_cluster: {'YES' if guard else 'no'}")
    if abs(C.fBH_max - expect_fbh) > 1e-9 and not force:
        sys.exit(f"fBH_max is {C.fBH_max}, expected {expect_fbh}. Fix constants.py or pass --force.")


def is_complete(log_path):
    try:
        return 'END OF SIMULATION' in open(log_path).read()
    except OSError:
        return False


def last_error(err):
    lines = [l for l in err.strip().splitlines() if l.strip()]
    hits = [l for l in lines if 'Error' in l]
    return (hits[-1] if hits else (lines[-1] if lines else 'no stderr')).strip()


def run_one(tag, failed_dir, args):
    final_dir = failed_dir[:-len('.FAILED')]
    tmp = os.path.join(args.tmpdir, tag)
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(args.tmpdir, exist_ok=True)
    cmd = build_cmd(tag, tmp, args.seed, args.tmax)
    t0 = time.time()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
        code, out, err = res.returncode, _to_text(res.stdout), _to_text(res.stderr)
    except subprocess.TimeoutExpired as e:
        code, out, err = -1, _to_text(e.stdout), _to_text(e.stderr) + '\nTimeoutExpired'
    dt = time.time() - t0
    ok = code == 0 and is_complete(os.path.join(tmp, 'log.txt'))
    with open(os.path.join(args.tmpdir, f'{tag}.log'), 'w') as f:
        f.write(out + '\n--- STDERR ---\n' + err)
    if ok:
        with open(os.path.join(tmp, f'proc_{tag}.log'), 'w') as f:
            f.write(out + ('\n--- STDERR ---\n' + err if err.strip() else ''))
        shutil.rmtree(final_dir, ignore_errors=True)
        shutil.rmtree(failed_dir)
        shutil.move(tmp, final_dir)
        return True, dt, 'recovered'
    return False, dt, last_error(err)


def find_failed(grid):
    gd = os.path.join(grid, 'output_grid')
    gd = gd if os.path.isdir(gd) else grid
    return sorted(d for d in glob.glob(os.path.join(gd, '*.FAILED')) if os.path.isdir(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grids', nargs='+', default=DEFAULT_GRIDS)
    ap.add_argument('--seed', type=int, default=12345)
    ap.add_argument('--tmax', type=float, default=13800.0)
    ap.add_argument('--timeout', type=float, default=None, help='seconds per run (default: none)')
    ap.add_argument('--tmpdir', default='/tmp/rerun_failed')
    ap.add_argument('--expect-fbh', type=float, default=0.99)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    env_report(args.expect_fbh, args.force)
    jobs = [(g, d) for g in args.grids for d in find_failed(g)]
    print(f"{len(jobs)} FAILED folders found in {len(args.grids)} grid(s)\n")
    if args.dry_run:
        for g, d in jobs:
            tag = os.path.basename(d)[:-len('.FAILED')]
            print(' '.join(build_cmd(tag, '/tmp/x/' + tag, args.seed, args.tmax)))
        return

    rec, bad = [], []
    for i, (g, d) in enumerate(jobs, 1):
        tag = os.path.basename(d)[:-len('.FAILED')]
        ok, dt, msg = run_one(tag, d, args)
        print(f"[{i}/{len(jobs)}] {'OK    ' if ok else 'FAILED'} {dt:7.1f}s  {tag}"
              + ('' if ok else f'\n           {msg}'), flush=True)
        (rec if ok else bad).append(tag)

    print(f"\nRecovered: {len(rec)}   still failed: {len(bad)}")
    if bad:
        print("Still failed (original .FAILED folders kept; new logs in "
              f"{args.tmpdir}/<tag>.log):")
        for t in bad:
            print('  ', t)


if __name__ == '__main__':
    main()
