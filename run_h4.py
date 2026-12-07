"""Launch the H4 phase study (ResNet-18, CIFAR-100, 30 epochs, four arms per seed).

Works on Windows, Linux and macOS (plain Python, no bash needed). Run from the repository root:

    python run_h4.py --dry-run                 # print every command, train nothing
    python run_h4.py --seeds 1 2 3             # run everything that is missing
    python run_h4.py --seeds 2                 # only seed 2 (split seeds between two machines)

Completed runs are verified and skipped. An incomplete run is never overwritten silently: use
--redo-incomplete to move it aside (to <dir>.incomplete-<timestamp>) and run it again.

Seed 1 SAM and F-SAM were already trained earlier with identical settings (see H4_README.md). To reuse
them instead of retraining, pass their log files:

    python run_h4.py --reuse-sam-log runs/sam_final/log --reuse-fsam-log runs/fsam_final/log
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import evaluate_h4 as h4

SWITCH_EPOCH = h4.SWITCH_EPOCH
# Order within a seed. Seed-major order means every finished seed is a complete, analyzable quartet.
ARM_ORDER = ('early', 'late', 'sam', 'fsam')
ARM_ARGS = {
    'sam': ['--sigma', '0'],
    'fsam': ['--sigma', '1'],
    'early': ['--sigma', '1', '--sigma-phase', 'early', '--switch-epoch', str(SWITCH_EPOCH)],
    'late': ['--sigma', '1', '--sigma-phase', 'late', '--switch-epoch', str(SWITCH_EPOCH)],
}


def command(python, root, arm, seed, data_root=None, log_q=True):
    dst = h4.run_dir(root, arm, seed)
    cmd = [python, '-u', 'train.py', '--datasets', 'CIFAR100', '--arch', 'resnet18',
           '--optimizer', 'FriendlySAM', '--randomseed', str(seed), '--epochs', str(h4.EPOCHS),
           '--batch-size', '128', '--lr', '0.05', '--momentum', '0.9', '--wd', '0.001',
           '--schedule', 'cosine', '--rho', '0.2', '--lmbda', '0.6', '--cutout', '--workers', '4',
           '-p', '200', '--save-dir', str(dst / 'checkpoints'), '--log-dir', str(dst)]
    if log_q:
        cmd.append('--log-q')
    cmd += ARM_ARGS[arm]
    return cmd


def import_log(src, root, arm, seed):
    src = Path(src)
    dst = h4.run_dir(root, arm, seed)
    if (dst / 'log').is_file():
        print(f'SKIP import: {dst / "log"} already exists')
        return
    if not src.is_file():
        sys.exit(f'Cannot import {src}: file not found')
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dst / 'log')
    (dst / 'IMPORTED.txt').write_text(f'Copied from {src}. Same settings as H4 (lr 0.05, cosine, wd 1e-3, rho 0.2, '
                                      f'lambda 0.6, Cutout, 30 epochs, seed {seed}); q was not logged.\n')
    code = h4.check_run(root, arm, seed)
    if code != 0:
        sys.exit(f'Imported log {src} is not a complete {h4.EPOCHS}-epoch run (check code {code}); not using it.')
    print(f'Imported {src} as {arm} seed {seed}')


def keep_awake():
    """Windows only: stop idle sleep while this process runs. Cleared automatically when it exits."""
    if os.name == 'nt':
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # CONTINUOUS | SYSTEM_REQUIRED
        except Exception:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--arms', nargs='+', choices=h4.ARMS, default=list(ARM_ORDER))
    parser.add_argument('--root', default='results/H4_phase')
    parser.add_argument('--device', default='0', help='CUDA_VISIBLE_DEVICES value')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--redo-incomplete', action='store_true')
    parser.add_argument('--no-log-q', action='store_true',
                        help='skip the q diagnostics (about a quarter faster); accuracy and the decision are unaffected')
    parser.add_argument('--reuse-sam-log')
    parser.add_argument('--reuse-fsam-log')
    args = parser.parse_args(argv)
    keep_awake()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        sys.exit('Seeds must be distinct nonnegative integers')

    if not args.dry_run:
        if args.reuse_sam_log:
            import_log(args.reuse_sam_log, args.root, 'sam', 1)
        if args.reuse_fsam_log:
            import_log(args.reuse_fsam_log, args.root, 'fsam', 1)

    todo = []
    for seed in args.seeds:
        for arm in ARM_ORDER:
            if arm not in args.arms:
                continue
            code = h4.check_run(args.root, arm, seed)
            if code == 0:
                print(f'SKIP verified: {arm} seed {seed}')
            elif code == 3:
                todo.append((arm, seed))
            else:
                if args.redo_incomplete:
                    todo.append((arm, seed))
                else:
                    sys.exit(f'Incomplete run: {arm} seed {seed} at {h4.run_dir(args.root, arm, seed)}. '
                             f'Re-run with --redo-incomplete to move it aside and train it again.')
    hours = len(todo) * 0.55
    print(f'H4: {len(todo)} runs to train (about {hours:.1f} h at roughly 54 s per epoch on an RTX 3070 Ti Laptop).')

    if not args.dry_run and todo:
        check = subprocess.run([sys.executable, '-c',
                                'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; '
                                'print("GPU:", torch.cuda.get_device_name(0))'],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.device))
        if check.returncode != 0:
            sys.exit('CUDA is not available; no training started.')

    for arm, seed in todo:
        dst = h4.run_dir(args.root, arm, seed)
        cmd = command(sys.executable, args.root, arm, seed, log_q=not args.no_log_q)
        print(f'RUN H4: {arm} seed {seed}')
        print('  ' + ' '.join(cmd))
        if args.dry_run:
            continue
        if dst.exists():
            moved = dst.with_name(dst.name + f'.incomplete-{int(time.time())}')
            dst.rename(moved)
            print(f'  moved incomplete run to {moved}')
        started = time.time()
        result = subprocess.run(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=args.device))
        code = h4.check_run(args.root, arm, seed)
        if result.returncode != 0 or code != 0:
            sys.exit(f'Run failed or incomplete: {arm} seed {seed} (exit {result.returncode}, check {code}). '
                     f'Fix the cause, then rerun this command; completed runs are skipped.')
        rec = h4.parse_log(dst / 'log')
        print(f'  done in {(time.time() - started) / 60:.1f} min, final test accuracy {h4.final_accuracy(rec):.2f}%')
        try:
            h4.main(['--root', args.root, '--seeds', *map(str, args.seeds)])
        except Exception as exc:  # two workers may write the report at once; never stop training for it
            print(f'  (interim report skipped: {exc})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
