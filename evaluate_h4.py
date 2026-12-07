"""H4 analysis: phase study of F-SAM's advantage over SAM (CIFAR-100, ResNet-18, 30 epochs).

Arms (all use the FriendlySAM optimizer class, so the only difference is sigma per epoch):
    sam    sigma = 0 in every epoch (identical perturbation to SAM; m is still tracked)
    fsam   sigma = 1 in every epoch
    early  sigma = 1 before the switch epoch, 0 afterwards
    late   sigma = 0 before the switch epoch, 1 afterwards

Primary effect for seed i:   D(i) = [acc(early) - acc(sam)] - [acc(late) - acc(sam)] = acc(early) - acc(late)
Positive D means F-SAM during the first half of training recovers more than F-SAM during the second half.
Reads training logs only; it never trains and never touches the test set again.
"""
import argparse
import csv
import json
import math
import re
import ast
import sys
from pathlib import Path

ARMS = ('sam', 'fsam', 'early', 'late')
EPOCHS = 30
SWITCH_EPOCH = 15


def run_dir(root, arm, seed):
    return Path(root) / arm / f'seed{seed}'


def _last_array(text, name):
    found = re.findall(r'^%s:\s*(\[.*?\])\s*$' % re.escape(name), text, re.M)
    return ast.literal_eval(found[-1]) if found else None


def parse_log(path):
    """Return a dict with final arrays from a train.py log, or None if the log does not exist."""
    path = Path(path)
    if not path.is_file():
        return None
    text = path.read_text(errors='ignore')
    return {
        'test_err': _last_array(text, 'test err'),
        'test_loss': _last_array(text, 'test loss'),
        'train_loss': _last_array(text, 'train loss'),
        'q_share': _last_array(text, 'q share'),
        'sigma': _last_array(text, 'sigma per epoch'),
        'time': _last_array(text, 'time'),
        'imported': (path.parent / 'IMPORTED.txt').is_file(),
    }


def check_run(root, arm, seed, epochs=EPOCHS):
    """0 complete, 3 missing, 4 incomplete or invalid."""
    d = run_dir(root, arm, seed)
    if not (d / 'log').is_file():
        return 3
    rec = parse_log(d / 'log')
    if rec['test_err'] is None or len(rec['test_err']) != epochs or rec['time'] is None:
        return 4
    return 0


def final_accuracy(rec):
    return (1.0 - rec['test_err'][-1]) * 100.0


def collect(root, seeds, epochs=EPOCHS):
    records = {}
    for seed in seeds:
        for arm in ARMS:
            if check_run(root, arm, seed, epochs) == 0:
                records[(arm, seed)] = parse_log(run_dir(root, arm, seed) / 'log')
    return records


def seed_effects(records, seeds):
    rows = []
    for seed in seeds:
        have = {arm: records.get((arm, seed)) for arm in ARMS}
        complete = all(v is not None for v in have.values())
        row = {'seed': seed, 'complete': complete}
        if complete:
            acc = {arm: final_accuracy(have[arm]) for arm in ARMS}
            row.update({f'acc_{arm}': acc[arm] for arm in ARMS})
            row['G_fsam_minus_sam'] = acc['fsam'] - acc['sam']
            row['E_early_minus_sam'] = acc['early'] - acc['sam']
            row['L_late_minus_sam'] = acc['late'] - acc['sam']
            row['D_early_minus_late'] = acc['early'] - acc['late']
        rows.append(row)
    return rows


def t_critical_975(df):
    from scipy import stats
    return float(stats.t.ppf(0.975, df))


def summarize(rows):
    done = [r for r in rows if r['complete']]
    n = len(done)
    out = {'seeds_requested': len(rows), 'seeds_complete': n}
    if n == 0:
        out.update(decision='pending', note='No seed has all four arms complete.')
        return out
    for key in ('G_fsam_minus_sam', 'E_early_minus_sam', 'L_late_minus_sam', 'D_early_minus_late'):
        values = [r[key] for r in done]
        out[f'mean_{key}'] = sum(values) / n
    d = [r['D_early_minus_late'] for r in done]
    mean_d = sum(d) / n
    sd = math.sqrt(sum((x - mean_d) ** 2 for x in d) / (n - 1)) if n > 1 else None
    out['sd_D'] = sd
    out['interval95'] = None
    if n >= 3 and sd and sd > 0:
        half = t_critical_975(n - 1) * sd / math.sqrt(n)
        out['interval95'] = [mean_d - half, mean_d + half]
    # Gate: does F-SAM beat SAM at all in this protocol?
    g = [r['G_fsam_minus_sam'] for r in done]
    out['gate_seeds_with_positive_G'] = sum(1 for x in g if x > 0)
    if out['interval95'] is not None:
        lo, hi = out['interval95']
        out['decision'] = 'supported' if lo > 0 else 'opposed' if hi < 0 else 'inconclusive'
    else:
        # Fewer than three seeds, or zero SD: descriptive only.
        out['decision'] = 'preliminary_support' if mean_d > 0 else 'not_supported'
    return out


def write_csv(path, rows, fields):
    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def figures(records, seeds, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'sam': '#555555', 'fsam': '#d62728', 'early': '#1f77b4', 'late': '#2ca02c'}
    # Final-epoch accuracy by arm
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, arm in enumerate(ARMS):
        vals = [final_accuracy(records[(arm, s)]) for s in seeds if (arm, s) in records]
        ax.scatter([i] * len(vals), vals, color=colors[arm], s=40)
        if vals:
            ax.hlines(sum(vals) / len(vals), i - 0.25, i + 0.25, color=colors[arm])
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels(['SAM', 'F-SAM', 'F-SAM then SAM', 'SAM then F-SAM'], rotation=15)
    ax.set_ylabel('Final test accuracy (%)')
    ax.set_title('H4: final accuracy by arm (dots = seeds, line = mean)')
    fig.tight_layout()
    fig.savefig(Path(outdir) / 'H4_final_accuracy.png', dpi=160)
    plt.close(fig)
    # Test accuracy curves
    fig, ax = plt.subplots(figsize=(7, 4))
    for arm in ARMS:
        curves = [[(1 - e) * 100 for e in records[(arm, s)]['test_err']] for s in seeds if (arm, s) in records]
        if curves:
            mean = [sum(c[i] for c in curves) / len(curves) for i in range(len(curves[0]))]
            ax.plot(range(len(mean)), mean, label=arm, color=colors[arm])
    ax.axvline(SWITCH_EPOCH, color='black', linestyle=':', linewidth=1)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test accuracy (%), mean over seeds')
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(outdir) / 'H4_test_curves.png', dpi=160)
    plt.close(fig)
    # q curves (secondary evidence)
    # Only seeds where all four arms logged q are used, so every curve averages the same seeds.
    have_q = {k: v for k, v in records.items() if v.get('q_share')}
    q_seeds = [s for s in seeds if all((arm, s) in have_q for arm in ARMS)]
    if q_seeds:
        fig, ax = plt.subplots(figsize=(7, 4))
        for arm in ARMS:
            curves = [have_q[(arm, s)]['q_share'] for s in q_seeds]
            if curves:
                mean = [sum(c[i] for c in curves) / len(curves) for i in range(len(curves[0]))]
                ax.plot(range(len(mean)), mean, label=arm, color=colors[arm])
        ax.axvline(SWITCH_EPOCH, color='black', linestyle=':', linewidth=1)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('q = <g, m> / |g|^2 (full-gradient share)')
        ax.legend()
        fig.tight_layout()
        fig.savefig(Path(outdir) / 'H4_q_curves.png', dpi=160)
        plt.close(fig)
    return q_seeds


def fmt(x, nd=3, signed=True):
    if x is None:
        return 'n/a'
    return f'{x:+.{nd}f}' if signed else f'{x:.{nd}f}'


def write_report(path, rows, summary, records, plots, q_plot):
    lines = []
    w = lines.append
    w('# H4: when does F-SAM help? An early-versus-late phase study\n')
    w('> **H4:** For ResNet-18 trained on CIFAR-100 for 30 epochs, applying F-SAM only during the first 15 epochs '
      '(then plain SAM) retains more of the gain over SAM than applying it only during the last 15 epochs.\n')
    w('## Conclusion\n')
    decision = summary['decision']
    labels = {
        'pending': 'Pending: no seed has all four arms complete.',
        'preliminary_support': 'Preliminary descriptive support for H4 (fewer than three usable seeds).',
        'not_supported': 'H4 is not supported by the observed effect.',
        'supported': 'H4 is supported: the 95% interval for D lies above zero.',
        'opposed': 'H4 is opposed: the 95% interval for D lies below zero.',
        'inconclusive': 'Inconclusive: the 95% interval for D spans zero.',
    }
    w(f'**{labels[decision]}**\n')
    if summary['seeds_complete']:
        w(f"Seeds with all four arms complete: {summary['seeds_complete']} of {summary['seeds_requested']}. "
          f"Mean D (early minus late): **{fmt(summary['mean_D_early_minus_late'])} pp**"
          + (f", sample SD {summary['sd_D']:.3f}" if summary.get('sd_D') is not None else '')
          + (f", 95% interval [{summary['interval95'][0]:+.3f}, {summary['interval95'][1]:+.3f}]" if summary.get('interval95') else '')
          + '.\n')
        w(f"Gate check: F-SAM beat SAM in {summary['gate_seeds_with_positive_G']} of {summary['seeds_complete']} complete seeds "
          f"(mean gain {fmt(summary['mean_G_fsam_minus_sam'])} pp). If F-SAM does not beat SAM here, the premise of H4 fails regardless of D.\n")
    w('## Measured results\n')
    w('| Seed | SAM | F-SAM | F-SAM then SAM | SAM then F-SAM | G = F-SAM - SAM | E = early - SAM | L = late - SAM | D = early - late |')
    w('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for r in rows:
        if r['complete']:
            w(f"| {r['seed']} | {r['acc_sam']:.2f} | {r['acc_fsam']:.2f} | {r['acc_early']:.2f} | {r['acc_late']:.2f} | "
              f"{fmt(r['G_fsam_minus_sam'], 2)} | {fmt(r['E_early_minus_sam'], 2)} | {fmt(r['L_late_minus_sam'], 2)} | {fmt(r['D_early_minus_late'], 2)} |")
        else:
            w(f"| {r['seed']} | pending | pending | pending | pending | n/a | n/a | n/a | n/a |")
    w('\nAccuracies are final-epoch CIFAR-100 test accuracy in %; differences are percentage points. '
      'Pending cells are not zero.\n')
    imported = sorted(f'{a} seed {s}' for (a, s), v in records.items() if v.get('imported'))
    if imported:
        w(f"Imported logs (earlier SAM/F-SAM runs with the same settings, see the README): {', '.join(imported)}.\n")
    done = [r for r in rows if r['complete']]
    if done and summary['mean_G_fsam_minus_sam'] > 0:
        g, e, l = (summary['mean_G_fsam_minus_sam'], summary['mean_E_early_minus_sam'], summary['mean_L_late_minus_sam'])
        pos = sum(1 for r in done if r['D_early_minus_late'] > 0)
        w('## Reading the results (descriptive)\n')
        w(f"Averaged over {len(done)} complete seed(s), F-SAM only in the first half kept {e / g:.0%} of the full F-SAM gain over SAM, "
          f"and F-SAM only in the second half kept {l / g:.0%}. D was positive in {pos} of {len(done)} seeds. "
          f"These are descriptive summaries, not tests: the decision above rests only on the interval for D.\n")
    if plots:
        w('![H4_final_accuracy.png](reports/h4_phase/H4_final_accuracy.png)\n')
        w('![H4_test_curves.png](reports/h4_phase/H4_test_curves.png)\n')
    if q_plot:
        seeds_txt = ', '.join(str(s) for s in q_plot)
        w('![H4_q_curves.png](reports/h4_phase/H4_q_curves.png)\n')
        w(f"Figure: full-gradient share q per epoch, mean over seed(s) {seeds_txt}, the seeds where all four arms logged it. "
          'Runs of the other seeds were launched without `--log-q` to save time; logging does not change any update. '
          'q is descriptive evidence only and is not part of the decision.\n')
    w('## Limits\n')
    w('One architecture, one dataset and 30 epochs. Phase and learning rate are confounded: the second half also has the '
      'smaller learning rates of the cosine schedule. The test set is evaluated every epoch by the inherited trainer; only the '
      'final epoch is used and nothing was tuned on it. The seed-1 SAM/F-SAM gap that motivated H4 was seen before this study was '
      'written, so the premise is exploratory in origin. Seeds are the statistical unit; arms within a seed are not independent '
      'replications. An interval needs at least three complete seeds with nonzero sample SD.\n')
    Path(path).write_text('\n'.join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default='results/H4_phase')
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--output-dir', default='reports/h4_phase')
    parser.add_argument('--report', default='H4_REPORT.md')
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--check-run', action='store_true', help='audit one run: exit 0 complete, 3 missing, 4 incomplete')
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args(argv)
    if args.check_run:
        code = check_run(args.root, args.arm, args.seeds[0], args.epochs)
        return code
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    records = collect(args.root, args.seeds, args.epochs)
    rows = seed_effects(records, args.seeds)
    summary = summarize(rows)
    run_rows = [{'arm': a, 'seed': s, 'final_accuracy': final_accuracy(v), 'imported': v['imported']}
                for (a, s), v in sorted(records.items())]
    write_csv(outdir / 'run_results.csv', run_rows, ['arm', 'seed', 'final_accuracy', 'imported'])
    write_csv(outdir / 'seed_results.csv', rows, ['seed', 'complete', 'acc_sam', 'acc_fsam', 'acc_early', 'acc_late',
                                                  'G_fsam_minus_sam', 'E_early_minus_sam', 'L_late_minus_sam', 'D_early_minus_late'])
    (outdir / 'summary.json').write_text(json.dumps(summary, indent=2))
    plots = False
    q_plot = []
    if not args.no_plots and records:
        q_plot = figures(records, args.seeds, outdir)
        plots = True
    write_report(args.report, rows, summary, records, plots, q_plot)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
