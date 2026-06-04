"""
Plot and compare metrics across one or more runs.

Reads each run metrics.jsonl (written by train.py) and draws val loss,
perplexity, throughput and MFU vs step, overlaying every run for comparison

Prints the per-run summary.json as a table

Usage:
- python plot.py out/L6_H8_E512_*  #specific runs (shell glob)
- python plot.py --all out #every run under out/*
- python plot.py out/runA out/runB --out cmp.png #custom output path
"""

import os
import json
import glob
import argparse

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def find_runs(paths, all_under):
    if all_under:
        paths = sorted(glob.glob(os.path.join(all_under, '*')))
    runs = [p for p in paths if os.path.isfile(os.path.join(p, 'metrics.jsonl'))]
    if not runs:
        raise SystemExit("no runs with metrics.jsonl found")
    return runs


def print_summary_table(runs):
    rows = []
    for r in runs:
        path = os.path.join(r, 'summary.json')
        if os.path.exists(path):
            with open(path) as f:
                s = json.load(f)
            rows.append({
                'run': os.path.basename(r),
                'step': s.get('step'),
                'best_val': s.get('best_val_loss'),
                'best_ppl': s.get('best_perplexity'),
                'tok/s': s.get('mean_tok_per_sec'),
                'mfu': s.get('mean_mfu'),
                'status': s.get('status'),
            })
    if rows:
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.3g}"))


#(column in metrics.jsonl, row kind, axis title, y-scale)
PANELS = [
    ('val_loss', 'eval', 'val loss', 'linear'),
    ('perplexity', 'eval', 'perplexity', 'log'),
    ('tok_per_sec', 'train', 'throughput (tok/s)', 'linear'),
    ('mfu', 'train', 'MFU', 'linear'),
]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='*', help='run directories to plot')
    p.add_argument('--all', dest='all_under', default=None,
                   help='plot every run directory under this base dir')
    p.add_argument('--out', default='metrics.png', help='output image path')
    args = p.parse_args()

    runs = find_runs(args.runs, args.all_under)
    print(f"plotting {len(runs)} run(s):")
    for r in runs:
        print(f"  {r}")
    print()
    print_summary_table(runs)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for r in runs:
        df = pd.read_json(os.path.join(r, 'metrics.jsonl'), lines=True)
        label = os.path.basename(r)
        for ax, (col, kind, title, scale) in zip(axes.flat, PANELS):
            sub = df[df['kind'] == kind]
            if col not in sub or sub[col].dropna().empty:
                continue
            sub = sub.dropna(subset=[col])
            ax.plot(sub['step'], sub[col], label=label, marker='.', ms=3)
            ax.set_title(title)
            ax.set_xlabel('step')
            ax.set_yscale(scale)
            ax.grid(True, alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"\nsaved {args.out}")


if __name__ == '__main__':
    main()
