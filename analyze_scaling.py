"""
Scaling analysis: final val loss vs compute (6*N*D), best LR per (size, variant).
python analyze_scaling.py --out-dir out --out scaling.png
"""

import os
import json
import glob
import argparse

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def variant_label(model):
    tags = [t for t, key in [('rope', 'rope'), ('rms', 'rmsnorm'), ('swiglu', 'swiglu')]
            if model.get(key)]
    return 'baseline' if not tags else '+'.join(tags)


def load_runs(out_dir):
    #One row per completed run with N, D, compute, lr, val_loss
    rows = []
    for cfg_path in glob.glob(os.path.join(out_dir, '*', 'config.json')):
        run = os.path.dirname(cfg_path)
        summ_path = os.path.join(run, 'summary.json')
        if not os.path.exists(summ_path):
            continue
        with open(cfg_path) as f:
            cfg = json.load(f)
        with open(summ_path) as f:
            summ = json.load(f)
        model = cfg.get('model', {})
        N = cfg.get('n_params_non_embedding')
        D = summ.get('total_tokens')
        val = summ.get('best_val_loss')
        if None in (N, D, val):
            continue
        rows.append({
            'run': os.path.basename(run),
            'variant': variant_label(model),
            'arch': f"L{model.get('n_layer')}_H{model.get('n_head')}_E{model.get('n_embd')}",
            'n_embd': model.get('n_embd'),
            'N': N, 'D': D, 'compute': 6 * N * D,
            'lr': cfg.get('max_lr'), 'val_loss': val,
            'status': summ.get('status'),
        })
    if not rows:
        raise SystemExit(f"no runs with config.json + summary.json found under {out_dir}")
    return pd.DataFrame(rows)


def best_per_size(df):
    """Among the LR sweep, keep the lowest-val-loss run per (variant, arch)."""
    idx = df.groupby(['variant', 'arch'])['val_loss'].idxmin()
    return df.loc[idx].sort_values(['variant', 'N'])


def report_verdict(best):
    """Compare each non-baseline variant to baseline at matched architectures."""
    base = best[best['variant'] == 'baseline'].set_index('arch')
    print("\n=== variant vs baseline (matched size, best LR) ===")
    for variant in sorted(best['variant'].unique()):
        if variant == 'baseline':
            continue
        sub = best[best['variant'] == variant].sort_values('N')
        below = []
        for _, r in sub.iterrows():
            if r['arch'] not in base.index:
                continue
            delta = r['val_loss'] - base.loc[r['arch'], 'val_loss']
            below.append(delta < 0)
            mark = 'below' if delta < 0 else 'ABOVE'
            print(f"  {variant:18s} {r['arch']:16s} "
                  f"val {r['val_loss']:.4f} vs base {base.loc[r['arch'],'val_loss']:.4f} "
                  f"(Δ {delta:+.4f}) -> {mark} baseline")
        if below:
            verdict = ("BELOW baseline at all sizes" if all(below)
                       else "below at some but not all sizes" if any(below)
                       else "NOT below baseline at any size")
            print(f"  => {variant}: {verdict}\n")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out-dir', default='out', help='base dir containing run directories')
    p.add_argument('--out', default='scaling.png', help='output image path')
    args = p.parse_args()

    df = load_runs(args.out_dir)
    best = best_per_size(df)

    print("=== best-LR run per (variant, size) ===")
    cols = ['variant', 'arch', 'N', 'D', 'compute', 'lr', 'val_loss']
    print(best[cols].to_string(index=False,
          formatters={'N': lambda x: f"{x/1e6:.1f}M", 'D': lambda x: f"{x/1e6:.0f}M",
                      'compute': lambda x: f"{x:.2e}", 'lr': lambda x: f"{x:.2e}",
                      'val_loss': lambda x: f"{x:.4f}"}))
    report_verdict(best)

    fig, ax = plt.subplots(figsize=(8, 6))
    # faint: the full LR sweep; bold line+markers: the best-LR frontier
    for variant in sorted(best['variant'].unique()):
        sweep = df[df['variant'] == variant]
        ax.scatter(sweep['compute'], sweep['val_loss'], s=12, alpha=0.25)
        line = best[best['variant'] == variant].sort_values('compute')
        ax.plot(line['compute'], line['val_loss'], marker='o', label=variant)
        for _, r in line.iterrows():
            ax.annotate(f"{r['N']/1e6:.0f}M", (r['compute'], r['val_loss']),
                        textcoords='offset points', xytext=(5, 5), fontsize=8)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('compute  C = 6 N D  (FLOPs)')
    ax.set_ylabel('final val loss')
    ax.set_title('Scaling: val loss vs compute (best LR per size)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"\nsaved {args.out}")


if __name__ == '__main__':
    main()
