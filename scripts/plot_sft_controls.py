"""Plot fitting separately from held-out development execution success."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    report = json.loads(Path('reports/sft_controls_summary.json').read_text())
    variants = report['variants']
    plt.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'codealign-sft-controls',
                         'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False})
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
    for ax, names, field, total, title in [
        (axes[0], ['base', 'v1', 'v3', 'v4', 'v5'], 'seen', 60, 'Seen training inputs: fitting'),
        (axes[1], list(variants), 'dev', 20, 'Development inputs: repeated tuning'),
    ]:
        counts = [variants[n]['seen_training']['statuses'].get('pass', 0) if field == 'seen'
                  else variants[n]['dev_passed'] for n in names]
        bars = ax.bar(names, [100 * c / total for c in counts], width=.65,
                      color=['#6c7890' if n == 'base' else '#268785' for n in names])
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                    f'{count}/{total}', ha='center', fontsize=11)
        ax.set(ylim=(0, 112), yticks=[0, 25, 50, 75, 100], ylabel='All-check success (%)', title=title)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.17)
        if field == 'dev':
            ax.axhline(70, color='#6c7890', linestyle='--', linewidth=1)
    figure.suptitle('CodeAlign: SFT execution checks', fontsize=15, weight='bold')
    figure.supxlabel('v1 raw; v2 fenced; v3 raw + repair weight; v4 fenced + repair weight; v5 v4 with 8 epochs\n'
                       'One greedy response, six checks. One seed. Independent final test pending.', fontsize=9)
    Path('reports/figures').mkdir(exist_ok=True)
    Path('outputs/figures').mkdir(parents=True, exist_ok=True)
    svg_path = Path('reports/figures/sft_controls.svg')
    figure.savefig(svg_path, metadata={'Date': None})
    svg_path.write_text('\n'.join(line.rstrip() for line in svg_path.read_text().splitlines()) + '\n')
    figure.savefig('outputs/figures/sft_controls.png', dpi=180)
    plt.close(figure)


if __name__ == '__main__':
    main()
