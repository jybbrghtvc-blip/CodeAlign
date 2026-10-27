"""Show primary, supplemental and pooled confirmation with identical axes."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    report = json.loads(Path('reports/sft_acceptance_summary.json').read_text())
    models, labels = ['base', 's42', 's7', 's2026'], ['Base', 'Seed 42', 'Seed 7', 'Seed 2026']
    plt.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'codealign-sft-acceptance', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    figure, axes = plt.subplots(1, 3, figsize=(13, 4.7), layout='constrained', sharey=True)
    for ax, name, title in zip(axes, ['primary', 'supplemental', 'combined'],
                               ['Original frozen candidates', 'Supplemental coverage', 'Combined confirmation']):
        if name == 'combined':
            data = report['confirmation_combined']
            total = data['base']['tasks']
            counts = [data[m]['passed'] for m in models]
        else:
            data = report['confirmation_partitions'][name]
            total = data['tasks']
            counts = [data['per_model'][m]['passed'] for m in models]
        bars = ax.bar(labels, [100*n/total for n in counts], width=.65,
                      color=['#71809a', '#278c87', '#71aaa5', '#71aaa5'])
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2, f'{count}/{total}', ha='center')
        ax.axhline(100*counts[0]/total, linestyle='--', linewidth=1, color='#71809a', alpha=.8)
        ax.set(title=title, ylim=(0, 112), yticks=[0,25,50,75,100])
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.15)
        ax.tick_params(axis='x', labelrotation=20)
    axes[0].set_ylabel('Problems passing all checks (%)')
    figure.suptitle('SFT acceptance: confirm gains and retain regressions', fontsize=15, weight='bold')
    figure.supxlabel('Frozen before confirmation outputs. Same 20 questions reused by all models; 19 semantic families.\n'
                       'One greedy response per question; internal confirmation, no statistical-significance claim.', fontsize=9)
    path = Path('reports/figures/sft_acceptance.svg')
    figure.savefig(path, metadata={'Date': None})
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    figure.savefig('outputs/figures/sft_acceptance.png', dpi=180)
    plt.close(figure)


if __name__ == '__main__':
    main()
