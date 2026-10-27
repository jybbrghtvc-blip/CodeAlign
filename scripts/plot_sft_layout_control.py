"""Plot the frozen pilot results without implying significance or final testing."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    report = json.loads(Path('reports/sft_v7_layout_control.json').read_text())
    comparisons = [report['development_vs_original'], report['development_vs_v5'], report['development_vs_v6']]
    counts = [x['baseline_passed'] for x in comparisons] + [comparisons[0]['sft_passed']]
    labels = ['Original model', 'v5\n34 tasks, source layout', 'v6\n49 tasks, source layout', 'v7\n49 tasks, uniform layout']
    plt.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'codealign-source-layout', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    figure, ax = plt.subplots(figsize=(9, 5.2), layout='constrained')
    bars = ax.bar(labels, counts, width=.6, color=['#687b9a', '#9ca7b5', '#9ca7b5', '#258a86'])
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, count + .35, f'{count}/20', ha='center', weight='bold')
    ax.set(ylim=(0, 20.5), yticks=[0, 5, 10, 15, 20], ylabel='Problems passing all six checks',
           title='Source-layout SFT control: development pilot')
    ax.axhline(counts[0], linestyle='--', linewidth=1, color='#687b9a', alpha=.7)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.15)
    figure.supxlabel('v5/v6/v7: 240 optimizer updates. v6/v7: same data, sample order and learning rates.\n'
                       'One seed; 20 repeatedly inspected development tasks; independent final test pending.', fontsize=9)
    path = Path('reports/figures/sft_source_layout.svg')
    figure.savefig(path, metadata={'Date': None})
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines()) + '\n')
    figure.savefig('outputs/figures/sft_source_layout.png', dpi=180)
    plt.close(figure)


if __name__ == '__main__':
    main()
