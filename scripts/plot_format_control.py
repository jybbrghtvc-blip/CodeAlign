"""Plot measured execution outcomes and learning curve for the format control."""

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    control = json.loads(Path('reports/sft_v2_format_control.json').read_text())
    training = json.loads(Path('reports/sft_v2_format_training.json').read_text())
    models = control['model_results']
    labels = ['Original', 'SFT v1\nraw target', 'SFT v2\nfenced target']
    colors = ['#7f8a96', '#b45f16', '#205b96']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'svg.hashsalt': 'codealign-format-control'})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    bars = axes[0].bar(labels, [row['success_rate'] * 100 for row in models], color=colors, width=.65)
    for bar, row in zip(bars, models):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3, f"{row['passed']}/{row['tasks']}", ha='center')
    axes[0].set(title='(a) Single-attempt repair success', ylabel='All-check success rate (%)', ylim=(0, 100))
    counts = [len(row['confirmed_import_name_errors']) for row in models]
    bars = axes[1].bar(labels, counts, color=colors, width=.65)
    for bar, count in zip(bars, counts):
        axes[1].text(bar.get_x() + bar.get_width() / 2, count + .1, str(count), ha='center')
    axes[1].set(title='(b) Import-related NameError tasks', ylabel='Task count', ylim=(0, 3.8), yticks=[0, 1, 2, 3])
    curve = training['training_curve']
    average = []
    for i in range(len(curve)):
        window = curve[max(0, i - 4):i + 1]
        average.append(sum(row['train_loss'] * row['completion_tokens'] for row in window) / sum(row['completion_tokens'] for row in window))
    steps = [row['step'] for row in curve]
    axes[2].plot(steps, [row['train_loss'] for row in curve], color='#9ab7d4', alpha=.65, lw=1, label='Per-update loss')
    axes[2].plot(steps, average, color='#205b96', lw=2, label='5-update token-weighted mean')
    axes[2].set(title='(c) SFT v2 learning curve', xlabel='Optimizer update', ylabel='Fenced-target cross entropy',
                xlim=(0, training['planned_steps']), ylim=(0, max(row['train_loss'] for row in curve) * 1.15))
    axes[2].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.grid(axis='y', alpha=.2)
        axis.set_axisbelow(True)
    fig.suptitle('CodeAlign: training-target format control', fontsize=14, x=.04, ha='left')
    budget = control['budget']
    fig.text(.04, .03, f"Same 34 training tasks / 60 repairs / 60 updates. Target tokens: {budget['v1_completion_tokens']:,} vs {budget['v2_completion_tokens']:,}. Evaluation: 20 development tasks, one seed.", fontsize=9)
    fig.tight_layout(rect=(0, .09, 1, .92), w_pad=2)
    svg = Path('reports/figures/sft_v2_format_control.svg')
    png = Path('outputs/sft_v2_format_control.png')
    svg.parent.mkdir(parents=True, exist_ok=True)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg, metadata={'Date': None, 'Creator': f'CodeAlign / Matplotlib {matplotlib.__version__}'})
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    fig.savefig(png, dpi=170)
    plt.close(fig)
    print(f'Saved {svg} and {png}')


if __name__ == '__main__':
    main()
