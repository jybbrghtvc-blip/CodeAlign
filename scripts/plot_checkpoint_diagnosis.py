"""Plot observed checkpoint diagnostics without selecting or training a model."""

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    report = json.loads(Path('reports/sft_v1_checkpoint_diagnosis.json').read_text())
    rows = report['checkpoints']
    steps = [row['step'] for row in rows]
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'svg.hashsalt': 'codealign-checkpoint-diagnosis'})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    rates = [100 * row['success_rate'] for row in rows]
    axes[0].plot(steps, rates, color='#205b96', marker='o', lw=2)
    axes[0].axhline(rates[0], color='#7f8a96', ls='--', lw=1, label='Original model')
    for step, row, rate in zip(steps, rows, rates):
        axes[0].annotate(f"{row['passed']}/{row['tasks']}", (step, rate), xytext=(0, 9),
                         textcoords='offset points', ha='center', fontsize=9)
    axes[0].set(title='(a) Single-attempt repair success', xlabel='Optimizer updates',
                ylabel='All-check success rate (%)', ylim=(0, 100), xlim=(-4, 64), xticks=steps)
    axes[0].legend(frameon=False, fontsize=8, loc='lower right')
    axes[1].plot(steps, [row['dev_teacher_forced_loss'] for row in rows], color='#b45f16', marker='o', lw=2)
    axes[1].set(title='(b) Teacher-forced development loss', xlabel='Optimizer updates',
                ylabel='Completion-token cross entropy', ylim=(0, .75), xlim=(-4, 64), xticks=steps)
    counts = [len(row['confirmed_import_name_errors']) for row in rows]
    bars = axes[2].bar([str(step) for step in steps], counts, width=.65, color='#b45f16')
    for bar, count in zip(bars, counts):
        axes[2].text(bar.get_x() + bar.get_width() / 2, count + .08, str(count), ha='center')
    axes[2].set(title='(c) Import-related NameError tasks', xlabel='Optimizer updates',
                ylabel='Failed tasks (3 import-bearing tasks)', ylim=(0, 3.7), yticks=[0, 1, 2, 3])
    for axis in axes:
        axis.grid(axis='y', alpha=.2)
        axis.set_axisbelow(True)
    fig.suptitle('CodeAlign: post-hoc checkpoint diagnosis', fontsize=14, x=.04, ha='left')
    fig.text(.04, .025, 'Same 20 development tasks and decoding protocol. No new training; the preselected step-60 result remains 13/20.', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .92), w_pad=2)
    svg = Path('reports/figures/sft_v1_checkpoint_diagnosis.svg')
    png = Path('outputs/sft_v1_checkpoint_diagnosis.png')
    svg.parent.mkdir(parents=True, exist_ok=True)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg, metadata={'Date': None, 'Creator': f'CodeAlign / Matplotlib {matplotlib.__version__}'})
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    fig.savefig(png, dpi=170)
    plt.close(fig)
    print(f'Saved {svg} and {png}')


if __name__ == '__main__':
    main()
