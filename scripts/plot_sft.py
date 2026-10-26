"""Plot measured SFT losses and paired development success rates."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, default=Path('reports/sft_v1_training.json'))
    parser.add_argument('--comparison', type=Path, default=Path('reports/sft_v1_comparison.json'))
    parser.add_argument('--svg', type=Path, default=Path('reports/figures/sft_v1.svg'))
    parser.add_argument('--png', type=Path, default=Path('outputs/sft_v1_learning.png'))
    args = parser.parse_args()
    train = json.loads(args.training.read_text())
    comparison = json.loads(args.comparison.read_text())
    if not train['complete']:
        raise ValueError('Plot requires a complete training run')
    rows = train['training_curve']
    average = []
    for i in range(len(rows)):
        window = rows[max(0, i - 4):i + 1]
        average.append(sum(row['train_loss'] * row['completion_tokens'] for row in window)
                       / sum(row['completion_tokens'] for row in window))
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'svg.hashsalt': 'codealign-sft-v1'})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    steps = [row['step'] for row in rows]
    axes[0].plot(steps, [row['train_loss'] for row in rows], color='#9ab7d4', alpha=.65, lw=1, label='Per-update loss')
    axes[0].plot(steps, average, color='#205b96', lw=2, label='5-update token-weighted mean')
    axes[0].set(title='(a) Training loss', xlabel='Optimizer update', ylabel='Completion-token cross entropy',
                xlim=(0, train['planned_steps']), ylim=(0, max(row['train_loss'] for row in rows) * 1.15))
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].text(.02, .03, f"Full train CE: {train['initial_metrics']['train_loss']:.3f} to {train['final_metrics']['train_loss']:.3f}",
                 transform=axes[0].transAxes, fontsize=9)
    validations = train['validation_loss_curve']
    axes[1].plot([row['step'] for row in validations], [row['dev_loss'] for row in validations],
                 color='#b45f16', marker='o', lw=2)
    axes[1].set(title='(b) Fixed development loss', xlabel='Optimizer update', ylabel='Completion-token cross entropy',
                xlim=(0, train['planned_steps']), ylim=(0, max(row['dev_loss'] for row in validations) * 1.2))
    axes[1].text(.04, .06, f"{train['initial_metrics']['dev_loss']:.3f} to {train['final_metrics']['dev_loss']:.3f}",
                 transform=axes[1].transAxes, fontsize=10)
    values = [comparison['baseline_success_rate'] * 100, comparison['sft_success_rate'] * 100]
    bars = axes[2].bar(['Original', 'SFT v1'], values, color=['#7f8a96', '#205b96'], width=.6)
    for bar, count in zip(bars, (comparison['baseline_passed'], comparison['sft_passed'])):
        axes[2].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                     f'{count}/{comparison["tasks"]} ({bar.get_height():.0f}%)', ha='center', fontsize=10)
    axes[2].set(title='(c) Executable repairs', ylabel='All-check success rate (%)', ylim=(0, 100))
    axes[2].text(.5, .90, f"{comparison['transition_counts']['improved']} improved; {comparison['transition_counts']['regressed']} regressed",
                 transform=axes[2].transAxes, ha='center', fontsize=10)
    for axis in axes:
        axis.grid(axis='y', alpha=.2)
        axis.set_axisbelow(True)
    fig.suptitle('CodeAlign: first complete SFT experiment', fontsize=14, x=.04, ha='left')
    fig.text(.04, .025, '34 training tasks / 60 repairs, 2 epochs. Evaluation: 20 development tasks, one greedy attempt each. No final-test claim.', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .92), w_pad=2)
    for path in (args.svg, args.png):
        path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.svg, metadata={'Date': None, 'Creator': f'CodeAlign / Matplotlib {matplotlib.__version__}'})
    args.svg.write_text('\n'.join(line.rstrip() for line in args.svg.read_text().splitlines()) + '\n')
    fig.savefig(args.png, dpi=170)
    plt.close(fig)
    print(f'Saved {args.svg} and {args.png}; Matplotlib {matplotlib.__version__}')


if __name__ == '__main__':
    main()
