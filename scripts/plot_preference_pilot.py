"""Plot training-pool outcomes and reasons why prompts cannot yield pairs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    report = json.loads(Path('reports/preference_pilot.json').read_text())
    analysis = json.loads(Path('reports/preference_pilot_analysis.json').read_text())
    prompts = report['per_prompt']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none', 'svg.hashsalt': 'codealign-preference-pilot'})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3), gridspec_kw={'width_ratios': [1.5, 1]})
    positions = list(range(len(prompts)))
    offsets = [0] * len(prompts)
    for status, label, color in [('pass', 'Pass all 6 checks', '#2e7d32'),
                                  ('test_failure', 'Assertion failure', '#b45f16'),
                                  ('runtime_error', 'Runtime error', '#7f8a96')]:
        values = [row['enhanced_grade_counts'].get(status, 0) for row in prompts]
        axes[0].barh(positions, values, left=offsets, color=color, height=.7, label=label)
        offsets = [left + value for left, value in zip(offsets, values)]
    axes[0].set(yticks=positions, yticklabels=[row['task_id'].rsplit('/', 1)[-1] for row in prompts],
                xlabel='Candidate slots per training problem', ylabel='MBPP source-training problem ID',
                title='(a) Candidate outcomes under 6-check grader', xlim=(0, report['protocol']['config']['candidates_per_prompt']))
    axes[0].invert_yaxis()
    axes[0].legend(loc='upper center', bbox_to_anchor=(.5, -.14), ncol=2, frameon=False, fontsize=8)
    reasons = analysis['task_pairability_reasons']
    labels = ['Positive and\nlogic negative', 'No passing\ncandidate', 'No assertion-\nfailing candidate']
    values = [reasons.get(key, 0) for key in ('has_positive_and_logic_negative', 'no_passing_candidate', 'no_assertion_failing_candidate')]
    bars = axes[1].bar(labels, values, color=['#205b96', '#b45f16', '#7f8a96'], width=.65)
    for bar, value in zip(bars, values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, value + .12, str(value), ha='center')
    axes[1].set(title='(b) Can a training problem yield a pair?', ylabel='Problem count', ylim=(0, max(values) + 1.2))
    axes[1].grid(axis='y', alpha=.2)
    axes[1].set_axisbelow(True)
    fig.suptitle('CodeAlign: preference-data feasibility pilot', x=.04, ha='left', fontsize=14)
    fig.text(.04, .025, f"{report['training_tasks']} training problems; {report['completed_candidates']} candidate slots; {report['unique_completed_asts']} within-prompt AST-unique implementations. No DPO training or generalization score.", fontsize=9)
    fig.tight_layout(rect=(0, .12, 1, .93), w_pad=2)
    svg, png = Path('reports/figures/preference_pilot.svg'), Path('outputs/preference_pilot_v1/overview.png')
    svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(svg, metadata={'Date': None, 'Creator': f'CodeAlign / Matplotlib {matplotlib.__version__}'})
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    fig.savefig(png, dpi=170)
    plt.close(fig)
    print(f'Saved {svg} and {png}')


if __name__ == '__main__':
    main()
