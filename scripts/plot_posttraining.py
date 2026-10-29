"""Plot the sealed final results without treating optimization seeds as new tasks."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    path = Path('reports/dpo/results.json')
    result = json.loads(path.read_text())
    if not result['complete'] or not result['all_declared_runs_reported']:
        raise ValueError('Plot requires all frozen experiments')
    names = list(result['conditions'])
    labels = {'strong_dpo': 'Enhanced DPO', 'weak_dpo': 'Weak DPO', 'chosen_sft': 'Continued SFT'}
    colors = {'strong_dpo': '#176b86', 'weak_dpo': '#c17a23', 'chosen_sft': '#7560a2'}
    baseline = result['primary_baseline']['final_passed']
    total = result['primary_baseline']['final_problems']
    if total != 79:
        raise ValueError('Final problem count changed')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'svg.fonttype': 'none', 'svg.hashsalt': 'CodeAlign-DPO-v1',
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.7), gridspec_kw={'width_ratios': [1.1, 1]})
    left, right = axes
    for x, name in enumerate(names):
        values = result['conditions'][name]
        if values['seed_order'] != [42, 7, 2026] or values['problems_per_seed'] != 79:
            raise ValueError('Unexpected optimization seed contract')
        scores = values['final_passed']
        left.bar(x, values['mean_pass_rate'] * 100, color=colors[name], alpha=.25, width=.6)
        for shift, score in zip((-.12, 0, .12), scores):
            left.scatter(x + shift, score / total * 100, s=45, color=colors[name], zorder=3)
        left.text(x, max(scores) / total * 100 + 4, ' / '.join(map(str, scores)), ha='center', fontsize=9)
        delta = values['versus_retained_sft']
        mean = delta['mean_delta_percentage_points']
        lo, hi = delta['paired_problem_bootstrap95_percentage_points']
        right.errorbar(mean, x, xerr=[[max(0, mean - lo)], [max(0, hi - mean)]], fmt='o',
                       markersize=7, capsize=5, color=colors[name], linewidth=2)
    left.axhline(baseline / total * 100, color='#343a40', linestyle='--', linewidth=1.4,
                 label=f'Retained SFT: {baseline}/{total}')
    left.set(xticks=range(len(names)), xticklabels=[labels[n] for n in names], ylim=(0, 100),
             ylabel='All-check repair success (%)', title='A  Final repair outcomes')
    left.legend(loc='upper left', frameon=False)
    left.grid(axis='y', alpha=.15)
    right.axvline(0, color='#555555', linestyle='--', linewidth=1)
    bounds = [v for name in names for v in result['conditions'][name]['versus_retained_sft']['paired_problem_bootstrap95_percentage_points']]
    limit = max(10, max(abs(v) for v in bounds) + 2)
    right.set(yticks=range(len(names)), yticklabels=[labels[n] for n in names],
              xlim=(-limit, limit), xlabel='Change from retained SFT (percentage points)',
              title='B  Paired problem bootstrap: 95% intervals')
    right.invert_yaxis()
    right.grid(axis='x', alpha=.15)
    fig.suptitle('CodeAlign: retained-SFT preference posttraining', fontsize=14, x=.08, ha='left')
    fig.text(.08, .075, 'Dots / counts: optimization seeds 42, 7, 2026 on the SAME 79 problems; bars: three-seed means.', fontsize=9)
    fig.text(.08, .04, 'Intervals resample original problems after averaging seeds within each problem. Derived repairs, not official MBPP pass@1.', fontsize=9)
    fig.subplots_adjust(left=.08, right=.98, top=.84, bottom=.22, wspace=.44)
    destination = Path('reports/figures/dpo_v1.svg')
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = {'Date': None, 'Creator': 'CodeAlign', 'Title': 'Sealed79 preference posttraining',
                'Description': 'Source results SHA256: ' + hashlib.sha256(path.read_bytes()).hexdigest()}
    fig.savefig(destination, metadata=metadata)
    destination.write_text('\n'.join(line.rstrip() for line in destination.read_text().splitlines()) + '\n')
    preview = Path('outputs/dpo_v1_figure.png')
    fig.savefig(preview, dpi=180)
    plt.close(fig)
    report = {'all_declared_conditions_plotted': True, 'original_problems': total,
              'not_237_independent_problems': True, 'results_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'svg_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    Path('reports/dpo/figure_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'figure': str(destination), 'preview': str(preview)}))


if __name__ == '__main__':
    main()
