"""Plot all main development controls and the two separately reported confirmations."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    report = json.loads(Path('reports/sft_improvement_summary.json').read_text())
    dev = json.loads(Path('reports/edit_sft/development_summary.json').read_text())
    plt.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'codealign-sft-improvement-v2',
                         'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.3), layout='constrained')
    labels = ['Base', 'Module240', 'LowLR240', 'A480', 'B480', 'C480', 'D480']
    counts = [24] + [dev['candidates'][k]['development_successes'] for k in
                      ('module240', 'lowlr240', 'A_old480', 'B_coverage480', 'C_coverage480', 'D_coverage480')]
    bars = axes[0].bar(labels, [100*c/40 for c in counts], color=['#71809a']+['#9bbdb8']*4+['#157f78','#9bbdb8'])
    for bar, c in zip(bars, counts):
        axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+2, f'{c}/40', ha='center', fontsize=9)
    axes[0].set_title('Development controls: repeated selection data')
    axes[0].tick_params(axis='x', labelrotation=30)
    axes[0].set_ylabel('Problems passing all retained checks (%)')
    fresh = report['fresh_in_distribution_confirmation']
    transfer = report['quixbugs_transfer']
    data = [('Fresh derived repairs', fresh['unique_tasks'], fresh['baseline_passed'], fresh['three_seed_passed_counts']),
            ('QuixBugs transfer', 40, transfer['baseline_passed'], [report['per_seed'][str(s)]['external']['candidate_passed'] for s in (42,7,2026)])]
    for index, (label, n, base, seeds) in enumerate(data):
        xs = [index-.15, index+.15]
        mean = sum(seeds)/3
        values = [100*base/n, 100*mean/n]
        axes[1].bar(xs, values, width=.28, color=['#71809a','#157f78'], label=None)
        axes[1].errorbar(xs[1], values[1], yerr=[[100*(mean-min(seeds))/n],[100*(max(seeds)-mean)/n]],
                         fmt='none', color='#254b48', capsize=5)
        axes[1].text(xs[0], values[0]+3, f'{base}/{n}', ha='center')
        axes[1].text(xs[1], values[1]+5, f'{values[1]:.1f}%\n{seeds[0]}/{seeds[1]}/{seeds[2]} of {n}', ha='center', fontsize=9)
    axes[1].set_xticks([0,1], [d[0] for d in data])
    axes[1].set_title('Frozen recipe: separate external distributions')
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color='#71809a',label='Base'),Patch(color='#157f78',label='SFT mean of 3 seeds')], loc='upper right', frameon=False)
    for ax in axes:
        ax.set_ylim(0, 110)
        ax.set_yticks([0,25,50,75,100])
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
    figure.suptitle('CodeAlign SFT: gains on derived repairs, limited algorithm transfer', fontsize=14, weight='bold')
    figure.supxlabel('One greedy candidate per problem. Error bars show the range of three training seeds, not confidence intervals.\n'
                       'Fresh repair cohort: 27 eligible tasks from 90 reviewed sources. QuixBugs: 40 algorithms, 276 retained checks.', fontsize=9)
    path = Path('reports/figures/sft_improvement.svg')
    figure.savefig(path, metadata={'Date': None})
    path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
    Path('outputs/figures').mkdir(parents=True,exist_ok=True)
    figure.savefig('outputs/figures/sft_improvement.png', dpi=170)
    plt.close(figure)


if __name__ == '__main__':
    main()
