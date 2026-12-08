"""Regenerate the figures in the research README from CSV artifacts."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def main():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none'})
    scaling = 'results/electrical_nominal/scaling_audit/summary.csv'
    if not (ROOT / scaling).exists():
        scaling = 'results/electrical_nominal/scaling_reported.csv'
    data = rows('results/electrical_nominal/width4_audit/summary.csv') + rows(scaling)
    fig, ax = plt.subplots(figsize=(7.1, 3.8))
    for tech, color, marker in [('sram', '#315a85', 'o'), ('reram', '#297b6c', 's')]:
        a = sorted((r for r in data if r['tech'] == tech), key=lambda r: int(r['width']))
        x = [int(r['width']) for r in a]
        y = [float(r['best_min_gap_mv']) for r in a]
        ax.plot(x, y, color=color, marker=marker, lw=1.8, label=tech.upper())
        for xx, yy in zip(x, y):
            ax.annotate(f'{yy:.1f}', (xx, yy), xytext=(5, 5), textcoords='offset points', color=color, fontsize=9)
    ax.set(xlabel='Segment width (bits)', ylabel='Minimum adjacent-distance gap (mV)', xticks=[4,8,16], ylim=(0,160))
    ax.grid(axis='y', alpha=.2); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(ROOT/'figures/sensing_margin.svg'); plt.close(fig)

    records = rows('results/weighted/sweep.csv')
    regimes = ['diffuse','spiked','bipolar']
    modes = ['paired_all','weighted_all']
    fig, axes = plt.subplots(1,2,figsize=(10,3.8))
    x=np.arange(len(regimes))
    for j,(mode,color) in enumerate(zip(modes,['#315a85','#297b6c'])):
        groups=[[r for r in records if r['mode']==mode and r['regime']==reg and r['bits']=='3' and r['stride']=='1'] for reg in regimes]
        pos=x+(.2 if j else -.2)
        axes[0].bar(pos,[mean(float(r['payload_fraction'])*100 for r in g) for g in groups],.38,color=color,label=['Paired planes','Query-weighted'][j])
        axes[1].bar(pos,[mean(float(r['row_senses'])/1000 for r in g) for g in groups],.38,color=color)
    axes[0].set_ylabel('KV payload retrieved (%)'); axes[1].set_ylabel('Row-threshold evaluations (×1000)')
    for ax in axes:
        ax.set_xticks(x,['Diffuse','Planted sparse','Bipolar']);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylim(0,115)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc='upper center')
    fig.tight_layout(rect=(0, 0, 1, .90));fig.savefig(ROOT/'figures/search_tradeoff.svg');plt.close(fig)


if __name__ == '__main__':
    main()
