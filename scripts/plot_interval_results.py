"""Render the real-query comparison from the published CSV tables."""
import csv
from pathlib import Path
from statistics import mean
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with (ROOT / path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    original = read('results/gpt2_v02/sweep.csv')
    interval = read('results/interval_gpt2/sweep.csv')
    holdout = read('results/electrical_holdout/holdout_summary.csv')
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), layout='constrained')
    plt.rcParams['svg.fonttype'] = 'none'
    ax = axes[0]
    def point(rows, label, marker, color):
        x = mean(float(r.get('row_senses') or 0) for r in rows) / 1000
        y = 100 * mean(float(r['payload_fraction']) for r in rows)
        ax.scatter(x, y, marker=marker, s=48, color=color, label=label, zorder=3)
    point([r for r in original if r['mode']=='weighted_all' and r['bits']=='4' and r['stride']=='1'],
          'Global weighted', 'x', '#a24f44')
    point([r for r in original if r['mode']=='quest_bound'], 'Page box', 's', '#777777')
    point([r for r in interval if r['mode']=='digital_interval'], 'Digital interval', 'D', '#5e536d')
    for mode, marker, color, label in [('full','o','#315f8a','Interval CAM, full'),
                                      ('selective','^','#21766f','Interval CAM, selective')]:
        for stride in ('1','4'):
            rows=[r for r in interval if r['sensing']=='ideal' and r['mode']==mode and r['stride']==stride]
            point(rows, label if stride=='1' else '_nolegend_', marker, color)
            x=mean(float(r['row_senses']) for r in rows)/1000
            y=100*mean(float(r['payload_fraction']) for r in rows)
            ax.annotate(f's={stride}', (x,y), xytext=(5,6), textcoords='offset points', fontsize=8)
    ax.set(xlabel='Configured row-threshold evaluations (thousands/query)',
           ylabel='Retrieved KV payload (%)', ylim=(0,108), xlim=(-8,290), title='(a) Retrieval cost at ε = 0.05')
    ax.legend(loc='upper left', fontsize=8, frameon=False)
    ax.grid(axis='y', alpha=.2)
    ax=axes[1]
    for width, marker, color in [(8,'o','#315f8a'),(16,'s','#21766f')]:
        rows=sorted([r for r in holdout if r['tech']=='reram' and r['cv']=='0.1' and int(r['width'])==width],key=lambda r:int(r['stride']))
        ax.plot([int(r['stride']) for r in rows], [100*int(r['unsafe'])/int(r['samples']) for r in rows],
                marker=marker, color=color, label=f'{width}-bit ReRAM')
        for r in rows:
            x=int(r['stride']); y=100*int(r['unsafe'])/int(r['samples'])
            ax.annotate(f"{r['unsafe']}/{r['samples']}", (x,y), xytext=(5,6), textcoords='offset points', fontsize=8)
    ax.set(xlabel='Threshold stride', ylabel='Unsafe distance estimates (%)', xticks=[1,2,4],
           ylim=(0,53), title='(b) Independent holdout, resistance CV = 10%')
    ax.legend(frameon=False, fontsize=8, loc='upper right')
    ax.grid(axis='y',alpha=.2)
    for a in axes:
        a.spines[['top','right']].set_visible(False)
    fig.savefig(ROOT/'figures/interval_results.svg')
    plt.close(fig)


if __name__ == '__main__':
    main()
