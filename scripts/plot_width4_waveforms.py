#!/usr/bin/env python3
"""Plot the archived width-four transient data; optionally re-extract from RAW."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from coracam_audit_raw import read_raw

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / 'results/electrical_nominal/width4_waveforms.csv'
TIMES = {'sram': 8.273, 'reram': 8.353}


def extract(directory):
    # The 2 ps display grid is an interpolation, not the LTspice solver timestep.
    grid = np.linspace(8.0, 9.5, 751)
    with TABLE.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['tech', 'distance', 'time_ns', 'ml_v', 'sense_v'])
        for tech in ('sram', 'reram'):
            for h in range(5):
                path = directory / f'{tech}_w4_h{h}_s0_cv0_v1_t27.raw'
                time, voltage = read_raw(path)
                ml = np.interp(grid * 1e-9, time, voltage['V(ml)'])
                sense = np.interp(grid * 1e-9, time, voltage['V(match)'])
                writer.writerows((tech, h, f'{t:.3f}', f'{a:.9g}', f'{b:.9g}')
                                 for t, a, b in zip(grid, ml, sense))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, help='optional width-four RAW directory')
    args = parser.parse_args()
    if args.raw_dir:
        extract(args.raw_dir)
    with TABLE.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    plt.rcParams.update({'svg.fonttype': 'none', 'font.size': 10})
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 5.8), sharex=True, sharey=True,
                             layout='constrained')
    colors = ['#253746', '#315f8a', '#21766f', '#a67b45', '#a24f44']
    for col, tech in enumerate(('sram', 'reram')):
        for row, field in enumerate(('ml_v', 'sense_v')):
            ax = axes[row, col]
            for h, color in enumerate(colors):
                group = [r for r in rows if r['tech'] == tech and int(r['distance']) == h]
                ax.plot([float(r['time_ns']) for r in group],
                        [float(r[field]) for r in group], color=color, lw=1.6,
                        label=f'h={h}')
            ax.axvline(TIMES[tech], color='#21766f', ls='--', lw=1.2)
            ax.axvline(8.65, color='#7c858b', ls=':', lw=1.4)
            for level in ([.5] if row == 0 else [.2, .8]):
                ax.axhline(level, color='#a1a1a1', ls='-.', lw=.8)
            ax.set(ylim=(-.08, 1.12), xlim=(8., 9.5),
                   title=f'{"SRAM" if tech == "sram" else "ReRAM"} — {"match line" if row == 0 else "sense output"}')
            if col == 0:
                ax.set_ylabel('Voltage (V)')
            if row == 1:
                ax.set_xlabel('Transient time (ns)')
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y', alpha=.18)
    handles, labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', frameon=False, ncol=5, fontsize=9)
    fig.savefig(ROOT / 'figures/width4_transients.svg')
    plt.close(fig)


if __name__ == '__main__':
    main()
