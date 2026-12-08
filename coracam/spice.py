"""LTspice deck generation, measurement extraction and voltage replay."""

import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def deck(tech, width, dist, seed=0, cv=0., vdd=1., temp=27, ref=.5,
         enabled=True, query=None):
    if tech not in ('sram', 'reram') or not 0 <= dist <= width or width < 1:
        raise ValueError('invalid deck parameters')
    rng = np.random.default_rng(seed)
    q = rng.integers(0, 2, width) if query is None else np.asarray(query)
    stored = q.copy()
    stored[rng.choice(width, dist, replace=False)] ^= 1
    eval_voltage = vdd if enabled else 0
    sense_voltage = 0.65 * vdd if enabled else 0
    precharge = (f'Vpref prein 0 PWL(0 0 3n 0 3.05n {vdd} 6n {vdd} '
                 f'6.05n 0 8n 0 8.05n {vdd} 11n {vdd} 11.05n 0 13n 0)'
                 if enabled else f'Vpref prein 0 {vdd}')
    lines = [
        '* CORA-CAM generic read characterization',
        '.include cells.lib',
        f'.temp {temp}',
        f'Vcell vc 0 {vdd}',
        f'Vpre vp 0 {vdd}',
        f'Vdrv vd 0 {vdd}',
        f'Vsen vs 0 {vdd}',
        f'Vwrite vw 0 {vdd}',
        f'Vwl wl 0 PWL(0 0 0.2n 0 0.25n {vdd} 2n {vdd} 2.05n 0)',
        precharge,
        f'Veval ei 0 PWL(0 0 3.1n 0 3.15n {eval_voltage} 5.9n {eval_voltage} '
        f'5.95n 0 8.1n 0 8.15n {eval_voltage} 10.9n {eval_voltage} 10.95n 0)',
        f'Vref ref 0 {ref}',
        f'Vsenen se 0 PWL(0 0 3.1n 0 3.15n {sense_voltage} 5.9n {sense_voltage} '
        f'5.95n 0 8.1n 0 8.15n {sense_voltage} 10.9n {sense_voltage} 10.95n 0)',
        'Xeb ei eib vd inv',
        'Xef eib en vd inv',
        'Xpb prein preb vd inv',
        'Xpf preb pre vd inv',
        'Mpre ml pre vp vp P W=4u L=0.18u',
        'Mfoot foot en 0 0 N W=8u L=0.18u',
        f'Cml ml 0 {(4 + width * 1.5):.6g}f',
        'Xsense ml ref se match vs sense',
    ]
    for i, (query_bit, key_bit) in enumerate(zip(q, stored)):
        drive = vdd * int(query_bit)
        lines.extend([
            f'Vq{i} qi{i} 0 PWL(0 0 2.5n 0 2.55n {drive} 6.1n {drive} '
            f'6.15n 0 7.5n 0 7.55n {drive} 11.1n {drive} 11.15n 0)',
            f'Xqb{i} qi{i} slb{i} vd inv',
            f'Xq{i} slb{i} sl{i} vd inv',
            f'Csl{i} sl{i} 0 1f',
            f'Cslb{i} slb{i} 0 1f',
        ])
        if tech == 'sram':
            lines.extend([
                f'Vdata{i} di{i} 0 {vdd * int(key_bit)}',
                f'Xdb{i} di{i} blb{i} vw inv',
                f'Xd{i} blb{i} bl{i} vw inv',
                f'Xc{i} bl{i} blb{i} wl sl{i} slb{i} ml foot vc '
                f'qstore{i} qbstore{i} sramcam_probe',
            ])
        else:
            sigma = np.sqrt(np.log1p(cv * cv))
            states = np.array([40e3, 4e6] if key_bit == 0 else [4e6, 40e3])
            r = states * rng.lognormal(-sigma * sigma / 2, sigma, 2)
            lines.append(f'Xc{i} sl{i} slb{i} ml foot reramcam R0={r[0]:.10g} R1={r[1]:.10g}')
    lines.extend([
        '.tran 0 13n 0 5p',
        '.meas tran ml_sample FIND V(ml) AT=8.65n',
        '.meas tran sense_sample FIND V(match) AT=8.65n',
        '.meas tran ml_pre FIND V(ml) AT=8n',
        '.meas tran eval_delay WHEN V(ml)=0.5 FALL=1 TD=8.1n',
    ])
    # The second precharge restores the first discharge. Integrate the complete window.
    for name, source, node in [('cell', 'Vcell', 'vc'), ('pre', 'Vpre', 'vp'),
                               ('drv', 'Vdrv', 'vd'), ('sense', 'Vsen', 'vs')]:
        lines.append(f'.meas tran e_{name} INTEG (-V({node})*I({source})) FROM=6n TO=11n')
    if tech == 'sram':
        for i in range(width):
            lines.append(f'.meas tran stored_{i} FIND V(qstore{i}) AT=2.4n')
    lines.extend([
        '.meas tran e_write INTEG (-V(vw)*I(Vwrite)-V(vc)*I(Vcell)) FROM=0 TO=2.2n',
        '.end',
    ])
    return '\n'.join(lines) + '\n'


def parse_log(path):
    raw = Path(path).read_bytes()
    encoding = ('utf-16' if raw.startswith((b'\xff\xfe', b'\xfe\xff')) else
                'utf-16-le' if b'\x00' in raw[:100] else 'utf-8')
    text = raw.decode(encoding, errors='replace')
    result = {}
    number = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
    pattern = (r'^\s*(ml_sample|sense_sample|ml_pre|eval_delay|e_cell|e_pre|e_drv|'
               r'e_sense|e_write|stored_\d+)\s*[:=]\s*(.*)')
    for line in text.splitlines():
        match = re.match(pattern, line, re.I)
        if not match:
            continue
        name, value = match[1].lower(), match[2]
        if name == 'eval_delay':
            parsed = re.search(r'\bAT\s+(' + number + ')', value, re.I)
        else:
            parsed = re.search(r'(?:=\s*|^\s*)(' + number + r')\s*(?:$|\s|,)', value)
        if parsed:
            result[name] = float(parsed[1])
    required = {'ml_sample', 'ml_pre', 'sense_sample', 'e_cell', 'e_pre', 'e_drv', 'e_sense'}
    if not required <= result.keys():
        raise ValueError(f'missing measurements {required - result.keys()} in {path}')
    return result


def main():
    from .runner import main as run_campaign

    return run_campaign()


class VoltageLUT:
    """Fixed calibration envelopes with optional independent voltage replay."""

    def __init__(self, path, margin=None, *, sample_path=None, sample_cv=0., enforce_rails=False):
        path = Path(path)
        if margin is None:
            side = path.with_name('report.json')
            margin = json.loads(side.read_text()).get('margin_v', .005) if side.exists() else .005
        with path.open(newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError('empty LUT')
        for key in ('tech', 'vdd', 'temp', 'cv'):
            if len({r.get(key) for r in rows}) > 1:
                raise ValueError(f'filter one {key} configuration first')
        self.data = self._group(rows)
        self.margin = float(margin)
        self.vdd = float(rows[0]['vdd'])
        self.enforce_rails = enforce_rails
        self.samples = self.data
        if sample_path is not None:
            with Path(sample_path).open(newline='') as f:
                test = [r for r in csv.DictReader(f)
                        if r['tech'] == rows[0]['tech']
                        and float(r['vdd']) == self.vdd
                        and float(r['temp']) == float(rows[0]['temp'])
                        and float(r['cv']) == sample_cv]
            if not test:
                raise ValueError('no independent voltage samples match the calibration')
            if {r['seed'] for r in rows} & {r['seed'] for r in test}:
                raise ValueError('calibration and replay seeds overlap')
            for width in {int(r['width']) for r in rows}:
                train_times = {r.get('sample_ns') for r in rows if int(r['width']) == width}
                test_times = {r.get('sample_ns') for r in test if int(r['width']) == width}
                if train_times != test_times or None in train_times:
                    raise ValueError('replay requires matching fixed sample times')
            self.samples = self._group(test)

    @staticmethod
    def _group(rows):
        data = {}
        for r in rows:
            value = float(r['ml_sample'])
            if not np.isfinite(value):
                raise ValueError('nonfinite voltage sample')
            data.setdefault((int(r['width']), int(r['distance'])), []).append(value)
        return data

    def lower(self, true, width, thresholds, rng):
        for h in range(width + 1):
            if (width, h) not in self.data or (width, h) not in self.samples:
                raise ValueError(f'incomplete LUT width={width}, distance={h}')
        voltage = np.array([rng.choice(self.samples[width, int(h)]) for h in true])
        out = np.zeros(len(true), int)
        for t in thresholds:
            ref = min(min(self.data[width, h]) for h in range(t)) - self.margin
            if self.enforce_rails and not 0 < ref < self.vdd:
                continue
            out = np.where(voltage < ref, t, out)
        return out


if __name__ == '__main__':
    raise SystemExit(main())
