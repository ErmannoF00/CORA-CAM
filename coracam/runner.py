#!/usr/bin/env python3
"""Resumable CORA-CAM LTspice characterization; uses local patched deck generator.
Run from the repository root with its Python virtual environment active.
No solver, timing, topology or measurement-boundary changes are made.
"""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
from coracam.spice import deck, parse_log

REQUIRED = ('ml_sample', 'ml_pre', 'sense_sample', 'e_cell', 'e_pre', 'e_drv', 'e_sense')
ENERGY = ('e_cell', 'e_pre', 'e_drv', 'e_sense')


def log_text(path):
    b = path.read_bytes()
    enc = ('utf-16' if b.startswith((b'\xff\xfe', b'\xfe\xff')) else
           'utf-16-le' if b'\x00' in b[:100] else 'utf-8')
    return b.decode(enc, errors='replace')


def check_raw(path):
    # Normal real transient, point-major layout used by current decks.
    with path.open('rb') as f:
        head = f.read(65536)
        enc = 'utf-16-le' if b'\x00' in head[:40] else 'utf-8'
        marker = 'Binary:\n'.encode(enc)
        off = head.find(marker)
        if off < 0:
            marker = 'Binary:\r\n'.encode(enc)
            off = head.find(marker)
        if off < 0:
            raise ValueError('RAW binary header missing')
        h = head[:off].decode(enc).lstrip('\ufeff')
        flags = re.search(r'^Flags:\s*(.+)$', h, re.M).group(1).split()
        if ('Transient Analysis' not in h or 'real' not in flags or
                set(flags) & {'fastaccess', 'complex', 'stepped', 'double'}):
            raise ValueError(f'Unsupported RAW format: {flags}')
        nv = int(re.search(r'No\. Variables:\s*(\d+)', h).group(1))
        n = int(re.search(r'No\. Points:\s*(\d+)', h).group(1))
        stride = 8 + 4 * (nv - 1)
        offset = off + len(marker)
        if n < 2 or nv < 2 or path.stat().st_size != offset + n * stride:
            raise ValueError('Incomplete RAW data')
        f.seek(offset + (n - 1) * stride)
        last = struct.unpack('<d', f.read(8))[0]
        if not math.isfinite(last) or last < 12.99e-9:
            raise ValueError(f'Transient ended early: {last:g} s')


def validated_row(path, meta):
    log = path.with_suffix('.log')
    text = log_text(log)
    if 'Total elapsed time:' not in text:
        raise ValueError('No solver completion record')
    m = parse_log(log)
    if any(not math.isfinite(m[k]) for k in REQUIRED):
        raise ValueError('Nonfinite core measurement')
    # Re-extract the crossing timestamp rather than trusting older parsers.
    m.pop('eval_delay', None)
    line = re.search(r'^\s*eval_delay\s*[:=]\s*(.*)$', text, re.I | re.M)
    if line:
        t = re.search(r'\bAT\s+([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)', line[1], re.I)
        if t:
            m['eval_delay'] = float(t[1])
            if not 8.1e-9 <= m['eval_delay'] <= 13e-9:
                raise ValueError('Invalid crossing timestamp')
    if meta['tech'] == 'sram':
        rng = np.random.default_rng(meta['seed'])
        expected = rng.integers(0, 2, meta['width'])
        expected[rng.choice(meta['width'], meta['distance'], replace=False)] ^= 1
        vdd = meta['vdd']
        for i, bit in enumerate(expected):
            val = m.pop(f'stored_{i}', None)
            if val is None or not math.isfinite(val) or (val < .8*vdd if bit else val > .2*vdd):
                raise ValueError(f'SRAM storage check failed bit {i}: {val}')
    check_raw(path.with_suffix('.raw'))
    return {**meta, **m, 'energy_j': sum(m[k] for k in ENERGY)}


def atomic_text(path, text):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def checkpoint(out, rows, expected, failure=None, final=False):
    manifest = [r for r in expected if r['file'] in {x['file'] for x in rows}]
    suffix = '' if final else '.partial'
    atomic_text(out / f'manifest{suffix}.json', json.dumps(manifest, indent=2))
    cols = list(dict.fromkeys(k for r in rows for k in r)) or list(expected[0])
    path = out / f'measurements{suffix}.csv'
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)
    atomic_text(out / 'resume_status.json', json.dumps(dict(expected=len(expected),
        validated=len(rows), complete=final, failure=failure), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('results/spice'))
    p.add_argument('--exe', type=Path)
    p.add_argument('--generate-only', action='store_true')
    p.add_argument('--width', type=int, nargs='+', default=[8,16])
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--seed-start', type=int, default=0)
    p.add_argument('--cv', type=float, nargs='+', default=[0.])
    p.add_argument('--vdd', type=float, nargs='+', default=[1.])
    p.add_argument('--temp', type=float, nargs='+', default=[27])
    p.add_argument('--ref', type=float, default=.5)
    p.add_argument('--timeout', type=float, default=300)
    a = p.parse_args()
    if min(a.width) < 1 or a.seeds < 1 or a.timeout <= 0 or min(a.cv) < 0 or min(a.vdd) <= 0:
        p.error('invalid sweep parameters')
    out = a.out.resolve()
    exe = a.exe.resolve() if a.exe else None
    out.mkdir(parents=True, exist_ok=True)
    if not a.generate_only and (exe is None or not exe.is_file()):
        p.error('supply a simulator executable or --generate-only')
    lib = Path('circuits/cells.lib')
    if not lib.is_file(): p.error('run from CORA-CAM repository root')
    if (out/'cells.lib').exists() and (out/'cells.lib').read_bytes() != lib.read_bytes():
        p.error('existing cells.lib differs; use a new --out directory')
    if not (out/'cells.lib').exists(): shutil.copyfile(lib, out/'cells.lib')
    expected=[]; decks={}
    for tech in ('sram','reram'):
        for w in a.width:
            for h, seed, cv, vdd, temp in itertools.product(range(w+1), range(a.seed_start,a.seed_start+a.seeds), a.cv if tech=='reram' else [0.], a.vdd, a.temp):
                name=f'{tech}_w{w}_h{h}_s{seed}_cv{cv:g}_v{vdd:g}_t{temp:g}.cir'
                meta=dict(tech=tech,width=w,distance=h,seed=seed,cv=cv,vdd=vdd,temp=temp,ref=a.ref,file=name)
                content=deck(tech,w,h,seed,cv,vdd,temp,a.ref)
                if tech=='sram' and 'V(qstore0)' not in content:
                    p.error('storage-probe patch missing; apply previous patch first')
                if name in decks: p.error(f'duplicate sweep case {name}')
                expected.append(meta); decks[name]=content
    # Preflight every existing deck before doing any work.
    for name, content in decks.items():
        path=out/name
        if path.exists() and path.read_text()!=content:
            p.error(f'existing deck differs: {name}; use a new --out directory')
        if not path.exists() and (path.with_suffix('.log').exists() or path.with_suffix('.raw').exists()):
            p.error(f'orphan output without matching deck: {name}; use a new --out directory')
    if a.generate_only:
        for name, content in decks.items():
            path = out / name
            if not path.exists():
                path.write_text(content)
        if not (out / 'measurements.csv').exists():
            atomic_text(out / 'manifest.json', json.dumps(expected, indent=2))
        print(f'generated {len(expected)} decks')
        return 0
    rows=[]; pending=[]
    for meta in expected:
        path=out/meta['file']
        try:
            if not path.exists(): raise ValueError('not generated yet')
            rows.append(validated_row(path,meta))
        except (OSError,ValueError,KeyError,AttributeError,struct.error) as e:
            pending.append((meta,str(e)))
    # Do not leave an old complete CSV/manifest looking current after a failed resume.
    if pending and any((out/n).exists() for n in ('measurements.csv','manifest.json')):
        backup=out/'attempts'/f'prior_reports_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
        backup.mkdir(parents=True)
        for n in ('measurements.csv','manifest.json'):
            if (out/n).exists(): shutil.move(str(out/n),str(backup/n))
    checkpoint(out,rows,expected)
    print(f'Validated existing: {len(rows)}/{len(expected)}; pending: {len(pending)}', flush=True)
    for meta, reason in pending:
        path=out/meta['file']
        if path.exists():
            archive=out/'attempts'/f'{path.stem}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
            files=[f for f in out.glob(path.stem+'.*') if f.is_file()]
            if files:
                archive.mkdir(parents=True)
                for f in files: shutil.copy2(f,archive/f.name)
                for f in files:
                    if f != path: f.unlink()
        path.write_text(decks[meta['file']])
        print(f'[{len(rows)+1}/{len(expected)}] {path.name} ({reason})',flush=True)
        start=time.monotonic()
        try:
            subprocess.run([str(exe),'-b',path.name],cwd=out,check=True,timeout=a.timeout)
            rows.append(validated_row(path,meta))
        except (Exception, KeyboardInterrupt) as e:
            checkpoint(out,rows,expected,dict(file=path.name,error=str(e) or type(e).__name__))
            print(f'STOP: {path.name}: {e}\nCompleted data saved to measurements.partial.csv. Check Windows LTspice process before resuming.',file=sys.stderr,flush=True)
            return 1
        checkpoint(out,rows,expected)
        print(f'  PASS ({time.monotonic()-start:.2f} s)',flush=True)
    by_name={r['file']:r for r in rows}
    rows=[by_name[m['file']] for m in expected]
    checkpoint(out,rows,expected,final=True)
    print(f'PASS: {len(rows)}/{len(expected)} validated simulations',flush=True)
    return 0

if __name__=='__main__':
    sys.exit(main())
