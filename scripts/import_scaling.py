"""Validate and import the nominal 156-case electrical evidence for release."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from coracam.runner import validated_row
from coracam.spice import deck

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest(f)


def _digest(f):
    h = hashlib.sha256()
    for block in iter(lambda: f.read(1024 * 1024), b''):
        h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    a = p.parse_args()
    source = a.source.resolve()
    manifest = json.loads((source / 'manifest.json').read_text())
    expected = {(tech, w, h, seed) for tech in ('sram', 'reram')
                for w in (8, 16) for h in range(w + 1) for seed in range(3)}
    actual = {(m['tech'], m['width'], m['distance'], m['seed']) for m in manifest}
    if len(manifest) != 156 or actual != expected:
        raise ValueError('expected complete nominal 156-case grid')
    if (source / 'cells.lib').read_bytes() != (ROOT / 'circuits/cells.lib').read_bytes():
        raise ValueError('circuit library differs from release')
    hashes = []
    records = []
    for m in manifest:
        if (m['cv'], m['vdd'], m['temp'], m['ref']) != (0., 1., 27., .5):
            raise ValueError('non-nominal case in nominal sweep')
        path = source / m['file']
        if path.read_text() != deck(m['tech'], m['width'], m['distance'], m['seed'],
                                    m['cv'], m['vdd'], m['temp'], m['ref']):
            raise ValueError(f'netlist mismatch: {path.name}')
        records.append(validated_row(path, m))
        for file in (path, path.with_suffix('.log'), path.with_suffix('.raw')):
            hashes.append(f'{digest(file)}  {file.name}')
    dest = ROOT / 'results/electrical_nominal/scaling_audit'
    with tempfile.TemporaryDirectory() as tmp:
        audit = Path(tmp) / 'audit'
        subprocess.run([sys.executable, str(ROOT / 'scripts/coracam_audit_raw.py'),
                        str(source), '--out', str(audit)], check=True)
        with (audit / 'measurements.csv').open('w', newline='') as f:
            fields = list(dict.fromkeys(k for r in records for k in r))
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(records)
        shutil.copy2(source / 'manifest.json', audit / 'manifest.json')
        (audit / 'source_files.sha256').write_text('\n'.join(hashes) + '\n')
        shutil.copytree(audit, dest, dirs_exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/plot_release.py')], check=True)
    print(f'Imported {len(records)} independently re-audited local records: {dest}')


if __name__ == '__main__':
    main()
