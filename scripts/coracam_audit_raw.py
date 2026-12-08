#!/usr/bin/env python3
"""Audit CORA-CAM LTspice transient waveforms (normal real, point-major RAW).

Usage:
  python scripts/coracam_audit_raw.py /path/to/sim_dir --out results/local_audit

Groups by technology, row width, resistance CV, VDD and temperature.
Reports empirical separation of adjacent Hamming-distance voltage envelopes.
No statistical or deterministic guarantee is inferred from these samples.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_raw(path):
    b = path.read_bytes()
    enc = "utf-16-le" if b"\x00" in b[:40] else "utf-8"
    marker = "Binary:\n".encode(enc)
    offset = b.find(marker)
    if offset < 0:
        marker = "Binary:\r\n".encode(enc)
        offset = b.find(marker)
    if offset < 0:
        raise ValueError(f"{path}: binary header not found")
    header = b[:offset].decode(enc).lstrip("\ufeff")
    flags = re.search(r"^Flags:\s*(.+)$", header, re.M).group(1).split()
    if "real" not in flags or any(x in flags for x in ("fastaccess", "complex", "stepped", "double")):
        raise ValueError(f"{path}: unsupported RAW flags {flags}")
    if "Transient Analysis" not in header:
        raise ValueError(f"{path}: not a transient RAW")
    nv = int(re.search(r"No\. Variables:\s*(\d+)", header).group(1))
    npnt = int(re.search(r"No\. Points:\s*(\d+)", header).group(1))
    names = re.findall(r"^\s*\d+\s+(\S+)\s+\S+\s*$",
                       header.split("Variables:", 1)[1], re.M)
    if len(names) != nv or names[0] != "time":
        raise ValueError(f"{path}: unexpected variable list")
    dtype = np.dtype([("time", "<f8"), ("values", "<f4", (nv - 1,))])
    data = b[offset + len(marker):]
    if len(data) != npnt * dtype.itemsize:
        raise ValueError(f"{path}: unexpected binary data size")
    a = np.frombuffer(data, dtype=dtype)
    time = a["time"]
    if not np.all(np.isfinite(time)) or np.any(np.diff(time) < 0):
        raise ValueError(f"{path}: invalid time axis")
    return time, {name: a["values"][:, i] for i, name in enumerate(names[1:])}


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"no rows for {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--step-ps", type=float, default=1.0)
    args = p.parse_args()
    if not 0 < args.step_ps <= 10:
        p.error("--step-ps must be in (0,10]")
    root = args.directory
    meta = json.loads((root / "manifest.json").read_text())
    if not meta:
        raise ValueError("empty manifest")
    time_ns = np.arange(8.15, 10.9 + 1e-10, args.step_ps / 1000)
    groups = defaultdict(lambda: defaultdict(list))
    audits = []
    for m in meta:
        deck = root / m["file"]
        t, v = read_raw(deck.with_suffix(".raw"))
        if t[0] > 2.4e-9 or t[-1] < 10.9e-9:
            raise ValueError(f"{deck}: insufficient transient coverage")
        vd = float(m["vdd"])
        ml = np.interp(time_ns * 1e-9, t, v["V(ml)"])
        cmp = v["V(match)"]
        key = (m["tech"], int(m["width"]), float(m["cv"]), vd,
               float(m["temp"]), float(m["ref"]))
        h = int(m["distance"])
        groups[key][h].append(ml)
        checked = 0
        if m["tech"] == "sram":
            net = deck.read_text()
            select = (t >= 2.4e-9) & (t <= 10.9e-9)
            for i in range(int(m["width"])):
                bit = float(re.search(
                    rf"^Vdata{i}\s+di{i}\s+0\s+(\S+)", net, re.M)[1]) > vd / 2
                q = v[f"V(qstore{i})"][select]
                qb = v[f"V(qbstore{i})"][select]
                good = ((q >= .8*vd) & (qb <= .2*vd)) if bit else (
                    (q <= .2*vd) & (qb >= .8*vd))
                if not np.all(good):
                    raise ValueError(f"{deck}: storage failure bit {i}")
                checked += 1
        audits.append(dict(**m, retained_cells=checked,
                           ml_865_v=float(np.interp(8.65e-9, t, v["V(ml)"])),
                           cmp_865_v=float(np.interp(8.65e-9, t, cmp)),
                           cmp_950_v=float(np.interp(9.50e-9, t, cmp))))
    summaries, curves, envelopes = [], [], []
    for key, dist in sorted(groups.items()):
        tech, width, cv, vd, temp, ref = key
        if set(dist) != set(range(width + 1)):
            raise ValueError(f"incomplete distance sweep: {key}")
        lower = np.array([np.min(dist[h], axis=0) for h in range(width + 1)])
        upper = np.array([np.max(dist[h], axis=0) for h in range(width + 1)])
        gap = (lower[:-1] - upper[1:]).min(axis=0)
        i = int(np.argmax(gap))
        ident = dict(tech=tech, width=width, cv=cv, vdd=vd, temp=temp, ref=ref)
        summary = dict(**ident, samples=sum(map(len, dist.values())),
                       best_sample_ns=float(time_ns[i]),
                       best_min_gap_mv=float(1000*gap[i]),
                       gap_at_865_mv=float(1000*np.interp(8.65, time_ns, gap)))
        summaries.append(summary)
        print(f"{tech:5s} width={width:2d} cv={cv:g}: "
              f"best {time_ns[i]:.3f} ns, min gap {1000*gap[i]:.3f} mV; "
              f"at 8.650 ns: {summary['gap_at_865_mv']:.3f} mV")
        for j, ts in enumerate(time_ns):
            curves.append(dict(**ident, sample_ns=float(ts),
                               min_adjacent_gap_mv=float(1000*gap[j])))
        for h in range(width+1):
            envelopes.append(dict(**ident, distance=h, sample_ns=float(time_ns[i]),
                                  min_v=float(lower[h,i]), max_v=float(upper[h,i])))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "summary.csv", summaries)
    write_csv(args.out / "gap_vs_time.csv", curves)
    write_csv(args.out / "best_envelopes.csv", envelopes)
    write_csv(args.out / "raw_checks.csv", audits)
    print(f"PASS: {len(audits)} RAW waveforms; "
          f"{sum(x['retained_cells'] for x in audits)} SRAM cells checked.")
    print("Empirical nominal/finite-sample separation only; validate independent seeds.")
    print(f"Reports: {args.out}")


if __name__ == "__main__":
    main()
