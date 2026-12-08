# Electrical data provenance

`measurements.csv` and `width4_audit/` derive from the ten LTspice 26.1.1 Windows transient runs provided as `CORA-CAM-electrical-v2.tar.gz`. The crossing timestamp column was reparsed from the simulator logs; other CSV values are unchanged. `width4_audit` was independently regenerated from the binary waveforms. The archive is not included in this repository; retain it with the research data.

`scaling_reported.csv` transcribes the user's terminal output from the 156-run nominal campaign (8 and 16 bits, three pattern seeds, 1 V, 27 C). These raw waveforms were not supplied for independent verification. Run `python scripts/import_scaling.py "$SPICE_WORK/cam_nominal_scaling"` to revalidate and import the complete local audit under `scaling_audit/` (including manifest, measurements and source hashes). The figure generator prefers that audit if present. Independent fixed-time holdout tables and the 8/16-bit scaling audit were supplied in the publication-evidence archive and are preserved under `results/electrical_holdout/`. Full 8/16-bit RAW waveforms were not included for independent decoding.

No energy advantage, transistor mismatch coverage, physical comparator accuracy at the optimized sampling time or silicon performance is inferred from these data. ReRAM models are fixed read-state resistances, not switching devices.

`width4_waveforms.csv` is a compact plotting extract from the ten supplied nominal transient RAW files: V(ml) and V(match) linearly interpolated on a 2 ps display grid from 8.0 to 9.5 ns. This grid is not a claim about the solver timestep or electrical measurement resolution. `python scripts/plot_width4_waveforms.py` regenerates the SVG; with `--raw-dir` it re-extracts the CSV from the original waveform directory.
