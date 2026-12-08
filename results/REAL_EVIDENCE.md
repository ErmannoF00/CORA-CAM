# Evidence provenance

## Input

- Supplied archive SHA-256: `4f63a404992d196112065ce9f41daf736010f2b5165a42875d91531656deb4a9`.
- Captured NPZ SHA-256: `f80ddfbcef29e2aa53d82f97402b1c521206a92c72950ff7ab50e8ebc2f6c540` (not distributed).
- Capture input SHA-256: `c47999e581adbb4b944aad0f5ab68d15b13d4306bde7379f8a2db008f0744c81`; the byte-identical input is preserved in `docs/gpt2_capture_input_v0.2.md`.
- Model: `gpt2`, revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, layer 6, head 0.
- Query positions: 1008–1023; causal lengths 1009–1024; head dimension 64.
- Native max absolute probability reconstruction error recorded by capture: 5.0035472382e-07. Native inference was not rerun here.

## Imported data

`gpt2_v02/` contains the exact supplied sweep CSVs and configuration summaries. Root = ideal; subdirectories = independent nominal SRAM/ReRAM analog-voltage replay. `electrical_holdout/` contains the supplied fixed-time calibration, holdout voltage data and nominal scaling audit. Full 8/16-bit RAW waveforms were not included in this archive and were not independently decoded here. The prior 4-bit archive is described in `electrical_nominal/PROVENANCE.md`.

## New experiment

`interval_gpt2/` was executed on the supplied NPZ with the supplied calibration, using the interval reference module. The command in the root README reproduces its configuration. The same 16 queries informed development and evaluation, so this is not a workload holdout. The nominal voltage replay uses the independent electrical pattern samples at CV=0, not the CV=0.1 stress samples. Disabled out-of-rail thresholds are excluded from assertions; configured threshold operation counts still include them as an upper-count convention.

The original data and new numerical results are finite-sample reference evidence. No physical silicon measurement or complete accelerator cost result is included.
