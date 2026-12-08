# Reproduction protocol (WSL2)

Run from the repository root. Keep source and Python environments in the Linux filesystem. Keep Windows LTspice deck directories under `/mnt/c/`.

## Environment

```bash
sudo apt update
sudo apt install -y python3-venv python3-dev build-essential git unzip iverilog verilator yosys jq
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pip check
python -m pytest -q
```

Install Windows LTspice from [Analog Devices](https://www.analog.com/en/resources/design-tools-and-calculators/ltspice-simulator.html). Define `LTSPICE_EXE` (actual mounted executable path) and `SPICE_WORK` (dedicated mounted directory) in `~/.coracam-env`. Example for an existing Windows user:

```bash
export LTSPICE_EXE='/mnt/c/Program Files/ADI/LTspice/LTspice.exe'
export SPICE_WORK='/mnt/c/Users/YOUR_USER/CORA-CAM-SPICE'
mkdir -p "$SPICE_WORK"
printf 'export LTSPICE_EXE=%q\nexport SPICE_WORK=%q\n' "$LTSPICE_EXE" "$SPICE_WORK" > ~/.coracam-env
chmod +x scripts/ltspice-wsl
```

## Nominal calibration and independent validation

```bash
source ~/.coracam-env
python scripts/coracam_resume_spice.py --exe "$PWD/scripts/ltspice-wsl" \
  --width 8 16 --seeds 3 --cv 0 --timeout 300 --out "$SPICE_WORK/cam_nominal_scaling"
python scripts/coracam_audit_raw.py "$SPICE_WORK/cam_nominal_scaling" --out results/local_scaling_audit
python scripts/coracam_resume_spice.py --exe "$PWD/scripts/ltspice-wsl" \
  --width 8 16 --seeds 3 --seed-start 100 --cv 0 0.1 --timeout 300 \
  --out "$SPICE_WORK/cam_independent_holdout"
jq -e '.complete and .validated==234 and .expected==234' "$SPICE_WORK/cam_independent_holdout/resume_status.json"
python scripts/coracam_fixed_calibration.py --train "$SPICE_WORK/cam_nominal_scaling" \
  --holdout "$SPICE_WORK/cam_independent_holdout" --width 8 16 --margin-mv 5 \
  --out results/local_fixed_calibration
```

The holdout contains 78 SRAM and 156 ReRAM cases (including 10% resistance CV). Inspect `holdout_summary.csv` and `thresholds.csv`. Any unsafe lower-distance assertion is a failed empirical contract. In that case retain the negative result, recalibrate with separate data, and use a fresh holdout. The report includes out-of-rail analog thresholds, while the new replay disables them. This is not a comparator characterization. Sampling instants are frozen to previously selected nominal values, not retuned on the holdout. If a timeout recurs, inspect the Windows process and failed log; the runner checkpoints and can resume after the process has stopped. Do not mix altered deck or library versions in one output directory.

## Real attention smoke test

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[llm]'
python -m pip check
mkdir -p results/local_validation
python -m coracam.capture --model gpt2 --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
  --text docs/gpt2_capture_input_v0.2.md --layer 6 --head 0 \
  --queries 16 --max-tokens 1024 --out results/local_validation/gpt2_l6_h0.npz
python -m coracam.weighted_experiment --trace results/local_validation/gpt2_l6_h0.npz \
  --bits 1 3 4 --stride 1 2 4 --eps .05 --out results/local_weighted_gpt2
```

The frozen input is the v0.2 README used for the development trace; do not substitute the current README. The adapter was executed locally with pretrained GPT-2 weights and reported maximum native probability error 5.004e-7. The trace is a development workload only. Use independent public documents, layers and heads and long-context models for research. The adapter is GPT-2-specific.

## Replay held-out electrical voltages

```bash
for tech in sram reram; do
  python -m coracam.weighted_experiment --trace results/local_validation/gpt2_l6_h0.npz \
    --bits 1 3 4 --stride 1 2 4 --eps .05 \
    --lut "results/local_fixed_calibration/$tech/lut.csv" \
    --holdout-lut results/local_fixed_calibration/holdout_voltages.csv --holdout-cv 0 \
    --out "results/local_weighted_gpt2_$tech" || break
done
```

For ReRAM stress replay, use `--holdout-cv 0.1` and a separate output directory. Any observed violation exits nonzero and preserves the CSV. Empirical replay is not a hardware guarantee. No complete HBM simulation or measured total energy is supplied.

## Interval reference evaluation (v0.3)

```bash
OPENBLAS_NUM_THREADS=1 python -m coracam.interval \
  --trace results/local_validation/gpt2_l6_h0.npz \
  --calibration results/electrical_holdout --bits 4 --segment 16 --stride 1 4 \
  --out results/local_interval_reproduction
```

Expected: 16 queries, 240 records and zero observed violations. This uses independent nominal analog voltage samples, not the resistance-variation stress data or physical comparator decisions. Compare against `results/interval_gpt2/sweep.csv`; compare floats with a tolerance and preserve discrepancies.

## Figures and release

```bash
python scripts/import_scaling.py "$SPICE_WORK/cam_nominal_scaling"
python scripts/plot_release.py
python scripts/plot_interval_results.py
python scripts/draw_circuit_schematics.py
python scripts/plot_width4_waveforms.py
bash scripts/build_documentation.sh
python -m pytest -q
make rtl
git status --short
git add -n .
```

The figures are SVG assets. `plot_release.py` regenerates both data plots. Preserve raw waveform archives separately, keep local checkpoints outside Git, and verify institutional ownership before making a repository public. Do not label an unexecuted holdout or model run as passed.
