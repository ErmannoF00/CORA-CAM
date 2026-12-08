# CORA-CAM

**Associative interval certificates for selective transformer KV-cache retrieval**

CORA-CAM investigates whether SRAM and ReRAM content-addressable memory (CAM) can reduce the numerical KV-cache traffic required during transformer decoding. Instead of storing full keys in CAM, it stores compact, page-local interval codes and uses threshold searches to bound the attention scores of unfetched keys.

[Technical report (PDF)](docs/CORA-CAM-technical-report.pdf) · [Circuit specification](docs/CIRCUITS.md) · [Reproduction](docs/REPRODUCE.md)

## Architecture

![CORA-CAM retrieval datapath](figures/retrieval_datapath.svg)

The numerical K/V data remain in addressed memory. Page extrema initialize score bounds; CAM searches over key bit planes provide conservative mismatch counts that tighten those bounds. The retrieval controller either refines a page or fetches its K/V data. It stops when the upper bound on the omitted softmax probability mass is at most a specified tolerance.

The proposed contribution is the use of **page-local interval encoding to translate physical CAM threshold responses into numerical attention bounds**. The datapath above describes the proposed integration; it is not a synthesized accelerator.

## Circuit implementation

Two CAM topologies were modeled in LTspice using generic CMOS models: [10T SRAM CAM](figures/sram10t_schematic.svg) (6T storage + 4T comparison) and [2T2R ReRAM CAM](figures/reram_sense_schematic.svg) (complementary fixed-resistance storage + 2T search).

400 electrical simulations cover 4-, 8- and 16-bit rows, nominal calibration and independent holdout patterns. At 16 bits, the optimized nominal adjacent-distance sensing margin is 15.33 mV (SRAM) and 24.37 mV (ReRAM).

[Row testbench](figures/row_testbench_schematic.svg) · [Actual transient waveforms](figures/width4_transients.svg) · [SPICE models](circuits/)

## Results

Pretrained GPT-2, layer 6 / head 0; 16 queries, context up to 1,024 tokens, 16-token pages, four-bit interval codes, 16-bit CAM segments and a 5% omitted attention-mass tolerance.

| Method | KV payload retrieved | CAM row-threshold evaluations/query |
| :--- | ---: | ---: |
| Dense attention | 100.00% | — |
| Original global weighted CAM | 100.00% | 260,224 |
| Page-box reference (Quest-inspired) | 50.71% | — |
| Interval CAM — full, stride 1 | 34.58% | 260,224 |
| Interval CAM — selective, stride 4 | 42.36% | 30,988 |
| Digital interval | 3.39% | — |
| Exact-mass oracle | 2.88% | — |

Full interval refinement saves 65.42% of dense numerical payload. Selective refinement uses 88.1% fewer configured CAM evaluations than full refinement at unit stride, while saving 57.64% of dense payload. All 240 interval records report zero observed certificate violations under ideal and nominal voltage replay.

These results cover one development trace, not measured speedup or energy savings. The digital interval baseline retrieves substantially less data. Physical comparator robustness, unsafe estimates under 10% ReRAM resistance variability, independent workload validation and total hardware cost remain open; research novelty is not established.

[Experimental records](results/interval_gpt2/) · [Electrical holdout](results/electrical_holdout/) · [Detailed evaluation](docs/EVALUATION.md)

## Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
make rtl  # Icarus Verilog
```

The repository contains the Python reference model, transistor netlists, calibration data, workload capture tools and a SystemVerilog stopping-condition primitive. The full experiment commands and derivations are in the [reproduction guide](docs/REPRODUCE.md) and [technical report](docs/CORA-CAM-technical-report.pdf). The RTL is not a complete retrieval controller.

[Related work](docs/RELATED_WORK.md) · [License](LICENSE)
