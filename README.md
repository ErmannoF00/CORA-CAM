# CORA-CAM

**Page-local associative interval certificates for selective transformer KV-cache retrieval**

Research prototype | Development revision 0.3

[Technical report (PDF)](docs/CORA-CAM-technical-report.pdf) · [Circuit specification](docs/CIRCUITS.md) · [Reproduction protocol](docs/REPRODUCE.md) · [Experimental evidence](results/REAL_EVIDENCE.md)

## Abstract

The cost of autoregressive attention includes reading the numerical key and value (KV) cache. An associative index can help select relevant entries, but Hamming similarity alone does not bound the contribution of an omitted key to softmax attention. CORA-CAM investigates a page-local interval representation that converts conservative Hamming-distance lower bounds into upper bounds on numerical attention scores. A progressive retrieval policy combines these bounds with exact scores of fetched keys and stops when the upper bound on omitted attention mass satisfies a user-defined tolerance. On a development trace of 16 queries from a pretrained GPT-2 head, full interval-CAM refinement retrieves 34.58% of dense KV payload; selective coarse refinement retrieves 42.36%, against 50.71% for a Quest-inspired page-box reference. The stronger digital interval baseline retrieves 3.39%. Nominal voltage replay from SRAM and ReRAM CAM circuits produces no observed certificate violations; independent ReRAM resistance-variation tests expose unsafe distance assertions. The results establish a functional circuit-informed numerical prototype, not an end-to-end accelerator advantage.

## 1. Architecture and motivation

![CORA-CAM proposed integration](figures/hardware_integration.svg)

The numerical keys and values remain in addressed memory. A compact, page-local interval index is searched using the sign of the numerical query. Coordinate-wise page extrema initialize a score bound; associative distance information progressively subtracts a guaranteed minimum mismatch deficit. The controller can either refine a page's bound or fetch its numerical payload. Attention is evaluated on the fetched keys and values, with softmax renormalized over that subset.

The research question is whether **a physical threshold-CAM interface can provide enough numerical information to authorize the omission of memory transactions at lower total cost than an addressed digital index**. The project implements the mathematical interface and investigates its physical feasibility. Page-box indexing, approximate CAM similarity and sparse attention are established concepts; the proposed combination is a candidate contribution, not an established first-in-literature result. The integrated hardware in the figure is a proposed organization, not a synthesized accelerator.

## 2. Numerical certificate

Let $q,k_i\in\mathbb{R}^d$, with numerical score $s_i=q^Tk_i/\sqrt d$. For page $p$, store coordinate-wise key extrema $L_{pj},H_{pj}$. Define $W_{pj}=H_{pj}-L_{pj}$ and $M=2^B$ for a $B$-bit interval index. Each key coordinate is enclosed by

$$L_{pj}+c_{ij}W_{pj}/M\leq k_{ij}\leq L_{pj}+(c_{ij}+1)W_{pj}/M,$$

where $c_{ij}\in\{0,\ldots,M-1\}$. The largest coordinate belongs to the final bin; zero-span coordinates are constant. The favorable code bits are one for nonnegative $q_j$ and zero otherwise. For fixed segment $g$, let $P_{pg}(h)$ be the sum of the $h$ smallest weights $|q_j|W_{pj}/M$ in the segment. If $\ell_{ibg}$ is a lower bound on the number of mismatches in bit plane $b$, then

$$U_i=\frac{\sum_j\max(q_jL_{pj},q_jH_{pj})-\sum_{b,g}2^bP_{pg}(\ell_{ibg})}{\sqrt d}\geq s_i.$$

Unrefined planes contribute zero deficit. Each valid refinement monotonically tightens the original page-box enclosure. Unlike a global reconstruction-based quantizer, the interval representation does not require a separate residual-norm penalty. The digital interval baseline uses the exact mismatch positions and therefore preserves more numerical information than the count-only CAM interface.

For fetched keys $S$, write $Z_S=\sum_{i\in S}e^{s_i}$ and $A=\sum_{i\notin S}e^{U_i}$. The omitted attention probability mass satisfies

$$\delta\leq\frac{A}{Z_S+A}.$$

The controller stops when this upper bound is at most $\epsilon$. For $V_{\max}=\max_i\|v_i\|_2$, the renormalized subset attention satisfies $\|y-y_S\|_2\leq2V_{\max}\delta$. These statements hold under interval containment, conservative distance sensing and valid numerical arithmetic. The implementation uses FP64 reference arithmetic with a small numerical guard, not formally verified outward-rounded arithmetic. A 5% mass target is not a 5% model-accuracy target.

The **full** policy refines every plane of every page before retrieval. The **selective** policy repeatedly chooses the largest remaining upper-mass page, refines its next unresolved plane from MSB to LSB and reconsiders the selection; once that page has no unresolved planes, it fetches it. Both policies use log-domain mass accounting. Neither is currently a cost-aware or HBM-feedback scheduler.

## 3. Physical implementation

![Single-row LTspice testbench](figures/row_testbench_schematic.svg)

The tested circuit primitive is a single shared match-line row, not a complete CAM macro. The repository includes net-labelled vector schematics matching the transistor instances, supply domains and body connections in `circuits/cells.lib` and `coracam/spice.py`.

| Circuit | Implementation |
|---|---|
| [10T SRAM CAM](figures/sram10t_schematic.svg) | 6T cross-coupled storage and write access; two series NMOS mismatch branches per bit. |
| [2T2R ReRAM CAM and sense amplifier](figures/reram_sense_schematic.svg) | Complementary nominal 40 kΩ / 4 MΩ fixed read-state resistances; NMOS differential pair, PMOS mirror and CMOS inverter. |
| [Shared row testbench](figures/row_testbench_schematic.svg) | PMOS precharge, shared evaluation footer, search/write drivers and separate energy-instrumented supply domains. |

![10T SRAM CAM: device-level schematic](figures/sram10t_schematic.svg)

![2T2R ReRAM and static comparator: device-level schematic](figures/reram_sense_schematic.svg)

LTspice 26.1.1 uses generic Level-1 CMOS models, 1 V and 27 °C. The nominal campaign contains 10 four-bit and 156 eight-/sixteen-bit simulations. The independent holdout contains 234 simulations (78 SRAM, 78 nominal ReRAM, 78 ReRAM with 10% resistance CV). The original comparator is not validated at the optimized sample instant: the numerical replay reads analog match-line voltage rather than actual digital comparator decisions.

![Actual width-four match-line and comparator transient waveforms](figures/width4_transients.svg)

*Width-four RAW-derived voltages on a 2 ps display grid: green dashed line = optimized analog sample; grey dotted line = original 8.65 ns sample. Comparator response lags the informative match-line window. The horizontal guides indicate the 0.5 V reference (top) and 0.2/0.8 V logic levels (bottom).*

![Nominal adjacent-distance sensing margin](figures/sensing_margin.svg)

| Width | SRAM sample (ns) | SRAM min gap (mV) | ReRAM sample (ns) | ReRAM min gap (mV) |
|---:|---:|---:|---:|---:|
| 4 | 8.273 | 136.278 | 8.353 | 117.535 |
| 8 | 8.273 | 47.196 | 8.318 | 53.432 |
| 16 | 8.283 | 15.330 | 8.312 | 24.368 |

These are finite-sample nominal minima after timing selection, not guaranteed margins. Frozen nominal thresholds with a 5 mV guard produce no unsafe distance estimates in 78 SRAM or 78 nominal ReRAM holdout cases. At 10% ReRAM resistance CV, 12/27 eight-bit cases and 19/51 sixteen-bit cases overestimate distance at stride 1. A false lower-distance assertion can invalidate the numerical bound. The ReRAM model excludes switching, read disturb, programming energy and endurance; no process-qualified CMOS or physical comparator robustness is established.

## 4. Evaluation

The benchmark uses a single document, a pretrained GPT-2 model, layer 6, head 0, head dimension 64 and causal positions 1008–1023. Native attention reconstruction error is $5.004\times10^{-7}$. All methods use the same 16-token pages and 5% omitted attention-mass target. Captured tensors are FP32; the numerical reference uses FP64 and payload accounting assumes two-byte K/V elements and 64-byte bursts. The mean dense payload is 260,224 bytes/query.

The original global query-weighted formulation reduces full-refinement bit-plane comparisons from $B^2$ to $B$ but retrieves 100% of numerical KV payload for every tested real-query setting. Its best paired-plane counterpart saves only 2.95%. Page-local interval encoding avoids the global residual penalty and starts from a tighter numerical enclosure.

![Associative search and numerical payload trade-off](figures/interval_results.svg)

| Method | Retrieved KV (%) | Payload (B/query) | Configured row-threshold evaluations/query |
|---|---:|---:|---:|
| Dense | 100.00 | 260,224 | 0 |
| Global weighted, full, B=4, stride 1 | 100.00 | 260,224 | 260,224 |
| Page-box reference | 50.71 | 131,952 | 0 |
| Interval CAM, full, stride 1 | 34.58 | 89,968 | 260,224 |
| Interval CAM, full, stride 4 | 39.41 | 102,512 | 65,056 |
| Interval CAM, selective, stride 1 | 38.23 | 99,456 | 117,632 |
| Interval CAM, selective, stride 4 | 42.36 | 110,192 | 30,988 |
| Digital interval | 3.39 | 8,816 | 0 |
| Exact-mass oracle | 2.88 | 7,504 | — |

Means across the 16 queries; interval methods use four-bit codes and 16-bit CAM segments. Ideal, SRAM and ReRAM nominal voltage replay produce the same retrieved payload and configured operation counts. The 240 interval records report zero observed unsafe distances, score-bound violations or stopping/output-bound violations. The same trace informed the redesign and evaluation; there is no independent workload validation. The oracle uses exact scores for selection and is not a deployable preselector. The page-box baseline is inspired by Quest, not an official implementation. Zero CAM operations for digital methods does not imply zero computational or memory cost.

Selective stride 4 avoids 21,760 bytes/query relative to page box (16.49% relative reduction) at the cost of 30,988 configured row-threshold evaluations. The simplified energy break-even condition is

$$30{,}988E_{\mathrm{sense}}+\Delta E_{\mathrm{other}}<21{,}760E_{\mathrm{byte}}.$$

This is a target, not a measured energy result. The interval index occupies a mean 63.77 KiB of logical storage (FP32 extrema and bit-packed key codes), compared with 32 KiB for page box; no CAM physical area or index traffic is inferred. The digital interval method uses the same representation and retrieves substantially fewer numerical bytes. A fair comparison must include digital weighted reductions, page-dependent prefix generation, CAM references, peripheral and bank activity, metadata accesses, updates and numerical payload movement.

## 5. Reproduction

Run from the repository root in WSL/Linux. See [REPRODUCE.md](docs/REPRODUCE.md) for LTspice setup, nominal and holdout campaigns, and provenance checks.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
make rtl                         # requires Icarus Verilog
python scripts/plot_interval_results.py
python scripts/draw_circuit_schematics.py
python scripts/plot_width4_waveforms.py
```

The development revision passed 57 Python tests. The directed `bound_stop` RTL testbench was run by the local user; it is only a stopping-condition primitive.

To regenerate the reference capture, use the frozen input rather than this evolving README:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[llm]'
python -m coracam.capture --model gpt2 \
  --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
  --text docs/gpt2_capture_input_v0.2.md --layer 6 --head 0 \
  --queries 16 --max-tokens 1024 --out results/local_validation/gpt2_l6_h0.npz
OPENBLAS_NUM_THREADS=1 python -m coracam.interval \
  --trace results/local_validation/gpt2_l6_h0.npz \
  --calibration results/electrical_holdout --bits 4 --segment 16 --stride 1 4 \
  --out results/local_interval_reproduction
```

Expected: 16 queries, 240 records, zero observed violations under nominal replay. The large captured tensors and raw waveforms are retained separately; the repository contains the capture input, calibration CSVs, experiment records and source hashes. Inference may differ slightly across dependency versions. The current report can be rebuilt with `bash scripts/build_documentation.sh` (LaTeX and Inkscape required).

## 6. Repository structure and scope

| Path | Contents |
|---|---|
| [`docs/CORA-CAM-technical-report.pdf`](docs/CORA-CAM-technical-report.pdf) | Compiled technical report: proof, worked example, exact circuit connectivity, timing, results, limitations. |
| [`coracam/interval.py`](coracam/interval.py) | Interval bounds, full/selective policies, digital interval baseline. |
| `coracam/bounds.py`, `weighted.py`, `controller.py` | Original global-bound ablations. |
| `coracam/capture.py`, `memory.py` | Native-verified GPT-2 capture; burst-rounded payload accounting. |
| `circuits/`, `coracam/spice.py` | Transistor netlists, generated testbench and analog-voltage replay. |
| `scripts/`, `figures/` | Resumable electrical sweep, waveform audit, calibration and editable vector figures. |
| `rtl/` | Fixed-point stopping-test primitive; not a complete controller. |
| [`results/interval_gpt2/`](results/interval_gpt2/) | 240 interval reference records and configuration. |
| [`results/electrical_holdout/`](results/electrical_holdout/) | Nominal calibration, fixed-time holdout and scaling audit. |
| [`results/REAL_EVIDENCE.md`](results/REAL_EVIDENCE.md) | Capture provenance and limits of independent verification. |

The current evaluator constructs page extrema and codes offline for each causal prefix, including the final partial page. A deployed cache would require a sealed-page indexing protocol and conservative fallback for mutable pages. The next research steps are independent workload evaluation, robust physical sensing, a matched digital implementation, complete hardware cost accounting and HBM-integrated execution. No measured silicon performance, accelerator speedup, end-to-end accuracy, or verified novelty is claimed.

## References

1. J. Tang et al., [Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference](https://proceedings.mlr.press/v235/tang24l.html), ICML, 2024.
2. [UniCAIM: A Unified CAM/CIM Architecture with Static-Dynamic KV Cache Pruning for Efficient Long-Context LLM Inference](https://arxiv.org/abs/2504.07479), 2025.
3. K. Pagiamtzis and A. Sheikholeslami, [Content-addressable memory (CAM) circuits and architectures: A tutorial and survey](https://doi.org/10.1109/JSSC.2005.864128), IEEE JSSC, 2006.
4. P.-P. Manea et al., [Perspective: Content-addressable memories as a computing primitive for today's AI and beyond](https://arxiv.org/abs/2610.09980), 2026.
5. [Related-work matrix](docs/RELATED_WORK.md) (initial, non-exhaustive); [original paired-plane theory](docs/THEORY.md); [query-weighted ablation](docs/WEIGHTED_BOUND.md).

[License](LICENSE). Verify institutional IP ownership before making the repository public.
