# CORA-CAM

**Query-weighted associative distance certificates for selective KV-cache retrieval**

Circuit–architecture research prototype · v0.2.0

## Abstract

Long-context transformer decoding requires repeated access to cached numerical keys and values. Content-addressable memory (CAM) can screen candidate entries before transferring their payload, but resolving accurate similarity scores can require substantial sensing and reduction overhead. CORA-CAM investigates an alternative interface: conservative lower bounds on segment-wise Hamming distance are converted directly into upper bounds on numerical attention scores. A query-weighted formulation retains the original query magnitudes and requires at most B key-plane evaluations, rather than B² paired-plane evaluations for equal B-bit encodings. Per-segment residual norms account for key quantization; an upper bound on the omitted softmax mass controls termination of page retrieval. The numerical reference includes paired-plane and page-box baselines, SRAM and resistive read-state CAM testbenches, empirical voltage replay and a fixed-point stopping block. Nominal LTspice results show finite adjacent-distance separation at 4, 8 and 16 bits. In 243 new synthetic configurations, no bound violation was observed under the assumed distance contract. The weighted formulation reduces search operations but can require more payload reads. Real-model effectiveness and a matched physical energy advantage remain open.

## 1. Architecture

![CORA-CAM architecture: query processing, threshold CAM, numerical bounds and selective page retrieval](figures/architecture.svg)

*Figure 1. Proposed circuit–architecture interface. Numerical K/V remain in addressed memory; the associative directory supplies one-sided similarity information. The controller and reduction network are Python reference models, not synthesized hardware. HBM is the intended target, not a validated memory-controller implementation.*

The project studies three connected mechanisms:

1. **Query-weighted score bounds.** Exact query magnitudes and threshold-sensed key planes bound numerical dot products without quantizing the query or resolving all pairwise bit-plane products.
2. **Progressive associative retrieval.** The controller accumulates conservative distance deficits, reduces upper masses and interleaves refinement with whole-page reads. Exact numerical attention is retained over the retrieved subset.
3. **Circuit-informed search.** SRAM and ReRAM read-state CAM simulations characterize sensing windows and distance uncertainty. Independent voltage replay can test how calibrated thresholds affect retrieval and correctness.

These are candidate contributions, not a claim of first publication. CAM-based pruning, tunable Hamming-distance search and certified sparse attention have established prior art. See [related work](docs/RELATED_WORK.md).

## 2. Numerical formulation

Let the scaled attention logit be $s_i=q^T k_i/\sqrt{d}$. A key is represented by bipolar bit planes $z_{ij}\in\{-1,1\}^d$, positive scale $a_i$, and residual $e_i=k_i-\hat{k}_i$:

$$\hat{k}_i=a_i\sum_{j=0}^{B-1}2^j z_{ij}.$$

Partition dimensions into fixed contiguous CAM segments $g$. For each segment, form the query-dependent prefix sum $P_g(t)$ of the **t smallest absolute query components** (with $P_g(0)=0$). Let $\ell_{ijg}$ be a conservative lower bound on mismatches between the query sign and key plane $j$. For any mismatch set of cardinality at least $\ell_{ijg}$, its absolute-query weight is at least $P_g(\ell_{ijg})$. Hence

$$q_g^T z_{ijg}\leq\|q_g\|_1-2P_g(\ell_{ijg}).$$

With $r_{ig}=\|e_{ig}\|_2$ stored as key metadata, a logit upper bound is

$$U_i=\frac{a_i\left[(2^B-1)\|q\|_1-2\sum_{j,g}2^j P_g(\ell_{ijg})\right]+\sum_g\|q_g\|_2r_{ig}}{\sqrt d}.$$

An independent norm cap $\|q\|_2\|k_i\|_2/\sqrt d$ may tighten this expression. Unsearched planes contribute zero deficit. As valid lower distances increase, the upper score cannot increase in exact arithmetic. Only the query prefix table is sorted; key layout stays fixed. The method uses B key-plane sweeps at full refinement, each containing the segment/threshold passes. It does not claim that a plane sweep is one physical memory cycle.

For fetched keys $S$, write $Z_S=\sum_{i\in S}e^{s_i}$. Round remaining logit bounds upward into buckets with upper endpoints $u_b$ and counts $n_b$. Define

$$A=\sum_b n_b e^{u_b},\qquad \delta\leq\frac{A}{Z_S+A}.$$

The controller stops when this upper bound is no greater than the requested omitted-mass tolerance $\epsilon$. If all values have norm at most $V_{\max}$, the L2 difference between the dense and renormalized subset attention outputs is at most $2V_{\max}\delta$. These results hold conditional on valid lower-distance bounds and exact or conservatively rounded arithmetic. The implementation uses FP64 reference arithmetic, not formally certified fixed-point arithmetic.

The paired-plane baseline instead quantizes both query and key and evaluates up to B² plane pairs. Its larger search cost may recover positional similarity information that the weighted bound deliberately discards. See [derivation and cost model](docs/WEIGHTED_BOUND.md) and [original paired-plane theory](docs/THEORY.md).

## 3. Evaluation

### 3.1 Associative search versus payload retrieval

![Synthetic comparison of retrieved payload and row threshold evaluations](figures/search_tradeoff.svg)

*Figure 2. Full refinement, 512 keys, head dimension 64, 16-token pages, 16-bit segments, B=3, threshold stride 1, ideal integer-distance sensing, omitted-mass tolerance 0.05. Means across three seeds per synthetic regime. Row-threshold evaluations are operation counts, not measured energy or latency.*

| Workload | Paired planes: KV bytes (%) | Weighted: KV bytes (%) | Paired row senses | Weighted row senses |
|---|---:|---:|---:|---:|
| Diffuse Gaussian | 100.00 | 100.00 | 294,912 | 98,304 |
| Planted sparse | 23.96 | 60.42 | 294,912 | 98,304 |
| Bipolar-aligned | 23.96 | 23.96 | 294,912 | 98,304 |

The weighted bound reduces full-refinement row senses by 66.7% in this configuration. It does **not** dominate the paired-plane method: on planted sparse inputs it retrieves considerably more numerical payload. Diffuse attention offers little useful sparsity to either method. On bipolar inputs, equal query magnitudes make the weighted deficit informative. This motivates selecting representations and refinement policies according to total search and data-movement cost, rather than optimizing either in isolation.

The original paired-plane benchmark contains 486 configurations at N=512 and 81 at N=2048. The new comparison contains 243 configurations at N=512 (three regimes × three seeds; 1, 3 and 4 bits; threshold strides 1 and 4; two refinement policies for each formulation and three reference baselines). All runs use synthetic tensors; the numerical sweeps observed zero bound violations under their stated distance model. Repeated settings share workload seeds. [Raw numerical results](results/weighted/sweep.csv) · [Configuration](results/weighted/summary.json).

### 3.2 Transistor-level CAM characterization

![Nominal adjacent distance voltage separation as segment width grows](figures/sensing_margin.svg)

*Figure 3. Maximum observed minimum adjacent-distance voltage gap across the nominal pattern sweep, selected on the same data. The four-bit results were re-extracted from supplied LTspice RAW files. The 8/16-bit points originate from the locally executed 156-run waveform audit. The release includes the reported summary; `scripts/import_scaling.py` regenerates the audit and records source checksums from the full local waveforms. The binary waveforms are retained separately.*

| Segment | SRAM sample (ns) | SRAM gap (mV) | ReRAM sample (ns) | ReRAM gap (mV) |
|---:|---:|---:|---:|---:|
| 4 | 8.273 | 136.278 | 8.353 | 117.535 |
| 8 | 8.273 | 47.196 | 8.318 | 53.432 |
| 16 | 8.283 | 15.330 | 8.312 | 24.368 |

Conditions: LTspice 26.1.1, generic Level-1 CMOS, 1 V, 27 °C, no imposed resistance variability; one pattern seed per distance at 4 bits and three at 8/16 bits. The ReRAM model uses fixed complementary 40 kΩ / 4 MΩ read states. No switching, endurance, process design kit or extracted interconnect is modeled.

The electrical results motivate, but do not validate, a programmable threshold interface. The original static comparator did not reliably resolve the informative early match-line voltage. The voltage-LUT path is therefore an analog sensing proxy, not a characterized physical comparator. A sample-and-hold or time-domain circuit and independent variation experiments are required before asserting hardware correctness. The original signed supply-energy integral is incomplete; no physical CAM energy advantage is claimed.

[Electrical data and provenance](results/electrical_nominal/PROVENANCE.md) · [Circuit protocol](docs/CIRCUITS.md).

## 4. Reproduction

The Python implementation runs on Linux or WSL2. LTspice is installed separately on Windows; a Bash wrapper translates deck paths. No simulator binary, model checkpoint or proprietary process model is distributed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
python -m coracam.experiment --out results/local_reference
python -m coracam.weighted_experiment --out results/local_weighted
make rtl                         # Icarus Verilog required
```

Generate or run a circuit sweep:

```bash
python -m coracam.spice --generate-only --width 4 --seeds 1 --cv 0 \
    --out results/local_decks
source ~/.coracam-env           # LTSPICE_EXE and SPICE_WORK
python scripts/coracam_resume_spice.py --exe "$PWD/scripts/ltspice-wsl" \
    --width 8 16 --seeds 3 --cv 0 --timeout 300 \
    --out "$SPICE_WORK/cam_nominal_scaling"
```

The full WSL procedure, independent holdout, real-model capture and analog replay are documented in [REPRODUCE.md](docs/REPRODUCE.md). For an original v0.1 installation, retain local simulation data and use a separate output directory if the deck or library has changed.

## 5. Repository map

| Path | Role |
|---|---|
| `coracam/weighted.py` | Query-weighted upper-bound index and retrieval policy |
| `coracam/bounds.py`, `controller.py` | Paired-plane reference and numerical baselines |
| `coracam/weighted_experiment.py` | Matched search/payload comparison |
| `coracam/spice.py`, `circuits/` | Transistor library, characterization decks, empirical voltage LUT |
| `scripts/` | Resumable LTspice execution, RAW auditing, frozen calibration, figures |
| `coracam/memory.py`, `energy.py` | Burst accounting and illustrative timing/energy models |
| `rtl/` | Fixed-point stopping inequality and directed testbench |
| `tests/` | Bound, sensing, retrieval, trace-accounting and parsing regression tests |
| `results/`, `figures/` | Reproducible numerical results and electrical data summaries |

## 6. Scope and open questions

This is an experimental research repository, not a production accelerator. The complete CAM-to-HBM controller, metadata reductions, physically validated threshold readout, circuit-to-system energy accounting, long-context model evaluation and end-to-end inference quality are not complete. The analog LUT path uses empirical distributions indexed by true mismatch count to emulate sensing; that count is not exposed to the retrieval policy. Independent replay is a finite-sample stress test, not a proof of the distance contract. Physical row-enable, bank bandwidth, metadata and query-prefix computation must be charged in a future implementation. The stopping RTL is a partial block with no complete certificate-validity protocol.

The immediate question is whether the weighted and paired bounds produce a useful search/payload Pareto frontier on pretrained attention, after conservative sensing and metadata overhead are accounted for. A paper claiming a practical accelerator requires those experiments and a more exhaustive novelty review.

## References

- K. Pagiamtzis and A. Sheikholeslami, *Content-addressable memory (CAM) circuits and architectures: a tutorial and survey*, JSSC, 2006. [DOI](https://doi.org/10.1109/JSSC.2005.864128).
- C. Li et al., *Analog content-addressable memories with memristors*, Nature Communications, 2020. [DOI](https://doi.org/10.1038/s41467-020-15254-4).
- *UniCAIM: A Unified CAM/CIM Architecture with Static-Dynamic KV Cache Pruning for Efficient Long-Context LLM Inference*, DAC 2025. [Paper](https://arxiv.org/abs/2504.07479).
- *Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*, ICML 2024. [Paper](https://proceedings.mlr.press/v235/tang24l.html).
- *HashAttention*, ICML 2025. [Paper](https://proceedings.mlr.press/v267/desai25a.html).
- *Certified Sparse Attention via Perturbed Retrieval*, preprint, 2026. [Paper](https://arxiv.org/abs/2610.24991).
- *Perspective: Content-addressable memories as a computing primitive for today's AI and beyond*, preprint, 2026. [Paper](https://arxiv.org/abs/2610.09980).

See [the prior-art matrix](docs/RELATED_WORK.md) for scope and distinctions. [License](LICENSE) applies to the repository source; review ownership and institutional IP before publication.
