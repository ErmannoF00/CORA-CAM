# Query-weighted certificate: global-encoding ablation

This is the historical v0.2 method, retained as an ablation. The v0.3 primary method is page-local interval encoding; see the [technical report](CORA-CAM-technical-report.pdf).

## Derivation

For each key, store a B-bit bipolar expansion, positive scale a, per-segment L2 residual norms r_g and full key L2 norm. Given query q, a bit plane z and a fixed segment g, choose sign(0)=+1. Then q_g^T z_g = ||q_g||_1 - 2 sum_{l in M} |q_l|, where M is the mismatch set. The minimum weight of any set of cardinality >= L is the sum of the L smallest nonnegative weights. Therefore P_g(L) is a lower bound on mismatch weight whenever L <= |M|. Multiplying by positive a 2^j and summing preserves the bound. The residual inner product is at most sum_g ||q_g||_2 r_g by segment-wise Cauchy–Schwarz. The independent exact-key-norm cap is also an upper bound. In the global weighted method, the bound is the sum of the weighted bipolar-plane upper bounds plus the segment residual term, divided by the square root of the head dimension.

The construction is tight for an isolated bipolar segment with equal query magnitudes and exact distance. For general magnitudes it can be loose: the bound assumes that mismatches fall on the least important coordinates. This is the intended information/effort trade-off. No mismatch-location information or key-dependent rearrangement is needed. A future query-dependent masking scheme could improve tightness but would require circuit and routing support not provided here.

## Complexity and storage

For D dimensions, segment size G and threshold stride T, full equal-bit paired refinement requires B² sweeps, each over ceil(D/G) segments. Weighted refinement uses B sweeps. For uniform divisible dimensions and all N rows live, row-threshold counts are N B² (D/G) floor(G/T) and N B (D/G) floor(G/T), respectively. Adaptive runs can fetch pages between sweeps and activate fewer live rows. Neither count measures latency; the number of banks and thresholds processed concurrently matters.

The weighted index assumes packed B D bits plus FP32 scale, full norm and one residual norm per segment per key. Actual simulator state uses FP64. For 512 keys, D=64, B=3, G=16 this ledger is 24,576 bytes versus 18,432 bytes for the paired-plane index. Query-prefix sorting, row-local prefix lookup, metadata bandwidth, histogram/reduction operations and state storage have hardware costs not yet implemented. A threshold pass is charged for every requested threshold, even if a rail-incompatible threshold is disabled, which is conservative for operation counts.

## Cost trade-off

A necessary simplified break-even for weighted vs paired is `(S_p - S_w) E_s > (D_w - D_p) E_byte + extra_metadata_and_control`, where S is the number of row-threshold operations and D is the burst-rounded KV byte count. In the 3-bit, stride-1 planted-sparse full-refinement comparison, weighted saves 196,608 row-threshold operations and transfers about 47.8 kB more KV payload on average. Ignoring extra metadata and control, the ratio E_s/E_byte must exceed about 0.243 (units: bytes per row-threshold operation). This is a crossover condition, not a measured advantage. In the bipolar synthetic workload, payload is equal and weighted performs fewer searches; metadata costs can still offset the difference. Compare against addressed SRAM with exact popcount at matched retrieval semantics, not just dense attention.

## Safety of the certificate

A lower-distance overestimate may make the derived score too low. Underestimation only loosens it. Finite voltage measurements cannot establish a deterministic contract for all pattern, process, voltage and temperature conditions. The independent voltage replay holds calibration envelopes and sample times fixed, rejects overlapping seeds and disables out-of-rail references. It samples recorded voltage by mismatch count; it does not simulate physical temporal or spatial correlations. Physical comparator delay and reference generation remain uncharacterized. All score claims are conditional on lower distances and conservative metadata arithmetic. The implemented FP64 tolerance is a reference test, not a formally rounded implementation.
