# Mathematical specification: global paired-plane ablation

This is the historical global representation. The current v0.3 page-local interval method is specified in the [technical report](CORA-CAM-technical-report.pdf) and [README](../README.md).

## Assumptions

Single causal attention query/head with a finite, nonempty valid key set. q and k have dimension d; v may have another dimension. No additive attention bias is modeled. Valid indices are fixed for the duration of a query. Numerical proofs use exact real arithmetic; NumPy float64 plus a small numerical guard is a research reference, not a formal floating-point certificate. A physical implementation requires outward-rounded metadata and upper/lower sums. Value norms must be bounded if claiming an output-vector error bound.

## Bipolar digit expansion

For B bits define M=2^B−1. For a vector x choose nonnegative scalar a and integer code c in [0,M]^d by rounding (x/a+M)/2 and clipping. Then xhat=a(2c−M)=a Σ_j 2^j z_j, z_j=2c_j−1 in {−1,+1}^d. Store residual norm r=||x−xhat||₂ and norm n=||xhat||₂. The implementation uses per-vector clipped scales; clipping error is included in r.

For query and key bit-plane pair (i,j), let h_ij=HD(z_qi,z_kj). Then qhat·khat=a_q a_k[d M_q M_k−2Σ_ij 2^(i+j) h_ij]. All weights are nonnegative. Process high-weight pairs first. For evaluated pairs, h^-_ij≤h_ij; for unprocessed pairs use zero. Hence the partial weighted distance H^- never exceeds the true weighted distance. The approximation dot product is upper bounded by a_q a_k(d M_q M_k−2 H^-).

For the original score, expand q·k=qhat·khat+(q−qhat)·khat+q·(k−khat). Cauchy–Schwarz gives an upper bound U_k=[a_q a_k(d M_q M_k−2H^-)+r_q n_k+||q||₂ r_k]/√d. Also U_k≤min(previous expression,||q||₂(n_k+r_k)/√d) may be used, since the latter independently upper bounds q·k/√d. Bounds need not be tight. The reference checks monotonicity and upper validity. This differs from random-hyperplane angular hashing: it bounds the numerical scaled dot product including norm and representation errors.

## Physical sensing contract

Each segment reports a lower distance from global thresholds t. Under an assumed integer observation error e∈[−g,g], report t only if h+e≥t+g. Consequently t≤h. With spacing Δ, the maximum asserted threshold or zero provides the conservative segment contribution. Segment lower bounds sum to a lower bound for the full plane. In SPICE-driven experiments replace the integer model with sampled voltage and thresholds Vref_t strictly below the minimum characterized voltage among all distances <t, less a guard margin. This is safe only within a genuinely validated envelope; finite characterization data alone cannot guarantee the contract. PVT, variation, noise, input pattern dependence and comparator offset must be included. If contract uncertainty is unbounded, disable the certificate or fail closed by retrieving more data. Digital exact-distance selection is a mandatory baseline.

## Histogram certificate

Let S be fetched indices. Round each omitted upper logit upward to a shared bucket endpoint b_j=Δceil(U_j/Δ). Count n_b live entries per endpoint. Then Z_omit≤U=Σ_b n_b exp(b), and Z_S=Σ_{i∈S}exp(s_i) is computed from fetched keys. The true omitted mass δ=Z_omit/(Z_S+Z_omit)≤U/(Z_S+U). Use log-sum-exp to prevent numeric overflow. With dense output o and subset output o_S, o=(1−δ)o_S+δ o_omit. If ||v_i||≤Vmax, then ||o−o_S||≤2Vmax δ≤2Vmax U/(Z_S+U). For S empty, continue; for omitted set empty, bound=0. This is a head-level absolute error guarantee under assumptions, not a perplexity or downstream token guarantee. Vmax is evaluated offline in the prototype; a deployment claiming this bound needs a maintained conservative value-norm maximum.

Histogram counts alone are insufficient unless the bucket endpoints conservatively bound original logits, and fetched entries must be removed exactly once. Page-level masks and counts are required to locate candidates; a global histogram cannot recover addresses. The Python reference uses per-row upper scores internally to model bucket assignment, so the hardware still needs row-local accumulators and bucket classification. It does not claim that a single comparator generates an attention-mass bound without digital support.

## Controller

Actions: refine the next weighted plane; retrieve the page with maximum aggregate upper mass; stop when the bound is below ε. The reference adaptive heuristic uses observed reduction in log omitted upper partition mass (>0.15) and periodic exploration every four fetched pages. The heuristic is not an optimized controller and does not use HBM bank pressure yet. All-refine and no-refine policies are ablations. The finite sequence of at most Bq×Bk refinements and ceil(N/page) fetches guarantees termination (dense fallback). Full-precision logits from omitted keys are used only by the evaluation oracle, not the runtime policy. All planes use one common threshold grid; repeated searches and row mask operations are charged.

## Fixed-point stopping check

Given omitted integer upper sum U and seen lower sum L in a common positive scale, and ε=p/q, stop iff (q−p)U≤pL with 0≤p<q and L>0. `rtl/bound_stop.sv` implements streaming sums and comparison, with overflow latching to prevent unsafe stopping. The exponent LUT, scale selection, outward rounding, histogram reduction and scheduling are not implemented in RTL. Clear/rebuild the accumulators between independent certificates; the host must not issue stop while a certificate update is in progress.
