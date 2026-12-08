# Prior-art matrix (initial, non-exhaustive)

The 2026 perspective motivates CAM as an associative compute primitive complementary to dense arithmetic; §2.2 distinguishes dynamic and static associative memory, §3.3 discusses attention, §4.4 argues for hierarchical sparse searches. Its recommendations are not themselves a novelty claim for this repository.

| Work | Existing contribution | CORA-CAM distinction to test |
|---|---|---|
| [Manea et al., Perspective, 2026](https://arxiv.org/abs/2610.09980) | Associative hierarchy and application-specific search roadmap | Explicit threshold-to-error-bound implementation |
| [UniCAIM, DAC 2025](https://arxiv.org/abs/2504.07479) | CAM-assisted dynamic KV pruning and CIM attention | Conservative omitted-mass termination and matched digital baseline |
| [Quest, ICML 2024](https://proceedings.mlr.press/v235/tang24l.html) | Query-aware KV page selection using key min/max metadata | Weighted bit-plane distance bounds and histogram aggregation; page-box certified variant is a baseline |
| [HashAttention, ICML 2025](https://proceedings.mlr.press/v267/desai25a.html) | Learned Hamming-space retrieval | Explicit numerical score bounds, not learned ranking alone |
| [Certified Sparse Attention via Perturbed Retrieval, 2026](https://arxiv.org/abs/2610.24991) | Statistical certificates via perturbed retrieval and bounded low-bit scanning | Deterministic conditional mass bound for a physical threshold-based associative index; different estimator, not a claim of superiority |
| [DoSA, 2026](https://arxiv.org/abs/2610.13990) | Conservative screening for exact indexer selection | Bounds for omitted softmax mass rather than only top-k screening |
| [CAMformer, 2025](https://arxiv.org/abs/2511.19740) | Binary associative attention | Preserve numerical subset attention instead of replacing model attention |
| [SpAtten, HPCA 2021](https://hanlab.mit.edu/projects/spatten) | Cascaded pruning and progressive quantization | Threshold-driven bound on residual mass |
| [Pagiamtzis and Sheikholeslami, JSSC 2006](https://doi.org/10.1109/JSSC.2005.864128) | CAM circuits and architecture fundamentals | Circuit baseline |
| [Pagiamtzis and Sheikholeslami, JSSC 2004](https://doi.org/10.1109/JSSC.2004.831433) | Hierarchical pipelined CAM search | Prior art for segmented/gated search |
| [Li et al., Nat Commun 2020](https://doi.org/10.1038/s41467-020-15254-4) | Analog memristor CAM | Emerging-memory inspiration; our read-state binary circuit is not a reproduction of their analog CAM |
| [Leroux et al., Nat Comput Sci 2025](https://doi.org/10.1038/s43588-025-00854-1) | Analog CIM attention using dynamic gain-cell memories | Dynamic write-performance comparator for future work |
| [Eva-CAM, TCAD](https://doi.org/10.1109/TCAD.2025.3605857) | Circuit-level CAM evaluation | Candidate validated cost-model comparison |

**Claim discipline:** The core bound uses established elementary inequalities, quantization and threshold operations. The combination is a research hypothesis. No claim is made that each building block, or the complete mechanism, is first in literature. Perform full-text searches for softmax mass certificates, approximate CAM threshold histograms, bit-serial dot-product bounds, and patents before submission. The initial comparison relies on public abstracts and the supplied perspective; it is not an exhaustive full-text claim chart.

## v0.2 research question

The query-weighted formulation uses sorted query-magnitude prefixes and conservative per-segment Hamming counts to bound the original numerical dot product without quantizing the query. It evaluates B key-plane sweeps rather than B² paired-plane sweeps. Sorting lower bounds and residual norm inequalities are established mathematical tools; the proposed distinction is their use as a physical threshold-CAM interface for omitted-mass-controlled page retrieval. The weighted bound may be less tight. Compare the same mechanism against digital popcount and against paired-plane search; do not claim first use of programmable thresholds or certified retrieval. The literature review is not exhaustive and the complete combination has not been established as novel.

Additional overlap: [Hamming Attention Distillation](https://arxiv.org/abs/2502.01770) studies binary query/key attention and CAM hardware. [Towards Enabling Distance-Based Memory Addressing](https://arxiv.org/abs/2609.06270) studies RRAM-backed distance-based retrieval and overfetching/reranking. These are relevant to the broader hardware-retrieval claim; a full-text comparison is still required.

## v0.3 interval extension

The current method starts from a Quest-inspired page box, stores a per-coordinate enclosing interval code and subtracts a conservative weighted mismatch deficit. Quest and UniCAIM already establish adjacent ideas (page extrema and associative KV pruning, respectively). The question is whether the specific conditional interval-to-mass interface and progressive refinement policy are worthwhile in hardware. The strong exact-position digital interval baseline is essential; the present results do not establish superiority or novelty.
