# U6 confidence-gated lookup substitution

U6 keeps the PL9q12 walk and replaces its seven output IDs when the whole real batch qualifies for greedy verification, the individual request matches at least 16 tokens, and its walk confidence is below 0.5. The default is `SGLANG_OPT_DFLASH_LOOKUP=1`. Setting it to `0` before worker startup keeps the stock sampler and avoids history allocation, seeding, substitution and commit launches. The stock kernel file is a byte-identical prefix of the new file. The model's entire `srt/models/dflash.py` matches `wt-codex-q12`.

## Search and substitution

The defaults are `W = 131072`, `N_MIN = 16`, `CONF_MAX = 0.5` and `CONF_SLOTS = 3`. For absolute anchor position `a`, search the window starting at `lo = max(0, a + 1 − W)`. Each program owns one request and up to 128 earlier ends in `[lo + 2, a − 1]`. A tile with no matching last token exits before the 16-deep gather. Each eligible tile contributes one signed integer atomic maximum over `m × W + (i − lo)`, where `m` is the capped suffix length, `3 ≤ m ≤ 16`, and `i` the earlier end. This selects the latest end on equal lengths regardless of tile scheduling. [Constants and search](../python/sglang/kernels/ops/speculative/dflash.py#L404)

A second launch reads the winning key and resets that request's scratch entry to −1, including on threshold misses and mixed-batch vetoes. Search and apply are issued together only after a walk. For a match that clears the confidence gate, let `p = a − i`. Zero-based output slot `j` receives the token at absolute position `i + 1 + (j mod p)`. This repeats the observed continuation if it runs into the anchor. Every overwritten ID can be outside the lattice. Candidate IDs and proposal probabilities retain their stock values. [Apply kernel](../python/sglang/kernels/ops/speculative/dflash.py#L462)

After the match and batch checks, the apply kernel follows up to the first three picks from parent zero in the step’s lattice. Each pick uses the stock greedy rule (first NaN, otherwise first maximum). For each selected row it evaluates the picked candidate’s T=1 softmax probability in FP32 and multiplies the probabilities. A product equal to the cutoff or an undefined softmax retains the walk. Setting `CONF_MAX >= 1.0` compiles out all score loads and restores U5 substitution, including on NaN and infinity. [Confidence calculation](../python/sglang/kernels/ops/speculative/dflash.py#L443)

The sampler returns the very lattice it walked. The lookup-enabled sampler passes that tensor to the following capture hook, which attaches it to the decode output and passes its address to the apply kernel. The full decode graph backend retains that output per graph key, keeping each capture’s lattice alive across later captures. Replay writes fresh scores to the captured address before apply reads them. Eager proposal passes its local scores directly after the walk. Neither path reads proposal probabilities or launches another kernel for confidence. [Capture hook](../python/sglang/srt/speculative/dflash_worker_v2.py#L750) · [Graph ownership](../python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py#L217) · [Eager path](../python/sglang/srt/speculative/dflash_worker_v2.py#L1559)

Each program reads the absolute first block position, including with a compact draft KV cache. The runner zeros padded request indices, and pool row zero is reserved. These lanes neither vote nor write proposals, history or scratch. [Padding policy](../python/sglang/srt/model_executor/cuda_graph_buffer_registry.py#L649)

One extra guard addresses filtered batches. The scheduler can remove the last sampled request while retaining a false host `is_all_greedy`. The verifier still selects the sparse sampling path in that case. The opt-in sampler stages byte codes 0 for sampled, 1 for greedy with greedy verification, and 2 for greedy with sparse verification. The stock walk reads nonzero as greedy. Substitution requires every real lane to be 1. This uses the existing scheduling information with no D2H copy and no extra staging launch. The eager worker also checks its actual sparse-verifier route. [Sampler](../python/sglang/srt/speculative/dflash_worker_v2.py#L317) · [Sampling batch filter](../python/sglang/srt/sampling/sampling_batch_info.py#L466)

## History and larger windows

Final prefill seeds the ring from the complete request fill buffer, including the cached part of the prompt. The next bonus is written at the device prefix length. Mixed decode tails retain their existing history, and disaggregated decode seeds on admission. After verification, the device count masks the store of accepted drafts and bonus. Reused and retracted rows are bounded by the new absolute anchor and freshly seeded window. The store's padded column count is now a host-computed constexpr. [Seed](../python/sglang/srt/speculative/dflash_worker_v2.py#L728) · [Disaggregated admission](../python/sglang/srt/speculative/dflash_disaggregation.py#L21) · [Commit](../python/sglang/srt/speculative/dflash_worker_v2.py#L3050)

For 32 request slots plus reserved row zero, the int32 token table uses **2.0625 MiB** at W=16,384, **8.25 MiB** at 65,536 and **16.5 MiB** at 131,072. The 33 int32 scratch keys add 132 bytes. History indexing and key decoding require a power-of-two W. At 131,072 the largest possible packed key is below 2.23 million, well within int32. Absolute positions around 86,000 fit at all three settings. A larger W retains older tokens and increases the number of launched tiles from 128 to 512 or 1,024 per request. The tests cover both larger sizes.

## Verification

Run the following single command on the judge host. The latency test prints its lines even with pytest capture enabled.

```bash
docker exec okc-serve bash -c 'cd /work/serving/wt-astra-dp && PYTHONPATH=$PWD/python python3 -m pytest -q -x -p no:cacheprovider ASTRA_NOTES/test_lookup.py'
```

All nine CPU cases passed in this worktree. They run the lookup kernel bodies with NumPy masked loads, shuffled search tiles and independent reference results. Confidence tests use strided FP16 and FP32 lattices, depths 1 through 3, random paths, ties, NaN and infinite rows, strict cutoff equality and a cutoff one FP32 ULP higher. Legacy cases use the full bypass. [Tests and numerical reference](test_lookup.py#L605) · [CPU harness](lookup_cpu.py)

A separate CPU check used the nine b115 F1 dense lattice dumps. On all 1,971 anchors the reference path reproduced the first three recorded draft IDs. Across 5,913 cumulative confidence values (depths 1, 2 and 3), the kernel body agreed with the FP64 reference on every 0.5 cutoff decision. Maximum absolute confidence error was 4.41 × 10⁻⁷.

The command collects 27 cases, including 18 CUDA cases for the judge. The CUDA tests read the production confidence numerically, change the lattice across replays of the captured sampler, check eager proposal on short blocks, and check the U5 bypass against exact token expectations. The latency test prints eager and graph times for bypass and gate at 1, 4, 16 and 32 requests on sparse planted matches and period-four text. Net graph times subtract a trivial replay in the same measurement group. `graph_gate_delta_us` is the median paired gated-minus-bypass difference over nine groups of twelve calls. The <2 µs goal awaits the judge measurement. [Latency test](test_lookup.py#L384)

## Size against PL9q12

The incremental artifact uses three-context-line `diff -u` with stable `a/` and `b/` labels. Applying it with zero fuzz to the four files from `tree-q12s` reproduced the worktree files byte for byte. Those four input files also match `wt-codex-q12`.

| File under `python/sglang/` | Unified diff bytes |
| --- | ---: |
| `kernels/ops/speculative/dflash.py` | 5,013 |
| `srt/environ.py` | 497 |
| `srt/speculative/dflash_disaggregation.py` | 542 |
| `srt/speculative/dflash_worker_v2.py` | 6,872 |
| **Total** | **12,924** |

The full untrimmed Git diff is **412,893 bytes**. The combined patch on PL9q12s is **394,904 bytes**, an increase of **1,892** over U5 and **5,096** below the 400,000-byte limit. Applying all 38 combined file diffs to their base reproduced the four lookup files and the other 34 files from `tree-q12s` byte for byte. [Incremental patch](lookup.diff)
