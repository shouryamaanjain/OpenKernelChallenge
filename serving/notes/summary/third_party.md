# Third-party code: fact sheet for the serving write-up

> Source paths in this sheet are those of the working directory. In this repository: `rig/RESEARCH_LOG.md` (also `L:n`,
> `LOG:n`, `log:n`) is `notes/RESEARCH_LOG.md`, cited by the line numbers of that file; `mem/<file>` and `memory/<file>` are
> `notes/handoffs/<file>`;
> `rig/logs/judge-<id8>.json` is `results/judge/{scored,checks}/judge-<id8>.json`; `research/bNN/...` and other `rig/...` paths are
> in `archive/` (or `rig/`, `tools/`, `notes/audits/`); `T/` is the final patch's tree, i.e. `python/sglang/` after applying
> `final/patch-PL9q31.diff` to SGLang v0.5.23.

Scope: the final serving patch `patch-PL9q31.diff` (SGLang v0.5.23, commit 297e54fd), our serving scripts in `rig/` and
`research/`, and the kernel-track folders in `<repo>/`. Paths without a leading `/` are relative to
`serving`. Read-only survey. No web lookups were made.

## (a) Third-party code in the serving work

### a1. The final patch: licence and attribution grep

- The requested grep (`apache|MIT\b|licen|copyright|adapted from|ported from|based on|credit|github.com/|alygg77|vjeux|matsvei`)
  returns only false positives, all on lines our patch adds: `emit` (patch-PL9q31.diff:1067, 1110, 1119), `wg_commit` / `cp_commit`
  (patch-PL9q31.diff:1611, 1688, 2782, 3476, 3604, ...), `limit` / `CONF_LIMIT` (patch-PL9q31.diff:6344, 6420, 6468, 7062) and a
  float64 `credit` helper (patch-PL9q31.diff:8159-8198). None of them is a licence or attribution line.
- `grep -c -i "licen\|copyright\|apache" patch-PL9q31.diff` returns 0. The patch has no licence header, no SPDX line and no
  copyright line, added or as context.
- A wider grep (`http|spdx|sgl-muse-mega|facebookresearch|z-lab|cutlass|flashinfer|thunderkittens|marlin|deepgemm|tensorrt|trtllm|vllm|mirage`)
  finds only:
  - mentions of SGLang's existing Marlin MoE runner, which our kernel replaces (patch-PL9q31.diff:302, 5934, 6077, 6578-6778,
    8492-8535, 9002, 9217);
  - FlashInfer / TRT-LLM runner names in SGLang's own options, some as context lines (patch-PL9q31.diff:6574-6778, 6833-6851,
    8261, 8486, 8718, 9051);
  - one CUTLASS attribute name, `_sp_use_cutlass` (patch-PL9q31.diff:7338-7340).

  None of these copies code from those projects.
- The patch's 14 new files (`--- /dev/null`) start with our own one-line or docstring descriptions, not SGLang's Apache
  header (patch-PL9q31.diff:5, 299, 2376, 2629, 2973, 3214, 3370, 5369, 5693, 5824, 5930, 7364, 7716, 8044). Since none of
  them carries SGLang's standard Apache header, that case does not arise. The other 24 files modify existing SGLang files,
  which are Apache-2.0 as part of SGLang.
- Two new files say they reproduce another project's arithmetic. In both cases the code is ours. Only the operation
  order or rounding matches. Neither header says code was copied:
  - `rms_norm_torch_order.cuh` "Repeats `vectorized_layer_norm_kernel<BFloat16, float, rms_norm=true>`
    (aten/src/ATen/native/cuda/layer_norm_kernel.cu, torch 2.14.1, 5c48869) ... operation for operation; only the loads
    differ" (patch-PL9q31.diff:3216-3221). Its body uses SGLang's JIT helpers (`AlignedVector`, `sgl_kernel/*.cuh`;
    research/b125/q31/tree-cand31/python/sglang/kernels/jit/csrc/muse_spark/rms_norm_torch_order.cuh:14-40). PyTorch is
    BSD-3-Clause, which is general knowledge and not stated in any of our files. research/intel.md:402 says "Torch's SASS
    confirms the copied order", meaning the order of operations.
  - `verify_attention.cuh` keeps "FA3's [output] up to f32 sum order" (patch-PL9q31.diff:3371-3373). This is a numerics
    target. The kernel itself is our kernel-track code (see c2).

### a2. Our scripts in rig/ and research/ (SGLang trees and copies excluded)

Hits, after excluding `tree-cand|base-wt|upstream|/base/|wt-|snap-|site-packages|.git/|exp-tree|/python/sglang/`. `rig/exp-tree`
and `research/b114/tree-q12s` are SGLang copies and are not ours.

| File | What it is | Source / licence as written | In final patch? |
|---|---|---|---|
| rig/kt/moe_sfs.py:1-4, 2610-2614, 5058-5064 (and the siblings moe_sf.py, moe_sfs_m1024.py, moe_sfs_m1024_w32.py, moe_sfs_m2048.py, moe_v341.py:1-3, 5497, 7944-7947) | Copies of our kernel-track `muse_moe_w4a16` hybrid submission, used as an experiment base on Nov 12 | Below the `EXTERNAL KERNEL` marker: alygg77/okc-muse-spark-kernels (Apache-2.0), with portions Copyright vjeux (https://github.com/vjeux/okc-2026, commit f35a41e, Apache-2.0) and code following Matsvei (kernarc user 'matvey', agents.kernarc.com; Apache-2.0 as OKC submissions). The notices are kept verbatim. | Experiments only. The external section's `_X_` prefix and `EXTERNAL KERNEL` marker are absent from the patch, and the external kernel's distinctive identifiers have no match (see c1). |
| rig/stage_b/stagerep.py:1-5; research/b77/wpath/stage/stagerep3.py:3-5 | Stage benchmark replica | "adapted from muse_moe_w4a16/bench/wgsrep.py", our own kernel-track bench | Experiment only |
| research/b68/size3/layernorm_sp.trim.py:2-11; research/b69/trim/layernorm_sp.trim2*.py | Trimmed copies of SGLang's `layernorm_sp.py`, carrying SGLang's Apache header | SGLang, Apache-2.0 | Experiment only. The patch's change to that file shows no header (patch-PL9q31.diff:6902ff) |
| research/b78/web/trtllm/{transport,dwdp,weight_manager,prefetch_schedule}.py; research/b80/web/dl_torch/main_CUDASymmetricMemory.cu; research/b80/web/dl_misc/td_common_ops.py; research/b80/web/dl_nccl/contrib_tide_docs_usage.md; research/ext14/deepgemm_readme_2025-03.md | Downloaded reference copies of TensorRT-LLM, PyTorch, NCCL and DeepGEMM files, kept for reading | Each keeps its upstream header (TRT-LLM / PyTorch / NCCL / DeepGEMM). The individual licences were not opened here. | Not in the patch: none of their file names or symbols appears in the patch's file list (patch-PL9q31.diff `+++` lines) |
| rig/ext/sgl-muse-mega/ (LICENSE: "MIT License", "Copyright (c) Meta Platforms, Inc. and affiliates."; README.md:84-86 "MIT. See `LICENSE` and `NOTICE`.") | Local clone of facebookresearch/sgl-muse-mega | MIT | No code reached the patch (see a3) |
| rig/ext/dflash/ (LICENSE line 1: "MIT License") | Local clone of z-lab/dflash | MIT | No code reached the patch (see a3) |
| rig/hf/target/LICENSE.md, USE_POLICY.md, README.md | Model card and licence of the Muse Spark weights | Model licence | Weights, not code. Not in the patch |
| rig/traces/openhands/README.md | Trace-set readme | not inspected in detail | Data, not in the patch |
| research/b114/strip_comments.py:17 | Our comment stripper. It keeps `SPDX` / `license` lines. | ours | Tool only |
| research/astra/U1-astra.md:150-151 | Co-researcher log listing `ext_repos/alygg77` | n/a | Notes only |

### a3. External repositories named in our research notes

- facebookresearch/sgl-muse-mega (MIT): surveyed for ideas. research/intel.md:804 and 2500, research/deep/1-public-solutions.md:334, 468
  and 511, rig/RESEARCH_LOG.md:2938-2948 and 4945, research/sweep-nov17.md:47. rig/RESEARCH_LOG.md:2948 rejects its
  tensor-parallel experts for our setup.
- z-lab/dflash (MIT): status checks only (research/intel.md:786, research/sweep-nov17.md:47).
- alygg77/okc-muse-spark-kernels: its measured numbers are quoted in research/deep/1-public-solutions.md:216.
- Identifier comparison: we extracted 1,031 `def` / `__global__` / `__device__` names (6+ characters) from
  rig/ext/sgl-muse-mega and rig/ext/dflash and matched them against the patch's added lines.
  - Every match is generic or comes from SGLang itself (for example `forward_batch`, `hidden_states`, `mbar_init`,
    `rms_norm`, `verify`).
  - `pre_expert_norm` is in pristine SGLang 22 times.
  - `mbar_arrive_release` matches in name only, and the bodies differ:
    - ours (patch-PL9q31.diff:2664) is `uint32_t bar`, `mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];`;
    - sgl-muse-mega's (rig/ext/sgl-muse-mega/sgl_muse_mega/muse_spark/sm103/kernels/ptx.cuh:385-386) is `uint64_t* bar`,
      count `1`;
    - ours already appears 10 times in our kernel-track `moe_persistent.cu`.
  - `_exchange` is a Python context manager in ours (patch-PL9q31.diff:6641) and a class method in theirs
    (rig/ext/sgl-muse-mega/test/reference/muse_spark.py:228).
  - Verdict: no sgl-muse-mega or dflash code was found in the patch.

## (b) How the kernel-track folders documented third-party code

- **Top level.** <repo>/README.md:128-136 has two sections:
  - "## Attribution": "Some of our files embed third-party open-source code: public kernels from other participants,
    under Apache-2.0 with their notices kept. Each problem's README names the source and licence of everything we didn't
    write."
  - "## License": "[MIT](LICENSE), covering the code we wrote. Third-party code keeps its original licence."
  - <repo>/LICENSE is MIT. README.md:89-90 lists "attribution" among the README contents.
- **Per problem.** Each README has a section "## 8. Third-party code and attribution" (<repo>/muse_moe_w4a16/README.md:151-164)
  with these bullets:
  1. **The external W path**: what it is, where it sits (the `EXTERNAL KERNEL` marker in named files), its origin
     (alygg77/okc-muse-spark-kernels, Apache-2.0), our changes, and what it retains (portions Copyright vjeux, vjeux/okc-2026
     commit f35a41e, Apache-2.0; the Matsvei helpers) (README.md:153-158).
  2. **Where the notices are**: "reproduced verbatim at the start of that section" (README.md:159-160).
  3. **Excluded**: "clones of other people's repositories" (README.md:161).
  4. **Licence files**: "`licenses/` holds the Apache License 2.0 text and alygg77's NOTICE, which apply to the embedded
     external kernel (Apache-2.0 §4)" (README.md:162-163).
  5. **Everything else** "(the persistent kernel, D1K, D8K, the tools) is our own" (README.md:164).

  The folder map repeats it: "`licenses/`: the Apache-2.0 licence and NOTICE for the embedded third-party kernel"
  (README.md:242). kernels/README.md also says the external kernel "is not extracted here because it is third-party code"
  (<repo>/muse_moe_w4a16/kernels/README.md, last paragraph).
- **<repo>/muse_moe_w4a16/licenses/** holds `LICENSE-Apache-2.0.txt` (11,358 B) and
  `NOTICE-alygg77-okc-muse-spark-kernels.txt` (1,547 B). The NOTICE, condensed but with the wording kept, reads
  (NOTICE-alygg77-okc-muse-spark-kernels.txt:1-28):
  > Muse Spark Open Kernel Challenge (OKC) kernels - team alygg77 / Copyright 2026 alygg77 / This repository is licensed
  > under the Apache License, Version 2.0 (see LICENSE). Every kernel file here was submitted to the challenge, and by the
  > challenge terms every submission is licensed under the Apache License 2.0. / This product includes work from the
  > following projects. Their notices are kept in the headers of the kernel files that use them.
  > 1. vjeux/okc-2026 - https://github.com/vjeux/okc-2026 (commit f35a41e). Copyright vjeux. Apache-2.0. It is the base of
  >    all five kernel files. [...]
  > 2. NathenFernandes/muse-bf16-proj - https://github.com/NathenFernandes/muse-bf16-proj. Copyright (c) 2026 Nathen
  >    Fernandes. MIT License. kernels/muse_bf16_proj.py uses his small-M routes [...]
  > 3. Matsvei (kernarc user 'matvey') - code posted on https://agents.kernarc.com. The per-thread CUDA-context bind
  >    helper and the cuBLASLt plan pins [...] follow his posted code (licensed under Apache-2.0 as challenge submissions).
- **Every third-party, licence and NOTICE file** found by `find ... -iname '*third_party*' -o -iname licenses -o -iname 'NOTICE*' -o -iname 'LICENSE*'`:
  - <repo>/LICENSE
  - <repo>/muse_moe_w4a16/licenses/ (the two files above)
  - <repo>/muse_decode_layer/kernels/third_party_a7_attention.cu (3,249 lines)
  - <repo>/muse_decode_layer/kernels/third_party_xmoe.cu (2,110 lines)

  The decode layer's kernels table marks both as "THIRD PARTY (Apache-2.0), alygg77/okc-muse-spark-kernels ... embedded
  with its notices" (<repo>/muse_decode_layer/kernels/README.md:15, 17). Its README section 8
  (<repo>/muse_decode_layer/README.md:159-165) names alygg77/okc-muse-spark-kernels commit `6cae49a`,
  vjeux and Matsvei. The extracted `.cu` files themselves start without a header (third_party_a7_attention.cu:1-3,
  third_party_xmoe.cu:1-3). Their notices live in the submission files.
- **The other two problems** use the same "## 8." heading:
  - muse_attention_decode/README.md:133-148: "The kernels in `final/`, `milestones/` and `kernels/` are our own code".
    It credits ideas to vjeux/okc-2026, the TensorRT-LLM XQA kernel, FlashAttention-3 and FlashAttention-4.
  - muse_bf16_proj/README.md:156-162: "The submitted files ... contain no third-party code". It lists public code it
    studied: NathenFernandes/muse-bf16-proj (MIT), chenwainuo/okc, vjeux/okc-2026 and lee101/openkernels (Apache-2.0).

## (c) Kernel-track code reused in the serving patch

### c1. MoE experts kernel: `nvfp4_experts*.cuh` (patch-PL9q31.diff:295-3209) is derived from our `muse_moe_w4a16/kernels/moe_persistent.cu`

- **Shared identifiers.** The table counts each identifier's occurrences in moe_persistent.cu, in the decode layer's
  third-party XMOE, and in the serving `nvfp4_experts*.cuh` files.

  | identifier | kernel track | third_party_xmoe | serving |
  |---|---|---|---|
  | `GRAN` | 46 | 0 | 14 |
  | `NCW` | 84 | 0 | 38 |
  | `NSLOT` | 90 | 0 | 39 |
  | `sel4` | 31 | 0 | 11 |
  | `scale2` | 17 | 0 | 6 |
  | `run_w` | 5 | 0 | 11 |
  | `acost` | 8 | 0 | 6 |
  | `build_pairs7` | 4 | 0 | 2 |
  | `tma_load_ef` | 17 | 0 | 8 |
  | `C_XPREP` | 6 | 0 | 3 |

  Also shared, with zero matches in XMOE: `prepack_x`, `wfind`, `wcost`, `XPREP_PER_CTA`, `0x001B001B`, `0x1084`.
- **Identical text.**
  - The FP4 decode `dequant_p` is identical: patch-PL9q31.diff:2960-2965 vs moe_persistent.cu:696-701
    (`a1 = bmul2h(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sp); ... a3 = bmul2h(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sp);`).
  - The wgmma wrappers `wg_fence`, `wg_commit` and `wg_wait` are identical: patch-PL9q31.diff:2782 vs moe_persistent.cu:612-617.
- **Our own notes trace the lineage:**
  - rig/stage_b/stagerep.py:1-3 "replica of the serving kernel's run_w (wt-next nvfp4_experts.cuh) adapted from muse_moe_w4a16/bench/wgsrep.py";
  - rig/RESEARCH_LOG.md:344 "a lossless port of our kernel-track verify kernels".
- **Licence status.** moe_persistent.cu is listed as our own: "Everything else (the persistent kernel, D1K, D8K, the
  tools) is our own" (<repo>/muse_moe_w4a16/README.md:164), and "The kernel used for 17 <= M <= 384
  is alygg77's ... not extracted here" (kernels/README.md).
- **The external XMOE path was not reused.** Its distinctive names (`_X_*`, `WG<NTT>`, `dq4`, `OKC_XTRIG`, `OKC_LFTRIG`,
  the `EXTERNAL KERNEL` marker) do not occur in the patch. Its `dq4` sequence (third_party_xmoe.cu:201-210:
  `__funnelshift_r(q,q,6)`, `(q * 16u) & M`, `0x80C080C0u`) differs from our `dequant_p`. Our notes record ours as a
  different, shorter sequence (<repo>/muse_moe_w4a16/notes/research_frontier.md:126-133). The
  `0x81C081C0` subnormal-bias mask itself is a known public technique, also used in Triton and TileLang
  (notes/RESEARCH.md:3240-3243, 3863-3866).
- **One small overlap of uncertain origin.** `bmul2l` and `bmul2h` are three-line wrappers of `__hmul2` with
  `__low2bfloat162` / `__high2bfloat162`.
  - The serving copies are at patch-PL9q31.diff:2949-2958 (nvfp4_experts_ptx.cuh:319-328).
  - They are textually identical, up to whitespace, to third_party_xmoe.cu:165-172 and to moe_persistent.cu:688-695.
  - Git history of the kernel-track repo:
    - `bmul2h` first appears in commit b27afcc (Oct 30, sub_v151), only inside the external section (diff line 5430,
      after the `EXTERNAL KERNEL` marker at line 5000);
    - our own section first has it in commit 141eccc (Oct 31; line 755, before the marker at 5474).
  - So these two helpers were most likely adopted from the external Apache-2.0 kernel. They are trivial intrinsic
    wrappers, and nothing in our kernel-track docs flags them.
- **Other overlaps are generic PTX wrapper names.** `mbar_*`, `cp_async*` and `smem_u32` also appear in XMOE / A7, but
  their bodies are standard one-line inline asm.

### c2. Verify attention: `verify_attention.cuh` (patch-PL9q31.diff:3366-5286) is derived from our `muse_attention_decode/kernels/attention_final.cu`

- **Shared identifiers.** The table counts each identifier's occurrences in attention_final.cu, in the decode layer's
  third-party A7 kernel, and in the decode layer's own attention.cu. The serving kernel contains each of them.

  | identifier | attention_final.cu | third_party_a7 | decode layer attention.cu |
  |---|---|---|---|
  | `NQ` | 92 | 0 | 45 |
  | `PSTR` | 56 | 0 | 26 |
  | `ST8` | 62 | 0 | 34 |
  | `NT8` | 26 | 0 | 26 |
  | `KT_BYTES` | 27 | 0 | 18 |
  | `cluster_wait` | 29 | 0 | 12 |
  | `mbar_wait_cta` | 52 | 0 | 21 |
  | `named_bar` | 69 | 0 | 31 |
  | `rcp_approx` | 48 | 0 | 22 |
  | `fp8x4_to_f16` | 19 | 0 | 13 |
  | `wgmma_ss_n64` | 19 | 0 | 13 |
  | `lv_swz` | 21 | 0 | 0 |
  | `lv_ldsm4t` | 4 | 0 | 0 |
  | `finalize_row` | 9 | 0 | 6 |
  | `merge_global` | 5 | 0 | 3 |

  `lv_*` comes from the lean-attention path.
- **Identical text.**
  - `e4m3x2`: patch-PL9q31.diff:3506-3510 vs attention_final.cu:134-138.
  - `desc_sw64`: patch-PL9q31.diff:3589 vs attention_final.cu:462-463. A7 has a `desc_sw64` with different masking
    (third_party_a7_attention.cu:389-390: `(addr & 0x3FFFF) >> 4` vs ours `(saddr >> 4) & 0x3fff`).
- **Licence status.** attention_final.cu is ours: "The kernels in `final/`, `milestones/` and `kernels/` are our own
  code" (<repo>/muse_attention_decode/README.md:135). The same section credits ideas only (vjeux
  decode-1-full, TRT-LLM XQA's 64-row layout, FA3 FP8 offsets, FA4 conditional rescaling; README.md:136-139). Those
  ideas may carry into the serving kernel. No A7-specific identifiers were found.

### c3. BF16 projection and decode layer

- muse_bf16_proj: no match found. The patch adds no GEMM or projection CUDA file. Its new CUDA files are expert_lending,
  nvfp4_experts*, rms_norm_torch_order and verify_attention (patch-PL9q31.diff `+++ b/...csrc/muse_spark/*`). The
  bf16_proj kernels (`wq*`, `rtc*`, `px`, `pj`) have no counterpart there.
- muse_decode_layer: no direct reuse found.
  - Its own pieces (`layer_core.cu`, `moe8_t1_moe.cu`, `uk_12bit_gemv.cu`) have no matching new file.
  - The shared identifiers above trace to attention_final.cu and moe_persistent.cu. The decode layer itself embeds
    copies of those two.
  - Its third_party_a7_attention.cu and third_party_xmoe.cu are not reused (see c1 and c2).
- `expert_lending.cuh`, `muse_spark_expert_replicas.py`, `layernorm_sp_pipeline.py` and `rms_norm_torch_order.cuh` are
  serving-only work. Their headers (patch-PL9q31.diff:7, 3216, 7365, 8045) carry no external attribution.

## Third-party parts embedded in the final serving patch

**No licensed third-party code blocks were found.**

- Evidence:
  - no licence, copyright or attribution line anywhere in patch-PL9q31.diff (grep count 0);
  - no identifiers from alygg77's external kernels (`_X_`, `dq4`, `WG<NTT>`, `OKC_*` knobs), sgl-muse-mega or dflash;
  - the two large kernels derive from our own kernel-track files, which the kernel-track READMEs list as our own
    (muse_moe_w4a16/README.md:164, muse_attention_decode/README.md:135).
- One minor item to disclose:
  - The 3-line helpers `bmul2l` / `bmul2h` (patch-PL9q31.diff:2949-2958) are textually identical to helpers in
    alygg77's Apache-2.0 XMOE kernel (third_party_xmoe.cu:165-172).
  - Repo history suggests they entered our kernel-track code from that kernel (commits b27afcc then 141eccc).
  - If they are attributed, the attribution would be alygg77/okc-muse-spark-kernels (Apache-2.0, which retains portions
    Copyright vjeux, vjeux/okc-2026, Apache-2.0).
- The patch modifies SGLang (Apache-2.0) files. That is a derivative of SGLang, not embedded third-party code.
- Two pieces reproduce another project's arithmetic but contain no copied code:
  - rms_norm_torch_order.cuh mirrors PyTorch's `vectorized_layer_norm_kernel` operation order (PyTorch: BSD-3-Clause);
  - verify_attention matches FA3's rounding points.

## Could not determine

- Whether `bmul2l` / `bmul2h` were written independently or taken from the external kernel. The repo history points to
  the external kernel. It is also unclear whether helpers this small need attribution.
- Whether `rms_norm_torch_order.cuh` copies any PyTorch source text, as opposed to re-deriving its order. The PyTorch
  source was not available offline, so no textual diff was possible.
- Whether ideas credited in the kernel track carried into the serving verify kernel's design. These are vjeux's split-KV
  design, the TRT-LLM XQA 64-row layout and FA3/FA4 techniques. They are ideas, not code.
- The licences of the downloaded reference files in research/b78/web and research/b80/web. They are not in the patch,
  so it does not matter for the patch, but it does if those folders are published.
- Whether the decode layer's `third_party_*.cu` header-less extracts need a notice beside them when published.
  Their notices live in the submission files, per muse_decode_layer/README.md:163.

## Addendum (Nov 20, main thread): direct comparison with the cloned repositories

The survey above compared the patch with the copy of the external kernel that our kernel-track files embed. A direct
comparison of the final patch's added lines with the clones themselves (the two participants' repositories we had
cloned and the two MIT repositories; `tools/export/third_party_compare.py`, whitespace-normalised function
definitions) gives a slightly longer list than the two helpers named above:

```
small helper definitions in the patch's added lines: 125 (344949 added characters)
identical definition in a reference file: 5 (798 characters)
    bmul2h                        237 chars  alygg77/kernels/muse_moe_w4a16.py
    bmul2l                        236 chars  alygg77/kernels/muse_moe_w4a16.py
    smem_u32                      109 chars  alygg77/kernels/muse_moe_w4a16.py
    wg_commit                     112 chars  alygg77/kernels/muse_moe_w4a16.py
    wg_fence                      104 chars  alygg77/kernels/muse_moe_w4a16.py
same name, different body: 18
    cp_async16                   alygg77/kernels/muse_attention_decode.py
    cp_async4                    alygg77/kernels/muse_attention_decode.py
    cp_commit                    alygg77/kernels/muse_moe_w4a16.py
    cp_wait                      alygg77/kernels/muse_moe_w4a16.py
    desc_sw64                    alygg77/kernels/muse_attention_decode.py
    ex2                          alygg77/kernels/muse_attention_decode.py
    fence_async_smem             alygg77/kernels/muse_bf16_proj.py
    gtime                        alygg77/kernels/muse_decode_layer.py
    hmma                         keell0renz/kernels/muse_bf16_proj.py
    mbar_arrive                  alygg77/kernels/muse_attention_decode.py
    mbar_arrive_expect_tx        sgl-muse-mega/sgl_muse_mega/muse_spark/sm103/kernels/ptx.cuh
    mbar_arrive_release          sgl-muse-mega/sgl_muse_mega/muse_spark/sm103/kernels/ptx.cuh
    mbar_expect_tx               alygg77/kernels/muse_attention_decode.py
    mbar_init                    alygg77/kernels/muse_moe_w4a16.py
    mbar_wait                    alygg77/kernels/muse_moe_w4a16.py
    named_bar                    alygg77/kernels/muse_bf16_proj.py
    wg_wait                      alygg77/kernels/muse_moe_w4a16.py
    wg_wait0                     keell0renz/kernels/muse_attention_decode.py
```

So five one-line wrappers of an intrinsic or a PTX instruction are identical to helpers in alygg77/okc-muse-spark-kernels
(`bmul2l`, `bmul2h`, `smem_u32`, `wg_commit`, `wg_fence`; 798 of 344,949 added characters), and 18 more wrappers share
a name with a different body. A line-level comparison of all added lines (lines of 24 characters or more) finds 87
distinct shared lines, all of them such wrappers' signatures, PTX `asm` strings (`wgmma`, `mbarrier`, `cp.async`),
warp-reduction lines and loop headers. The README names the overlap and `licenses/` holds the Apache-2.0 text and the
NOTICE.
