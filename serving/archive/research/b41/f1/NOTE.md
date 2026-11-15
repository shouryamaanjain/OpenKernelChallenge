# F1: bit-identical fast RMSNorm (Batch 41)

## Files and how to use them
**Ready to apply:**
- `f1.diff`: applies to wt-b with `patch -p1` (dry run clean). It also applies to wt-c and snap-N1, whose
  `muse_spark_layers.py` is the same file (sha256 930e66da715bae57).
  - Two new files:
    - `python/sglang/kernels/jit/csrc/muse_spark/rms_norm_torch_order.cuh`;
    - `python/sglang/kernels/ops/layernorm/muse_spark_rms_norm.py`.
  - Two edits:
    - `python/sglang/kernels/ops/layernorm/__init__.py`: registry entry `layernorm.muse_spark_rms_norm_torch_order`,
      JIT, CUDA only;
    - `python/sglang/srt/layers/muse_spark/muse_spark_layers.py`: the call site.
- `tree/`: the same four files, in tree layout.
- `make_f1.py` (+ `.log`):
  - formats with the pre-commit pins (ruff 0.15.1, isort 7.0.0, clang-format 20.1.7);
  - checks that the sources are ASCII only;
  - rebuilds `f1.diff`;
  - dry-runs it against wt-b.

**For you to run:**
- `compile_check.sh`: a CPU-only nvcc build of the three specialisations. It reports registers, spills, and the SASS
  shape (FFMA count before the first shuffle, MUFU.RSQ). Only while no rig server runs: I did not compile, because a
  rig server was up.
- `test_f1_bitexact.py`: the GPU test (below).
- `time_f1.py`: the GPU timing (below).

**Torch's side:**
- `torch_sass/`: torch's own SASS for `vectorized_layer_norm_kernel<BFloat16, float, true>`, extracted from the
  judge image's `libtorch_cuda.so` with `cuobjdump`.
  - `rms_bf16.sass` is the raw dump; `excerpt_full.txt` is the compact listing.
- The torch sources read are in `research/b40/ext_torch/` (commit 5c48869, the image's torch 2.14.1+cu130).

**Run:**
```
docker exec -e CUDA_VISIBLE_DEVICES= okc-serve bash /work/serving/research/b41/f1/compile_check.sh
docker exec okc-serve bash -c 'cd /tmp && PYTHONPATH=/work/serving/wt-b/python python \
    /work/serving/research/b41/f1/test_f1_bitexact.py --real /work/serving/rig/models/muse-L5-rank32-real'
docker exec okc-serve bash -c 'cd /tmp && PYTHONPATH=/work/serving/wt-b/python python \
    /work/serving/research/b41/f1/time_f1.py'
```
- Without `f1.diff` in the tree, both GPU scripts load the research wrapper and point it at the research `.cuh` by
  absolute path (`load_jit` accepts that). The tree is not touched.
- After applying `f1.diff`:
  - add `--module` to the test: it checks `MuseSpark1xRMSNorm` (with and without a weight) and
    `MuseSpark1xRMSNormWithInputScale` end to end, including a misaligned input that must take the torch path;
  - run `time_f1.py --no-pdl` once to see what PDL is worth.

## Where it is used, and when
**Call site:** `MuseSpark1xRMSNorm.forward` and `MuseSpark1xRMSNormWithInputScale.forward` now call `_rms_norm`. It
uses the JIT op when `can_use_rms_norm_torch_order(x, weight)` holds, and `F.rms_norm` otherwise.

**Covered sites in a decode step** (all bf16):
- pre-expert norm (H 4096), x 62;
- final norm (8192);
- embed norm (8192, no weight);
- last layer's post-FFN norm (8192, input scale, no weight in the norm);
- the eager-tail norm.

**The predicate holds exactly when torch would run the kernel being reproduced** (V: `layer_norm.cpp:326-369`,
`layer_norm_kernel.cu:1162-1174`) **and the op supports the shape:**
- CUDA, not ROCm (`_is_cuda`);
- `x` bf16, 2-D, contiguous, 8-byte aligned;
- H a multiple of 512 and at most 8192;
- weight None, or bf16, contiguous and 8-byte aligned;
- no autograd.

Anything else, e.g. the layer-0 input norm on the fp32 stream (mixed dtypes, torch's composite path), keeps
`F.rms_norm`.

**Row counts: all of them, decode, verify and prefill (including SP shards and the 16K gathered expert input).** The
op is bit-identical at every row count, so there is no numerics reason to restrict it.
- `time_f1.py` covers up to 16,384 rows. At large row counts torch's kernel is bandwidth-bound and should be about
  equal; it reads x twice, we read it once.
- If prefill shows a regression, add `x.shape[0] <= 512` to the predicate. That is a one-line change and stays
  bit-identical.
- Under `torch.compile` the op behaves like the other JIT ops Muse already calls (`norm_residual`, `norm_gate`).

## The arithmetic copied from torch, and where it rounds
Every step below is the same fp32 operation, in the same order, with the same rounding.

**Sources:**
- V-src: torch source at commit 5c48869 (`layer_norm_kernel.cu`).
- V-sass: torch's SASS from the image (`torch_sass/excerpt_full.txt`).
- M: the rig trace.

1. **Launch** (V-src :1094, 1107; M): one CTA per row; `dim3(32, 4)` = 128 threads; 24 B dynamic shared memory.
   - Thread `t = threadIdx.x + 32 * threadIdx.y` owns the 4-element chunks `t, t + 128, t + 256, ...`
     (`vec_size = 4`, 8-byte loads).
   - Ours: a 1-D block of 128 threads with the same `t`, so the same warps.
2. **Per-thread sum of squares** (V-src :220-226; V-sass 0x1e0-0x2c0):
   - in chunk order, then element order 0, 1, 2, 3 within the 8-byte chunk;
   - each step is one `FFMA acc = v * v + acc` (nvcc's default contraction of `sigma2 + val * val`; the SASS shows
     four FFMAs per loaded chunk);
   - rounding: once per FFMA.
   - Ours: `__fmaf_rn(v, v, sum)` in the same order. The FMA is explicit, so our build flags cannot change it.
3. **Warp tree** (V-src :228-231; V-sass 0x2e0-0x380): `SHFL.DOWN` 16, 8, 4, 2, 1, each followed by
   `FADD own + peer`. Ours: the same. FADD is commutative, so only the association matters, and it is identical.
4. **Cross-warp tree** (V-src :237-254; V-sass 0x540-0x660):
   - offset 2: warps 0 and 1 add warps 2 and 3;
   - offset 1: warp 0 adds warp 1;
   - result `(w0 + w2) + (w1 + w3)`. Ours: the same expression in thread 0.
5. **Mean square** (V-src :257; V-sass 0x6c0-0x720): `sum / float(H)`, an IEEE round-to-nearest division (MUFU.RCP
   plus Newton FFMAs, with a slow path).
   - Ours: `__fdiv_rn`. Any correctly rounded division gives the same bits, and H is a power of two anyway.
6. **rstd** (V-src :296; V-sass 0x870-0x8c0): `FADD ms + eps`, then non-flush-to-zero `rsqrtf`.
   - The SASS shows: if |x| < 2^-126 scale by 2^24, MUFU.RSQ, rescale by 2^12.
   - Ours: `math::rsqrt<float>` = `rsqrtf` with no fast-math and no ftz (the JIT default; `--use_fast_math` is
     opt-in, `kernels/jit/utils/arch.py:201-204`), i.e. the same expansion.
   - eps: torch casts the double eps to float in `RmsNormKernelImpl`; our launcher does `static_cast<float>` of the
     same double.
7. **Output** (V-src :320 / :334; V-sass 0x9d0-0xba0):
   - `FMUL rstd * x`, then `FMUL gamma * (...)`, then `F2FP.BF16.F32.PACK_AB` (round to nearest; c10's
     `BFloat16(float)` is `__float2bfloat16` on sm_80+);
   - without a weight: `FMUL rstd * x` and the pack;
   - ours: `__fmul_rn` twice, then `cast<bf16_t>` = `__float2bfloat16_rn`;
   - rounding: one RN to bf16 per element.
   - The bf16-to-fp32 conversions on both sides are exact shifts.

**Inputs that are not finite.**
- **Denormals:** neither build flushes them, so they take the same paths.
- **inf / NaN rows:**
  - an inf gives `rstd = 0`, so the outputs are `0 * x` (signed zeros) and `0 * inf = NaN`;
  - a NaN gives NaN everywhere;
  - both kernels execute the same instructions on the same values;
  - the test compares bit patterns, so these rows are checked too.

**What differs: only the load schedule.**
- Torch issues one 8-byte load per loop iteration and does not unroll (V-sass: one `LDG.E.64` per trip of the loop at
  0x1e0), so a row of 4096 costs 8 serial L2 round trips, and 16 at 8192.
- It then reads x again and reads gamma with 16-bit loads (4 `LDG.E.U16` per chunk).
- Ours issues all chunk loads up front and keeps x in registers.

**What I am not sure is bit-exact:** nothing algorithmic is left open. The FFMA contraction was the open question
in Batch 40, and the SASS settles it. Three things are only verified by the GPU test, not by reading:
1. **Our compiled SASS.** Expected: 32 / 64 FFMAs in element order, the same rsqrt expansion, and no contraction of
   the two output FMULs. `compile_check.sh` prints the FFMA count before the first SHFL and the MUFU.RSQ count.
2. **Output bit patterns for NaN** depend on the pack instruction: F2FP.BF16 on both sides, expected identical.
3. **That every Muse call site's tensors pass the predicate as expected.** The test's `--module` part plus a server
   hidden-dump pair against snap-N1 cover this.

## Why the launch can overlap the previous kernel (PDL)
- **Built with `kUsePDL = is_arch_support_pdl()`** (sm_90+) and launched with `enable_pdl`.
  - Before `griddepcontrol.wait` the kernel loads only the weight. No kernel writes it, so it is safe.
  - Every load of x and every store comes after the wait. Storing earlier would be unsafe: the output buffer comes
    from the stream-ordered caching allocator and may still be read by the producer.
  - The trigger is at the very end.
- **Producers:**
  - **Pre-expert norm on a real TP8 rank:** the pooler's `all_gather` kernel (`muse_spark_all_gather.cuh`). It is
    PDL-launched and triggers dependents right after its push phase, before it polls. Our CTAs can therefore be
    resident and have their weights loaded while the gather spins, then wait for its completion.
  - **Rig (TP1):** the pooler's cuBLAS GEMM or split-K reduce. The trace shows 0.03 us gaps between nvjet kernels and
    the tree's PDL kernels, so cuBLAS triggers.
  - **Final norm:** a torch cast. **Embed norm:** an embedding gather. Neither triggers, so PDL only overlaps launch
    processing there.
- **Consumers:** `moe_kernel` is not PDL-launched, so our trigger does not let it start early.
- **What it buys** is about the 0.4 us launch gap per layer, plus overlap of the weight loads. The bulk of the saving
  is the load schedule (about 6.2 -> about 2.2 us, E). `time_f1.py` vs `--no-pdl` separates the two.

## Register and shared-memory budget (E; `compile_check.sh` prints the real numbers)
- **Per thread:** x and the weight, each `H / 512` chunks of 8 B, i.e. 2 registers per chunk:
  - H 4096: 16 + 16 data registers;
  - H 8192: 32 + 32;
  - plus about 15 of overhead;
  - so about 50 / about 90 registers.
- **Shared memory:** 20 B static (4 warp sums + rstd); no dynamic shared memory.
- **Occupancy:**
  - 128-thread CTAs; at 90 registers, 5 CTAs per SM (H 8192).
  - At decode, 8-256 CTAs on 132 SMs, so occupancy does not matter.
  - At 16K prefill rows: memory-bound with 16-32 independent 8-byte loads in flight per thread, so it should still be
    near bandwidth.
- **Spills:** none expected. `compile_check.sh` greps `-Xptxas -v` for spill stores.

## What must hold for it to stay bit-exact if torch changes
Re-check all of this on any torch upgrade: run `test_f1_bitexact.py` and re-dump torch's SASS with the `cuobjdump`
command in `torch_sass/`.

1. **Dispatch:**
   - `F.rms_norm` on same-dtype CUDA input still goes to `_fused_rms_norm` (`layer_norm.cpp:368`);
   - the bf16 path is still `vectorized_layer_norm_kernel` when pointers are 8-byte aligned and `N % 4 == 0`
     (`layer_norm_kernel.cu:1171-1174`);
   - a new dedicated RMSNorm kernel, a two-pass variant for large N, or a changed `vec_size` breaks the copy.
2. **Geometry:** `num_threads()` stays 128 and the block stays `(32, num_threads() / 32)`. A different `blockDim.y`
   changes the cross-warp tree.
3. **Order and contraction:**
   - `compute_stats` keeps the chunk-major / element-minor order with FFMA;
   - the shuffle-down tree stays 16..1;
   - the cross-warp tree keeps its upper-half-into-lower-half shape.
4. **Final steps:**
   - `sigma2 / float(N)`, then `rsqrt(sigma2 + eps)` with non-ftz `rsqrtf`;
   - `gamma * (rstd * x)`;
   - RN conversion to bf16;
   - eps narrowed to float on the host.
5. **Build flags:** torch built without `--use_fast_math` / ftz, and our JIT build likewise. Never add
   `get_activation_cuda_cflags()` to this op.
6. **The test's own assumption:** the effective weight is the tensor `F.rms_norm` receives. It is: `_get_effective_weight`
   is the same object on both paths.

## Expected result
**`time_f1.py`:**
- solo: torch about 6.2 us at 8 rows / H 4096 and about 10.7 us at 8 rows / H 8192 (the rig trace's numbers); ours
  about 2-2.5 us (E);
- after_gemm "saved": about 4 us per call at 8-32 rows.

**Rig decode anatomy:** the pooler branch should drop from 37.6 to about 33.5 us at 1 request (Batch 40,
`decode_glue_plan.md`).

**Server pair against snap-N1:** bit-identical hidden dumps, with no tolerance.
