# Batch 70 job 1: independent check of V8's eager-loading block

The block is `srt/entrypoints/engine.py` L1922-1926:

```python
if cfg.layernorm_sp_lend_experts:
    os.environ.setdefault("CUDA_MODULE_LOADING", "EAGER")
```

Read on snap-V8, CPU only. Labels:
- **V:** read in code, the image or the logs.
- **I:** inference.
- **E:** estimate.

## Verdict

**The block does what it intends** for every process that runs model kernels on the judge's launch path. Nothing in
the tree, torch 2.14 or the image overrides it. It costs memory and startup time, but nothing else changes in
behaviour.

**Two caveats:**
1. **EAGER covers only modules loaded at startup.** Kernels whose module is first loaded mid-run still load mid-run:
   - Triton specialisations compiled at first use. Example: the qk-norm config buckets by `n_rows`, and Triton
     specialises integer arguments on divisibility by 16.
   - Any `load_jit` .so or nvrtc / CuTe DSL module first loaded after ready.

   So EAGER narrows the lazy-load hazard but does not close it. Check on the rig (R-a below).
2. **On the rig, the V8 judge-shaped 1-user rung OOMed.** `rig/logs/shape-V8.out`: 4,363 MiB free at ready, then a
   128 MiB allocation failed in the first 16K prefill. This is a rig artifact, not a judge risk: four ranks add
   2.2 GB each on one 80 GB GPU while the KV pool is pinned (`MAX_TOTAL_TOKENS` 110,000). On the judge the pool is
   sized after the eager modules load and absorbs most of them (section c). Rerun the rig shape with KV lowered by
   about 8.8 GB worth of tokens (for example 70,000), or with fewer ranks.

## (a) Does it run before every process that initialises CUDA?

**Launch path (V).** The judge runs `python -m sglang.launch_server` (its startup log carries the "python -m
sglang.launch_server is still supported" warning).
- `launch_server.py` `run_server` calls `http_server.launch_server` (L3125).
- That calls `Engine._launch_subprocesses` (engine.py L1129).
- That calls `server_args.resolve_once()`, then **`_set_envs_and_config(server_args)` (L1155)**, then
  `_launch_scheduler_processes` (L1221) and `_launch_detokenizer_subprocesses` (L1329).
- All are `mp.Process` with the start method `spawn` (set at L2000 inside `_set_envs_and_config`).

So every scheduler process (8 ranks; each holds the target model, the DFlash draft model, NCCL and the HiCache
threads) and the detokenizer starts as a fresh interpreter **after** the variable is set, and inherits it.

**The launcher process itself (V / I).**
- **CUDA initialises before the block (V).** Argument resolution calls `torch.cuda.get_device_capability()`
  (`arg_groups/overrides.py` L512, L581, L631; `model_hook.py` L341; `attention_hook.py` L339 / 371 / 387).
- **So the launcher stays lazy (I).** The driver reads `CUDA_MODULE_LOADING` at its initialisation.
- **That does not matter (V).** The launcher (tokenizer manager, HTTP server) runs no model kernels and holds no GPU
  context: the rig's process list at ready shows only the four rank processes ("GPU MiB per rank at ready: 18892 ×4").
- **The detokenizer** does not use CUDA (no `torch.cuda` in `detokenizer_manager.py`), and it does not appear in
  that list.

**Inheritance works, but only by `os.environ` (V).** torch 2.14 does not write the variable: no torch library,
Python file or `.so` contains the string, apart from a print in `utils/collect_env.py`. So `setdefault` finds it
unset and sets it, and the spawned children inherit it. The rig measured exactly that: 18,892 against 16,830 MiB per
rank.

**Environment on the judge (V).** The image has `CUDA_MODULE_LOADING` unset, and the judge's `launch.env` sets only
`SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN` and `SGLANG_TIMEOUT_KEEP_ALIVE` (`/api/v1/serving`). `setdefault`
therefore takes effect. If the judge ever set the variable itself, its value would win; that is the intended
`setdefault` behaviour.

## (b) Anything else that reads or overrides `CUDA_MODULE_LOADING` (V)

The only reader is the CUDA driver. In the image (`/opt/sglang/lib/python3.12/site-packages`):
- `torch/utils/collect_env.py` prints it;
- `nvidia_cutlass_dsl` `jit_executor.py` L1101 and `flashinfer/msa_ops/_nvfp4_*_sm100.py` mention it in comments only;
- no `.so` in torch, flashinfer, sgl_kernel, tvm_ffi, triton, deep_gemm or nccl contains the string.

In snap-V8, the block itself is the only occurrence.

## (c) What eager loading changes

**Every module loaded at startup is loaded in full, instead of per kernel at first launch:**
- the cudart-registered fatbins: torch, cuBLAS / cuBLASLt, NCCL, flashinfer and sgl_kernel AOT `.so`, and our
  `load_jit` `.so` modules;
- tvm-ffi `load_jit` modules: the `.so` is dlopened, so all of its functions load at that point. Ours load at weight
  load (lending, `load_kernels`) or at capture (the four expert-kernel builds, verify attention).

The rig cost: **+16 s to ready, +2,182 MiB per rank process.**

**Unchanged:**
- **Kernel selection:** cuBLAS / cuBLASLt heuristics, handles and the selected kernels are the same; the loading
  mode does not change which kernel runs.
- **NCCL:** init, buffers and runtime connect are the same.
- **CUDA graph capture:** the same, minus the first-launch module resolution inside a capture, which flashinfer's
  comments call a hazard.

**KV pool sizing.**
- **Which path (V):** with our flags (prefill graphs to 2,048 < chunked prefill 16,384),
  `post_capture_kv_sizing_planned` is False (`arg_groups/overrides.py` L1846-1854). So the pool is sized
  **before** capture (`kv_pool_runtime.py`'s post-capture resize is not active).
- **Formula** (`mem_cache/kv_cache_configurator.py` L2990-3005):

  > budget = free memory after the weights − `pre_model_load_memory` × (1 − `mem_fraction_static`)

  `pre_model_load_memory` is measured after the parallel / NCCL init and before the weights
  (`distributed/bootstrap.py` L193-223).
- **Before the baseline:** modules loaded at context creation (torch, cuBLAS, NCCL: the bulk) are resident before
  that measurement. They lower both terms: the pool shrinks by about 2.2 − 0.27 × 2.2 ≈ **1.6 GB per rank**, and the
  end-state free memory (the slack) is about **0.6 GB smaller**.
- **After sizing (V):** modules loaded during capture raise the peak directly. The rig shows prefill-capture
  "mem usage" of 6.67 against 4.93 GB GPU-wide for 4 ranks, about **+0.4 GB per rank**.
- **Net on the judge (E):** the KV pool is about 1.2-1.6 GB per rank smaller (about 4% of it: still above the
  32-user demand, 3.6M against 2.75M tokens), and the peak is about +0.6..1.0 GB per GPU against V7. That is well
  inside V7's roughly 10 GB headroom to stock + 2 GB.

**Startup budget (V).** No startup limit is documented.
- `/api/v1/serving`: checks have `deadline_min: 40`.
- `llms.txt` L185: "Each submission uses a whole 8×H200 node for up to 90 minutes".
- Judged startups so far: 271-341 s, checks about 12.5 min, scored runs about 30 min. +16..30 s is harmless.

## (d) Public reports (generic searches)

- I found **no report of EAGER causing hangs or failures** in PyTorch 2.x / CUDA 12-13 multi-process servers. That
  is absence of evidence, not proof.
- **NVIDIA's lazy-loading guide:**
  - lists the costs of EAGER (startup time, memory: the large libraries hold tens of thousands of kernels and an
    application uses about 5%);
  - warns that with lazy loading, an application that takes nearly all VRAM at startup can later fail to load a
    module. That is a point for EAGER under a high static fraction.
- **Forum reports on the lazy-loading side of the problem:**
  - a TensorRT inference stall attributed to a mid-inference module load taking the driver's write lock and
    stalling concurrent launches;
  - a cross-stream wait hang (CUDA 13.0) fixed by `CUDA_MODULE_LOADING=EAGER`.

Sources:
- https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/lazy-loading.html
- https://forums.developer.nvidia.com/t/lazy-loading/261135
- https://forums.developer.nvidia.com/t/pthread-rwlock-rdlock-is-taking-very-long-during-trt-executioncontext-enqueue/362467
- https://forums.developer.nvidia.com/t/deadlock-when-using-custreamwaitvalue32-custreamwritevalue32-for-async-cross-stream-ordering/353972

## (e) The condition

**The hazard is not lending-specific (I).** It needs two things:
1. a kernel that spins on other work: NCCL collectives, the custom all-reduce, or our persistent expert kernel's
   inter-CTA waits;
2. a module loaded for the first time while that kernel runs.

Every multi-rank server has the first. SGLang #33642 is a stock path.

**The options:**
- **`tp_size > 1`:** changes stock behaviour for every multi-GPU user (+2 GB per GPU, +startup). A maintainer would
  likely reject it as a default.
- **`--enable-layernorm-sp`:** covers SP's eager collectives between graph segments. M ran a full ladder with SP and
  without lending, so the evidence does not point there.
- **Lending (as built):**
  - It matches the evidence: both hung or at-risk trees lend, and lending adds a copy stream and a read-back stream
    beside cross-rank waits.
  - It keeps stock untouched, and its comment explains why.
  - A maintainer would likely accept it as "the feature that adds concurrent streams opts into eager loading",
    though they might prefer an explicit option.
- **The cleanest PR form:** an explicit server argument (for example `--cuda-module-loading {lazy,eager}`, default
  lazy) that lending's hook turns on. That means more bytes and a flag in the conf.

**Recommendation: keep the lending key for V8.**

## Rig checks before V8 replaces V7

- **R-a. Mid-run module loads that EAGER cannot cover.** After ready, snapshot the Triton cache
  (`$TRITON_CACHE_DIR` or `~/.triton/cache` in the container) and the sglang JIT cache. Run the judge-shaped
  1 → 4 → 16-user rungs, then list new entries. Each new entry is a module first loaded mid-run, still a hazard under
  EAGER.
  - Known candidate: the Triton qk-norm, whose `block_m` buckets by `n_rows` (<1024 / <8192 / <65536 / larger)
    and whose `n_rows` argument is specialised on divisibility by 16. An eager pass of a new bucket or parity
    compiles mid-run.
  - Fix for any found: a startup warm-up of eager passes at those sizes.
- **R-b. The OOM'd V8 shape run.** Rerun it with a lower `KV` (the pool is pinned on the rig), or compare at TP 2,
  to separate the rig artifact from anything real.
