# Batch 54 job 3: the router chain on a 2,048-row shard, and what overlapping it with the projection really saves

Source read (V). Times are estimates (E) for H200 / H100, 132 SMs, about 990 TFLOPS dense bf16. The judge's 16K pass is
a 2,048-row shard per rank (TP8).

## What runs (V)
**Router chain on the side stream.**
- `_use_split_bf16_router(2048)` is true: `ROUTER_GEMM_MAX_TOKENS = 8`, SM90. So the router is `gate.forward_split2`:
  `torch.mm(x, hi_t, out_dtype=fp32)`, then `acc += torch.mm(x, lo_t, out_dtype=fp32)`.
  - That is two cuBLAS bf16 GEMMs, M 2,048, N 256, K 8,192, fp32 out.
  - The second writes a temporary that an in-place add folds in.
- Then `FusedMuseSparkRouting.forward_jit`: one JIT kernel, grid = rows (sigmoid, biased top-8 of 256, renormalise,
  scale, packed ids).

**Projection on the main stream.**
- `bf16_gemm_dispatch(x, W[4096, 8192])` is plain `F.linear`, i.e. cuBLAS, on the H200.
- Neither the CuTe-DSL backend (SM100 only) nor the GEMV backend (opt-in) applies.

## Cost of the router chain at M = 2,048 (E)
**Each router GEMM.**
- 8.6 GFLOP; reads x (33.5 MB, partly L2-resident right after the boundary kernel) and 4 MB of weight.
- With a split-K / stream-K kernel that fills the GPU: about 11-15 us.
- With a plain tile kernel: only 16 (128x256) or 32 (128x128) output tiles. Each tile is 268-537 MFLOP on one SM at
  about 7.5 TFLOPS, so 36-72 us.
- cuBLAS chose split-K for this shape family at decode (log: "router chain 18.7 us, TF32 split-K"). So expect the
  first case: **about 12-20 us per GEMM.**

**Add + routing kernel:** about 4 + 5-8 us.

**Chain: about 35-50 us most likely, up to about 150 us** if cuBLAS picks a non-split kernel.

## How much of it the side stream actually hides
**The projection.**
- 137 GFLOP, about 0.19-0.22 ms.
- On Hopper cuBLAS runs this size with warp-specialized kernels that hold an SM per CTA: about 200 KB of shared memory,
  and 384 x 168 registers (the whole register file). These are usually persistent (grid ≈ SM count) with a static
  tile order.

**The router GEMMs.** They were launched first, so they get SMs first. Two cases:
- **Split-K router, ≥ about 100 CTAs for about 15 us.** It occupies the GPU and the projection starts after it. The
  overlap saves about 0, so serializing it (V1) also costs about 0.
- **Few-CTA router, 16-32 CTAs for 36-72 us.**
  - The projection runs on the other 100-116 SMs.
  - But a persistent projection's CTAs that land on the router's SMs start late and keep their static share of
    tiles, so the projection ends up to about the router's time later.
  - The saving is between 0 and the router's time, depending on the projection kernel's scheduler.

**The add and routing kernels.**
- They queue behind the router GEMMs. Once projection CTAs hold every SM's registers and shared memory, they cannot
  co-reside: they run when projection CTAs retire, often at the projection's tail.
- So in S2 the join also waits for them, and they are not hidden.

**One small effect favours serial order:** the projection then reads x from L2, where the router just pulled it.

**Conclusion: the S2 overlap hides much less than the full chain.**
- My Batch 53 figure of 40-80 us for V1's cost at every size assumed full hiding. It is an upper bound.
- **Likely 0-25 us.**

## What the bench result should decide
**`router_order_bench.py` prints, per M:**
- router alone;
- projection alone;
- overlapped (S2 order);
- serialized (V1 order).

**What to read.**
- V1's cost per lending layer = serialized - overlapped.
- Use **M = 2,048 for the judge's 16K** (1,024 / 768 for 8K / 6K). M = 4,096 is the rig's TP4 shard, not the judge's.
- The bench uses `torch.topk(sigmoid)` in place of the fused routing kernel, so the real chain is a little shorter.

**What the early gather buys.**
- At 6-8K: it removes the 0.10-0.17 ms bubble where host work (about 0.27-0.30 ms) exceeded the gather.
- At 16K: about 0, since the S2 order already hides the host work behind the 0.35 ms gather (judge estimate).
- So at 16K it is pure cost unless the judge's gather is faster than 0.35 ms.

**Rule.**
- **Keep the early gather at 16K if serialized - overlapped at M = 2,048 is ≤ about 5 us** (noise level). One rule for
  every size is then free.
- Above about 5 us, bound it to passes below 16,384 rows (e.g. ≤ 12,288).
- Also confirm at M = 1,024 / 768 that the cost stays well under the 100-170 us bubble it removes. Expected: yes, by a
  wide margin.
- **If the router alone is above about 40 us at M = 2,048:** cuBLAS took a few-CTA kernel. A split-K router GEMM would
  shorten the chain on every path. The in-tree split-K tactics do not apply: they are CuTe-DSL / SM100 only, M ≤ 32,
  and wired to `bf16_gemm_dispatch`, not to `forward_split2`'s `torch.mm`.
