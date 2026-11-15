# Batch 62 job 1: empty expert launches, and a host-known bound on the launch count

**Labels:** V = read in wt-j; E = estimate; M = measured (by you, quoted).

## (a) What an empty launch costs, and why

**What an empty route-row launch does on the GPU (V):** `moe_kernel` (K:1851-1870) sets up a few smem pointers, then
returns at the top:
`if (ROUTE_ROWS && launch_tokens[l] == launch_tokens[l + 1]) return;`
- That is one cached 8-byte load per thread and nothing else: no barrier set-up, no ctrl access, no `gen` read.
- **GPU cost:** launching a 132-CTA grid of 384 threads with about 207 KB of dynamic shared memory (231 KB in V4),
  one block per SM, plus one L2 round trip and the exit. Typically about 3-6 us back to back (E).

**Host work per launch (V):** the launcher loop (L:178-186) updates 4 fields of `p`, then calls `LaunchKernel(...)`,
i.e. `cudaLaunchKernelEx`.
- The parameter block is `Params` plus 4 `__grid_constant__` CUtensorMaps (512 B), about 0.9 KB per launch.
- `cudaFuncSetAttribute` and the tensor-map encodes run once per call (`shared_params`, L:64), not per launch.
- Typically 5-15 us of host time per launch (E).

**Your 174 us for an all-empty call is host-bound, not GPU-bound** (my reading; it needs the check below).
- The call is timed on the host (`perf_counter` around call + sync). Nothing long runs on the GPU, so the GPU waits
  for each launch to be issued. The measured time is the host's issue time:
  (174 - 55) / 7 ≈ 17 us per launch in wt-j, about 10 in V4 (with 3 layout kernels against 5).
- **In a real call the empty launches are issued while launch 0 runs** (milliseconds). Only their GPU cost lands on the
  critical path: 6 × 3-6 us ≈ 20-35 us at 16K tokens, not about 100.

**Why wt-j could look dearer per launch.** If the call is host-bound: the per-call Python / FFI overhead (route-table
`torch.empty`, 5 layout launches against 3, more FFI arguments) is spread over fewer expert launches. Nothing at the
top of `moe_kernel` changed except one more pointer in `Params`, and the dynamic smem is smaller (no `pairs` / `eid`).

**Check (1 minute, settles host vs GPU):**
1. On a rank with no local route, run `torch.cuda._sleep(20_000_000)` first, so the host gets milliseconds ahead.
2. Record a CUDA event, run the op, record a second event, and read the elapsed time.
3. Do it in wt-j (7 launches) and snap-V4 (17).
- GPU-side ≈ 55 + 7 × (3..6) us means host-bound, as I expect.
- 174 us means each empty launch really costs 17 us on the GPU.
- Optional: `nsys` on the same call shows the empty `moe_kernel` durations and the gaps between them.

**Cheapest ways to make an empty launch cheaper:**
- **If host-bound:** it matters only for all-empty calls (a rank with no local route), which are rare. Halve the
  per-launch host cost by building one `cudaLaunchConfig_t` outside the loop, and by passing the 4 tensor maps through
  a device buffer (`prefetch.tensormap` at kernel start) so the parameter block shrinks to about 0.4 KB.
- **If GPU-bound:** the early return is already the first statement. The kernel would only gain from not being
  launched at all, i.e. (b).

## (b) The bound: callers that know the call's local routes pass them; the launcher issues only what can be needed

**Launch count for a bound B ≥ the call's local routes n.**
- Launch indices go up to floor(n / FILL): a token after the last routed one starts at n, so a trailing route-less
  token can open launch floor(n / FILL) when FILL divides n.
- So `num_launches = min(floor(B / FILL) + 1, ceil(8T / FILL))`.
- **Not ceil(B / FILL).** For B = n = 20,473 with trailing route-less tokens, ceil gives 1 launch while those tokens
  belong to launch 1. Their outputs would be left unwritten (`out` is `torch.empty`).
- With lending's v2 plan every own call at ≤ 16K holds ≤ 20,472 rows (b59: 480 of 480), so 1 launch.

### Call sites in wt-j and what each knows without a new host sync

| Call | Site | Bound | Exact? |
|---|---|---|---|
| **Lending pass, own call** (SP, ≥ 5,120 rows, eager) | `muse_spark_expert_lending.py:323` (`run_experts`), from `muse_spark.py:1235-1247` | `counts` (the `[256, 8]` histogram already read back for `plan_loans`): sum of this rank's 32 experts' counts, minus the routes of every loan it lends (`loan.routes` = exactly what `mask_lent_routes` removes, from the same histogram) | **exact.** The histogram is computed from the same `topk_ids` rows, padding rows included |
| **Lending pass, borrowed call** | `muse_spark_expert_lending.py:288` (`_borrowed_outputs`) | the sum of `loan.routes` over this rank's borrowed loans; its `num_slots` is that sum already | exact |
| **SP pass below the lending floor**, or lending off | `muse_spark.py:1226-1231` -> `muse_spark_fp4_moe.py:588` | nothing on the host (no counts readback) | **none: keep the worst case.** Below the floor T < 5,120, so ceil(8T / FILL) ≤ 2, i.e. at most 1 empty launch |
| **Non-SP prefill above 1,024 tokens** (TP, each rank over all T) | `muse_spark_fp4_moe.py:588` | nothing | none. Later turns of 1-4K tokens give ≤ 2 launches |
| **Decode / ≤ 1,024 tokens** | same | - | token builds, one launch already |
| Rig benches and tests | direct | their own counts | optional |

**So the bound is passed only by lending's two calls,** which are exactly the 6K-16K passes that carry 2-6 empty
launches.

### Changes

**Python op** (`ops/moe/muse_spark_nvfp4_experts.py`):
- `muse_spark_nvfp4_experts(..., local_routes_bound: Optional[int] = None)`.
- `_route_table_ints(num_tokens, bound)` with `num_launches` = the formula above; pass `-1` to the FFI when None.
- Docstring: "an upper bound on the call's local routes (exact or larger); a smaller value drops routes".

**Lending:**
- `run_experts(..., counts)` computes `own_routes = int(counts[rank*32:(rank+1)*32].sum()) - sum(l.routes for l in
  loans if l.donor == rank)`.
- `_borrowed_outputs` passes `num_slots`.
- `muse_spark.py:1238` passes `counts`.

**Launcher** (`nvfp4_experts_launch.cuh`): `route_rows_forward(..., int64_t local_routes_bound)`. Then
`RouteTable(base, T, bound)` and `RouteTable::ints(T, bound)` use the same `num_launches`, and the `CHECK_HOST` on the
table size stays.

**Layout kernels:** a violated bound must not write out of bounds. With `nl = table.num_launches`:

| Where | Today | With a bound |
|---|---|---|
| `route_starts_kernel` R:179-183 | launch = start / FILL; `token_launch[t]` = launch; atomicMin on `launch_tokens[launch]` | if launch ≥ nl: `token_launch[t] = nl` (overflow mark), no atomicMin, `atomicOr(ctrl + C_OVERFLOW, 1)` |
| R:190-200 (per-chunk adds) | adds into `first_launch` and `first_launch + 1` | add only where the launch index < nl (`first_launch` itself may be ≥ nl) |
| `route_rows_kernel` R:225-240 | writes rows at `launch * MAXM + row` | if `token_launch[t] == nl`: write -1 to the token's 8 `token_rows` and skip its routes |
| `route_experts_kernel` | reads `launch_counts` of launches < nl | unchanged |
| expert kernel | launches 0..nl-1 | unchanged |

- **On a violation**, overflow tokens fall in the last launch's token range (`launch_tokens[nl]` stays T). With all-(-1)
  row lists the combine writes zeros for them: wrong (dropped routes) but bounded and deterministic.
- `C_OVERFLOW` is a spare per-device ctrl word. Of `ctrl[0, 256)` only `C_PREVN` (16-17) is used today (V); the
  counter sets start at 256 and `C_GEN` is 512. A debug assert in the rig tests reads it.

**Size (E):** kernel about +0.8-1.0 KB (`RouteTable` signature, three clamps); Python op about +0.5 KB; lending +0.4
KB. **About +1.7-1.9 KB of patch.** That fits only with item b, or after the job-3 trim.

## (c) Removing empty launches without host knowledge, without turning the kernel into a loop

**Nothing cheap.** The only mechanisms:
- **A device-side tail launch** (CUDA dynamic parallelism v2, from `route_experts_kernel`): needs relocatable device
  code in the JIT build, launches with 4 grid-constant tensor maps from the device, and its own latency.
- **A conditional / while graph node** whose count is set by the layout kernel: needs the call captured in a CUDA graph,
  and the lending passes are eager by design.

Both are bigger changes than the bound and buy at most the same.

## (d) Expected gain per pass type and load

**Empty launches removed by the bound** (lending passes, own call ≤ 20,472 rows):
- 16K: 7 -> 1, i.e. 6 removed;
- 8K: 4 -> 1, i.e. 3;
- 6K: 3 -> 1, i.e. 2;
- plus 1 in a borrowed call above 1,024 slots.

Two scenarios for the GPU cost of an empty launch: **c = 4 us** (host-bound measurement, my expectation) or **c = 17
us** (if the 174 us is GPU time).

| Pass (slowest rank, lending) | Stage H100 / H200-like | Saved, c = 4 | Saved, c = 17 |
|---|---|---|---|
| 16K | about 3.9 / 3.5 ms | 24-28 us: 0.7 / 0.8% | 102-119 us: 2.8 / 3.2% |
| 8K | about 2.0 / 1.8 ms | 12-16 us: 0.7 / 0.8% | 51-68 us: 2.9 / 3.3% |
| 6K | about 1.5 / 1.35 ms | 8-12 us: 0.6 / 0.7% | 34-51 us: 2.6 / 3.0% |

**End to end** (expert share of a 16K-chunk layer 42%, later SP batches 57%; U's 32-user budget):

| Load | c = 4 | c = 17 |
|---|---|---|
| 32 users | +0.2% | +0.9% |
| 16 users | +0.2% | +1.0% |
| 4 users | +0.1% | +0.5% |
| 1 user | +0.07% | +0.3% |

**Decide with the 1-minute event check in (a) before building.** At c ≈ 4 us the bound is worth about +0.2% for about
1.8 KB of patch and three clamps: a ride-along at best. At c ≈ 17 us it is worth building.
