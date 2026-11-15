# Batch 54 job 1: single-call lending in the expert kernel (draft diff `single_call.diff`, against snap-V1)

**Status: DRAFT, not compiled.** A rig chain was running, and compiling while it runs is off-limits.

**What was checked without a GPU (V):**
- `patch -p1 --dry-run` applies cleanly to snap-V1's three files.
- `sc/unifdef_check.py`: with `ALIAS_SLOTS` undefined, both `.cuh` files are line-for-line today's code. Only blank
  lines and comments differ.
- The Python op byte-compiles.

Lines I am unsure about carry `UNSURE(b54)` in the diff and are listed in section 6.

## 1. Design
**A separate build variant.**
- The alias code sits entirely under `#ifdef ALIAS_SLOTS`.
- The op selects one new build, `route_rows_alias` (`-DROW_SLOTS_N=1 -DALIAS_SLOTS`), only when `alias_slots` is
  non-empty.
- Every other call compiles to today's code: rows8 / rows32 / full / route_rows, with the same kernel signature, the
  same `Params`, the same 231,856 B of shared memory.
- Lending calls are ≥ 5,120 rows, so they always take the route-row build. The op asserts `num_tokens > 1024` when
  aliasing; the macro itself would work in every build.

**Kernel (`nvfp4_experts.cuh`).**
- **`Params` (ALIAS build only):**
  - `const uint8_t* aw1, *aw2`: the alias tables, pack layout `[rows, 512 | 256, 32, 1152]`;
  - `int alias_e[NALIAS = 2]`: local slot of alias j, or `NEXP` for unused.
  - Kernel parameters only: no shared memory.
- **`a_unit_src(p, ph, e, mt)`:** the A-unit bulk source. It returns alias j's unit if `e == alias_e[j]`, else
  today's expression. It replaces the six raw `p.w1 / p.w2 + (e * NMT + mt) * ASTG` sites:

| Site (snap-V1 line) | Where | Runs before / after `setmaxnreg` |
|---|---|---|
| 455 | `build_order`, A-only early first stage | before (168 regs) |
| 750 | producer `emit`, A stages of both phases | **after (56 regs)** |
| 1804 | `warp0_schedule`, first item | before |
| 1818 | `warp0_schedule`, second item | before |
| 1908 | kernel start, bs-1 early load (A-only builds) | before |
| 2003 | loader warp, `stag2` load | before |

- **Tensor-map stages (line 782-783, producer).**
  - A 5th kernel parameter `const __grid_constant__ AliasMaps am` carries 4 maps over the alias tables (W13, W2, W13
    wide, W2 wide).
  - For an aliased slot, `tm = am.m + (wide ? 2 : 0) + ph` and the row coordinate is `j * NMT + d.mt` instead of
    `e * NMT + d.mt`.
  - The box (16 or 8 m-tiles x one granule) stays inside alias j's rows because `d.mt + box ≤ NMT`.
- **Scales: no kernel change. The caller passes `w13_scale / w2_scale` already patched at the aliased slots.**
  - The kernel reads them once, at kernel start, into `S.gs1 / S.gs2` (`cp_async4`, lines 1979-1981).
  - After that only shared memory is read by local slot (lines 1154, 1164, 1187, 1214), and every launch of a
    route-row call reads the same arrays.
- **Nothing else reads weights by expert index.**
  - The routing ids become local slots through `ids - local_start` (lines 1891, 1933, 1950), so remapped ids just
    work.
  - Counts, schedule, completion counters, `prev_routes` / sentinel restore and the combine are all per local slot.

**Launch file (`nvfp4_experts_launch.cuh`).**
- `alias_params(...)` (ALIAS build only) checks:
  - the alias tables with `TensorMatcher({rows, NMT1 | NMT2, 32, GRAN})`, the same `rows` for both;
  - each slot in [0, NEXP]; a used slot has a table row; no slot given twice.
- It fills `Params` and encodes the 4 alias maps exactly as `shared_params` does for the banks, with
  `dims[2] = rows * NMT`.
- Both entry points take `alias_w13, alias_w2, alias_e0, alias_e1` after `num_blocks` and launch with `amaps`.
- The maps are built once per call and shared by all route-row launches, like the bank maps.

**Python op (`muse_spark_nvfp4_experts`).**
- New keyword arguments: `alias_slots: Sequence[int] = ()`, `alias_w13`, `alias_w2`.
- Asserts: at most 2 slots, distinct, each in 0..31; tables present with ≥ len(alias_slots) rows.
- Pads unused slots with 32 (`NUM_LOCAL_EXPERTS`).
- `_MAX_ALIAS_SLOTS = 2` mirrors `NALIAS`.

## 2. What the caller must guarantee (op docstring; V, these follow from the code above)
1. **An aliased slot has no own route in this call.** Every route whose id is `local_start + slot` runs with the
   borrowed weights. Pick slots whose `counts[local_start + slot] == 0`; the counts are host-known and the same on
   every rank.
2. **The borrowed routes' ids are already `local_start + alias_slots[j]`.** Lent routes on a donor stay -1. One kernel
   can do both: the mask kernel generalised to (expert, split, new id) triples, 4 lent + 2 borrowed.
3. **`w13_scale / w2_scale` carry the borrowed experts' kernel scales at the aliased slots** (`experts_w13_scale_all[e]`).
   - Use per-call buffers; the rank's own `experts_w13_scale` must stay unpatched for its other layers.
   - Sync-free option: the remap kernel's block 0 writes `[own scales with the alias entries replaced]` into a
     `[2, 32]` device scratch, with (slot, expert) passed as kernel scalars like the loans are today.
   - Avoid `torch.tensor(list, device=...)`: a pageable host-to-device copy can block the host.
4. **The alias tables are complete on the calling stream** (wait on `arrived`) and stay unchanged until the call is
   done (`released`).
5. **The alias build is compiled at load** (`_jit_module("route_rows_alias", ...)` from `expert_lending.prepare` /
   `load_kernels`). Otherwise the first lending forward compiles it inside the timed run: the Batch 48 problem.

## 3. What changes around the kernel (d)
**Unchanged:**
- **Shared memory:** unchanged, 231,856 / 232,448 B in both builds. `Sched` is untouched.
- **Route-row layout kernels (`nvfp4_experts_routes.cuh`):** unchanged, because the remapped ids are inside
  [local_start, local_start + 32).
  - `route_counts_kernel` / `route_rows_kernel` count and lay out the borrowed routes as local ones.
  - The upper bound on `num_launches` (`_route_table_ints(num_tokens)`) does not depend on the routes.

**Changed:**
- **Kernel parameters:** +512 B (AliasMaps, 64-B aligned) and +24 B (`Params`), about 1.25 KB in total, under the
  4 KB limit.
- **TMA descriptors:** 8 in use per launch instead of 4. The host encodes 4 more per call (E: a few us of host time
  per borrower call).
- **Register pressure:** only the producer's `emit` (lane 0 of the support warpgroup, after `setmaxnreg.dec` to 56)
  gains live state:
  - the `atm` pointer (2 registers);
  - the alias compares (`p.alias_e[j]` is a parameter, likely a constant-bank operand);
  - the `row` computation.
  - The other five raw sites run before `setmaxnreg` at the full 168.
  - **Check:** `-Xptxas -v` or `cuobjdump --dump-resource-usage` of `route_rows_alias` vs `route_rows`. Expect the
    same REG count (168, from launch bounds), 0 spill stores / loads, 231,856 B shared.
- **Launch-table code:** only the signatures, `alias_params`, and the extra argument in the two `LaunchKernel` calls.
  `RouteTable` is unchanged.
- **Schedule:** an aliased slot is scheduled like any expert from its count (A / W / wide paths by its token count),
  so a 1-7K-route borrowed expert gets wide W tiles.

## 4. Costs and caveats of single-call lending itself (E)
**The pull moves onto the critical path.**
- With two calls the pull overlapped the borrower's own call (≥ 1 ms). With one call, the call has to wait for it.
- **Issue the pull right after the plan.** With V1's early routes and the sync-free count, that is about 0.15 ms
  after the MoE starts.
- Window still in flight for the pull: about 0.45 / 0.18 / 0.12 ms at 16K / 8K / 6K (GEMM + norm + gather).
- Two 28.3 MB peer copies at an unmeasured 150-350 GB/s take 0.16-0.38 ms if serial on one stream.
- **Exposure:** about 0 at 16K, 0-0.2 ms at 8K, 0.04-0.26 ms at 6K.
- **Mitigations:**
  - put the two pulls on two streams when the donors differ;
  - or alias only at ≥ about 12K rows and keep the two-call path below;
  - or an in-kernel ready flag, which deadlocks on the rig (a same-GPU copy needs SMs the persistent kernel holds),
    so not for now.
- **The judge's peer-copy speed is the open number;** the first lending check run shows it.

**Free slots** (`exact_moved.log`, v2 plan, recorded routing):
- borrowers hosting 1 have a route-free local expert in 85.2 / 92.1 / 94.3% of cases (16K / 8K / 6K);
- borrowers hosting 2 have two in 69.1 / 80.9 / 88.2%.
- So either the plan caps a borrower's hosts at its free slots (deterministic: counts are the same on every rank), or
  the two-call path stays as a fallback.
- **Scratch:** with a fallback, keep today's 32-slot scratch and use its rows 0-1 as alias tables (the matcher accepts
  any row count). Without one, the scratch shrinks from 0.86 GB to 57 MB per rank.

**Gain** (Batch 47, still the best estimate):
- -0.04..-0.09 ms per lending layer at 16K against two calls, about +0.25..+0.5%.
- It also removes the pack / `index_select` / `index_add_` path for aliased loans, and with it the duplicate-row and
  padding questions.

## 5. Unit tests to add (e)
**Bit-identity of today's builds.**
- `experts_out_dump.py` with this tree vs snap-V1, then `--diff`: must be bit-identical, since non-alias calls take
  today's code.
- Optionally `cuobjdump -sass` of the JIT objects of rows8 / rows32 / full / route_rows before / after: identical
  instructions.

**Alias = patched bank (new, the core test).** Build `bank'` = own bank with slot `s_j` overwritten by borrowed
expert `B_j` (and scales patched). Then `op(own bank, alias_slots=[s_j], alias tables=[B_j])` must equal
`op(bank', no alias)` **bit for bit**: same arithmetic, only the weight source differs. Cases:
- aliases: 1 or 2; slots {0}, {31}, {5, 6}, {7, 3} (order not ascending, so table row j follows list order);
- table shapes `[2, ...]` and `[32, ...]`;
- borrowed route counts per alias: 1, 8, 9 (WMIN), 64 / 65 (wide boundary), 128 / 129 (W passes), 1,000, 7,000;
- calls of 1,025, 4,096, 8,192, 16,384 and 20,000 tokens;
- alias routes only in the first launch, only in the last, in every launch (16,384 tokens);
- a token holding both aliased experts plus six own ones;
- every token routed to an alias.

**`experts_rows_cases.py`.** The cases above that span launches (the aliased expert in every launch of a 16,384-token
call; one filled launch then sparse alias routes). Dump with both trees; compare with `--tol 0` against the
patched-bank run.

**`test_nvfp4_experts.py`.** One alias case against Marlin on the patched bank (bits share as today), plus the
assertion set:
- duplicate slots, slot 32, and too few table rows must raise;
- the ALIAS build must refuse `num_tokens ≤ 1024`.

**`compute-sanitizer --tool memcheck`.** `route_rows_alias` at 2,048 and 16,384 tokens with 2 aliases. A wrong alias
map or row would fault.

**Resources.** Registers / spills / shared memory / parameter bytes of `route_rows_alias` vs `route_rows`.

**`lending_values_check.py`, once `run_experts` uses the single call.** Distinct tables and scales per rank catch a
wrong table row, slot or scale. Add:
- passes where a borrower has 0 / 1 / 2 free slots (the fallback);
- a rank that lends and borrows;
- a single-call vs two-call comparison per row: rounding only. The single call sums the borrowed route in fp32 with
  the rest, which is one bf16 rounding fewer.

**Server level.** The real-like same-tree pair (`lending_slice_check.py`) plus the distinct-scales model
(`-e128-reals`, `RIG_LEND_BREAK_SCALE`) with the single call on.

## 6. Unsure lines
1. **`const __grid_constant__ AliasMaps am`** (a struct of 4 `CUtensorMap`, 512 B), with `am.m + i` passed to
   `cp.async.bulk.tensor` as a generic param-space address.
   - CUTLASS passes maps inside `__grid_constant__` Params structs this way, but this file passes bare maps.
   - Fallback if it misbehaves: 4 more bare `__grid_constant__ CUtensorMap` parameters and a 4-way select in `emit`.
2. **The producer's register budget after `setmaxnreg.dec 56`.**
   - I believe ptxas honours the lowered limit for the code after it, as CUTLASS producer warps rely on. The risk is
     spills, not wrong results.
   - Check the resource usage.
3. **`LaunchKernel(...)(moe_kernel, ..., amaps)`** forwards a 64-B-aligned struct through `cudaLaunchKernelEx`'s
   template. It should be fine, since bare `CUtensorMap`s already go through it. Unverified.
4. **The JIT wrapper with four extra trailing arguments** (two tensors, two ints). The op passes them after
   `num_blocks`, which matches the C++ order (V), but the tvm-ffi wrapper generation is not exercised.
