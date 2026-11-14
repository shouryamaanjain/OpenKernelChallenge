# Reviewer's pass: what is new since snap-K2 in nvfp4_experts.cuh and the op (wt-b snapshot 18:40 / 18:24)

Line numbers: `research/b25/base/` (kernel = `nvfp4_experts.cuh`, op = `muse_spark_nvfp4_experts.py`). Most important
first. Each item gives the replacement text; none changes behaviour except the renames (mechanical).

## 1. `TOPK` no longer means top-k (rename; ~30 sites, mechanical)
`TOPK` is now "routing slots per input row" and is 1 in the route-row build, while the op's `TOP_K = 8`, every
reader's intuition and the combine's `CSLOTS` carry the router's top-k. `TOPK == 1` reads as top-1 routing.
Replace kernel `:47-56` with:
```cpp
constexpr int TOPK = 8;  // routes per token (the router's top-k)
#ifndef ROW_SLOTS_N
#define ROW_SLOTS_N TOPK
#endif
constexpr int ROW_SLOTS = ROW_SLOTS_N;  // routing slots per input row: TOPK, or 1 in the route-row build
static_assert(ROW_SLOTS == 1 || ROW_SLOTS == TOPK, "routing slots per row");
// One slot per row is the route-row build: every input row is one local route of a token, in (token, slot)
// order, a token's rows consecutive. Launch l takes rows [l MAXM, (l + 1) MAXM), which hold exactly the routes of
// tokens [launch_tokens[l], launch_tokens[l + 1]).
constexpr bool ROUTE_ROWS = ROW_SLOTS == 1;
```
then `TOPK` -> `ROW_SLOTS` wherever it means slots per row (`MAXPAIRS`, `pair / TOPK`, `npairs = p.M * TOPK`,
`ctopw[8 * TOPK]`, `row0 = t * TOPK`, the 8-slot combine, the A-only `static_assert`, the 8-slot `TensorMatcher`s) and
`CSLOTS` -> `TOPK` (combine, `cred`, `LAUNCH_FILL`, `local_routes`, the layout kernels, the route-row matchers). Op:
`("-DTOPK_N=1",)` -> `("-DROW_SLOTS_N=1",)`.

## 2. One name for the route-row path
Today: variant `"routes"`, wrapper `muse_spark_nvfp4_experts_rows_forward`, constant `ROUTE_ROWS`, op local
`route_rows`, comments "route-row build", while the old variants `rows8` / `rows32` use "rows" for tokens.
- op `_variant`: `return "route_rows", ("-DROW_SLOTS_N=1",)`; `_jit_module`: `route_rows = variant == "route_rows"`.
- kernel `:2637`: `muse_spark_nvfp4_experts_route_rows_forward`; op wrapper tuple to match.
- kernel `LAUNCH_FILL` -> `LAUNCH_FILL_ROWS` (the op already says `_LAUNCH_FILL_ROWS`), and the op comment above
  `_LAUNCH_FILL_ROWS` starts with "Kernel LAUNCH_FILL_ROWS:" like the other mirrored constants.

## 3. Comments that are wrong or stale
- kernel `:2199-2200` (wrong in one case: when the routes end exactly at a launch boundary, the next launch holds
  the trailing zero-route tokens and no rows, and it does NOT return):
  ```cpp
  // A launch past the call's last token has no rows either: it leaves before taking part in the call protocol, so
  // the generation counter does not count it.
  ```
- kernel `:2021-2027` (combine header; "routing weights preloaded at kernel start" is the 8-slot builds only):
  ```cpp
  // out[t] = sum over t's local slots of topw * z / rms(z). Token t goes to CTA t % grid; consumer warp w takes
  // features [512 w, 512 w + 512), 16 per lane. Compact on purpose: this code runs once per launch at its very end,
  // when its instructions may have left L2: rolled slot loops, z staged in the (now idle) weight ring. The 8-slot
  // builds preload the first 8 tokens' routing weights at kernel start; route-row launches give a CTA tens of
  // tokens, so the next token's z and routing weights are requested before this token's are waited for.
  ```
- kernel `:2347` (A units read x rows too, not only the packing):
  ```cpp
  // (route-row launches skip it: their tokens' rows can exceed L2, and each row is read where it is used)
  ```
- kernel `:1293` (history: drop the comparison with the old loop):
  ```cpp
  // the pass holding route t: passes end at (ps + 1) cnt / P, rounded down
  ```
- kernel `:2518`: `int* launch_tokens;  // [launches + 1] first token of each launch; num_tokens past the last token`
- op `:308-309`:
  ```python
  # Several launches: each streams every expert its rows route to, so a launch is
  # filled with local routes (_MAX_ROWS_PER_LAUNCH rows, one per route), not with tokens.
  ```

## 4. Magic numbers without a stated origin
- The 24-bit packing is spelled `0xFFFFFF` / `>> 24` / `<< 24` / `1 << 24` at kernel `:263`, `:2002-2003`, `:2517`,
  `:2562`, `:2601`, `:2611`, `:2671-2672`. Name it once, next to `Params`:
  ```cpp
  // token_rows entries: a token's first row in the low bits, its route count (<= TOPK) above.
  constexpr int TOKEN_ROWS_SHIFT = 24;
  constexpr int TOKEN_ROWS_FIRST_MASK = (1 << TOKEN_ROWS_SHIFT) - 1;
  ```
  and use `rows & TOKEN_ROWS_FIRST_MASK`, `rows >> TOKEN_ROWS_SHIFT`, `n << TOKEN_ROWS_SHIFT`,
  `<= (int64_t{1} << TOKEN_ROWS_SHIFT)` (host check, whose comment then reads "first rows must fit
  TOKEN_ROWS_FIRST_MASK").
- kernel `:2510`: `constexpr int LAYOUT_THREADS = 1024;  // one block scans all counts: the most threads a block can have`
- kernel `:2683-2684` (256 and the grid cap):
  ```cpp
  // Grid-stride and memory-bound: 256 threads per block is arbitrary; at most the persistent grid's blocks.
  constexpr int layout_block = 256;
  ```
  (and use it in both `LaunchKernel(layout_blocks, layout_block, ...)` calls and in `div_ceil(total_tokens, layout_block)`).
- kernel `:2690` `p.dqgrab = 2;`: same value the 8-slot entry uses above one token; say so:
  `p.dqgrab = 2;  // as the 8-slot builds above one token`.

## 5. Documentation blocks (comment-style rule: Doxygen on exported entities only)
- `ExpertOperands` (`:2403-2411`) documents members with `\param`, which Doxygen reserves for function parameters.
  Keep the block (the exported entry points point to it) but as member comments:
  ```cpp
  // The weights and the per-device scratch every entry point takes.
  struct ExpertOperands {
    tvm::ffi::TensorView w13;               // [32, 512, 32, 1152] uint8 packed gate/up weights of the local experts
    tvm::ffi::TensorView w2;                // [32, 256, 32, 1152] uint8 packed down weights
    tvm::ffi::TensorView w13_scale;         // [32] fp32, 128 x the BF16 global scale of the gate/up weights
    tvm::ffi::TensorView w2_scale;          // [32] fp32, 128 x the BF16 global scale of the down weights
    tvm::ffi::TensorView post_norm_weight;  // [4096] fp32, applied before the post-expert norm
    tvm::ffi::TensorView inter;             // [2 * (MAXPAIRS + 1), 4096] bf16 scratch, 0xFFFF between calls
    tvm::ffi::TensorView zbuf;              // as inter
    tvm::ffi::TensorView token_tiles;       // uint8 scratch for the packed operand tiles
    tvm::ffi::TensorView inter_tiles;       // as token_tiles
    tvm::ffi::TensorView prev_routes;       // [2 * MAXPAIRS] uint8 scratch
    tvm::ffi::TensorView ctrl;              // [1024] int32 scratch, zero at first use
  };
  ```
- `shared_params` (`:2426-2427`) and `RouteTable` (`:2512`): internal, so `//` instead of `///` / `\brief`.
- Both entry points: `\param w13 ... ctrl see ExpertOperands.` -> `\param w13, w2, w13_scale, w2_scale,
  post_norm_weight, inter, zbuf, token_tiles, inter_tiles, prev_routes, ctrl see ExpertOperands.` (Doxygen takes a
  comma list).
- 8-slot entry (`:2708`), state the new one-launch contract:
  `/// \param hidden_states [M, 4096] bf16, already through the pre-expert norm; M <= MAXM (MAX_CALL_TOKENS in the
  A-only builds): larger calls take the route-row build.`

## 6. Smaller items
- `Params` (`:263-268`): one comment for four fields; attach one per field:
  ```cpp
  const int* row_token;      // route-row build: the token of each row of this launch
  const int* token_rows;     // route-row build: every token of the call, first row | route count << 24
  const int* launch_tokens;  // route-row build: first token of each launch, num_tokens past the last token
  int launch;                // route-row build: this launch's index
  ```
- `stage_token(..., int rows, ...)` (`:1999`): `rows` is one packed `token_rows` entry, not a count; rename
  `rows` -> `token_rows_entry` (and `rows_next` -> `token_rows_next`).
- Layout kernels (`:2551`, `:2561`, `:2606`): "Step 1 / 2 / 3" is the launch order across three kernels, which is
  worth keeping, but the rule asks for no step numbering; write "Runs first (any grid): ...", "Runs second (one block,
  thread i takes a contiguous run of tokens): ...", "Runs last (any grid): the rows."
- op `_jit_module`: two ternaries on `variant == "routes"`; a maintainer may ask for one table
  (`_VARIANTS = {name: (flags, rows_per_launch, entry)}`) consumed by `_variant` and `_jit_module`. Optional.
- After the split (split.diff), give each new header a one-line file comment (not added there, to keep the diff
  verbatim): launch: "// Host entry points of the routed NVFP4 expert kernel (nvfp4_experts.cuh)."; routes: "// The
  route-row layout kernels: one local route per row, launches of whole tokens."; ptx (if taken): "// PTX and numeric
  primitives of the routed NVFP4 expert kernel."
