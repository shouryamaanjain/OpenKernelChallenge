// The route-row layout kernels: one local route per row, launches of whole tokens, a launch's rows grouped by expert.
#pragma once

#include "nvfp4_experts.cuh"

namespace sglang {

namespace {

// A token's routes stay in one launch: the next token opens a new launch once this many rows are laid out, so a
// launch holds at most LAUNCH_FILL_ROWS - 1 + TOPK = MAXM rows.
constexpr int LAUNCH_FILL_ROWS = MAXM - (TOPK - 1);
// Tokens a block of the per-token layout kernels takes, one per thread. Arbitrary: small enough that a call
// spreads over the device, large enough that the per-chunk prefix stays short.
constexpr int CHUNK_TOKENS = 256;

// The route-row layout of one call, in one int32 scratch buffer.
struct RouteTable {
  int* row_ids;        // [launches * MAXM] global expert id of each row, -1 on unused rows
  float* row_weights;  // [launches * MAXM]
  int* row_token;      // [launches * MAXM]
  int* token_rows;     // [tokens * TOPK] the rows of a token's local routes within its launch, slot order, then -1
  int* token_launch;   // [tokens]
  int* launch_tokens;  // [launches + 1] first token of each launch; num_tokens past the last token
  int* launch_counts;  // [launches * NEXP] rows of each local expert
  int* expert_first;   // [launches * NEXP] the launch's first row of the expert, less its routes in earlier launches
  int* chunk_expert;   // [chunks * NEXP] routes of each expert in the chunk, then in the chunks before it
  int* chunk_start;    // [chunks] local routes in the chunks before it
  int num_launches, num_chunks;

  static int64_t launches(int64_t num_tokens) {
    return (num_tokens * TOPK + LAUNCH_FILL_ROWS - 1) / LAUNCH_FILL_ROWS;  // enough for every slot being local
  }
  static int64_t chunks(int64_t num_tokens) {
    return (num_tokens + CHUNK_TOKENS - 1) / CHUNK_TOKENS;
  }
  static int64_t ints(int64_t num_tokens) {
    const int64_t n = launches(num_tokens);
    return 3 * n * MAXM + num_tokens * (TOPK + 1) + (n + 1) + 2 * n * NEXP + chunks(num_tokens) * (NEXP + 1);
  }
  RouteTable(int* base, int64_t num_tokens)
      : num_launches(static_cast<int>(launches(num_tokens))), num_chunks(static_cast<int>(chunks(num_tokens))) {
    const int64_t rows = static_cast<int64_t>(num_launches) * MAXM;
    row_ids = base;
    row_weights = reinterpret_cast<float*>(row_ids + rows);
    row_token = row_ids + 2 * rows;
    token_rows = row_token + rows;
    token_launch = token_rows + num_tokens * TOPK;
    launch_tokens = token_launch + num_tokens;
    launch_counts = launch_tokens + num_launches + 1;
    expert_first = launch_counts + num_launches * NEXP;
    chunk_expert = expert_first + num_launches * NEXP;
    chunk_start = chunk_expert + num_chunks * NEXP;
  }
};

// The layout of a call's local routes as one row each, by five kernels. With the routes packed without gaps in
// (token, slot) order, token t starts at index start[t] (the routes of the tokens before it) and belongs to launch
// start[t] / LAUNCH_FILL_ROWS. Inside its launch a route's row is its expert's first row plus the routes of that
// expert in the launch's earlier tokens: a stable sort of the launch's routes by expert. A token's expert ids are
// distinct.

// Runs first (one block per chunk, one thread per token): inside the chunk, every token's start (left in
// token_launch) and every local route's count of earlier routes to its expert (left in token_rows); the chunk's
// routes per expert; every row marked unused.
__global__ void __launch_bounds__(CHUNK_TOKENS)
    route_counts_kernel(const int* __restrict__ ids, int num_tokens, int local_start, RouteTable table) {
  __shared__ unsigned routed[CHUNK_TOKENS / 32][NEXP];  // per warp and expert: the lanes whose token routes to it
  __shared__ int warp_routes[CHUNK_TOKENS / 32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t = blockIdx.x * CHUNK_TOKENS + tid;
  const int num_rows = table.num_launches * MAXM;
  for (int r = t; r < num_rows; r += gridDim.x * CHUNK_TOKENS)
    table.row_ids[r] = -1;
  int local[TOPK];  // all of a token's ids in flight together
#pragma unroll
  for (int k = 0; k < TOPK; k++)
    local[k] = t < num_tokens ? ids[(size_t)t * TOPK + k] - local_start : -1;
  unsigned mine = 0;
#pragma unroll
  for (int k = 0; k < TOPK; k++)
    if ((unsigned)local[k] < (unsigned)NEXP) mine |= 1u << local[k];
  for (int e = 0; e < NEXP; e++) {
    const unsigned lanes = __ballot_sync(0xffffffffu, (mine >> e & 1u) != 0);
    if (lane == e) routed[warp][e] = lanes;
  }
  const int routes = __popc(mine);
  int start = routes;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, start, d);
    if (lane >= d) start += v;
  }
  if (lane == 31) warp_routes[warp] = start;
  start -= routes;
  __syncthreads();
  for (int w = 0; w < warp; w++)
    start += warp_routes[w];
  if (warp == 0) {
    int total = 0;
    for (int w = 0; w < CHUNK_TOKENS / 32; w++)
      total += __popc(routed[w][lane]);
    table.chunk_expert[blockIdx.x * NEXP + lane] = total;
  }
  if (t >= num_tokens) return;
  table.token_launch[t] = start;
  int slot = 0;
#pragma unroll
  for (int k = 0; k < TOPK; k++) {
    if ((unsigned)local[k] < (unsigned)NEXP) {
      int earlier = __popc(routed[warp][local[k]] & ((1u << lane) - 1u));
      for (int w = 0; w < warp; w++)
        earlier += __popc(routed[w][local[k]]);
      table.token_rows[(size_t)t * TOPK + slot++] = earlier;
    }
  }
  for (; slot < TOPK; slot++)
    table.token_rows[(size_t)t * TOPK + slot] = -1;
}

// Runs second (one warp, lane e): chunk_expert and chunk_start go from a chunk's own routes to those of the
// chunks before it; no launch has a first token or a row yet.
__global__ void route_chunks_kernel(int num_tokens, RouteTable table) {
  const int e = threadIdx.x;
  constexpr int GROUP = 8;  // chunks whose loads are in flight together
  int before = 0, start = 0;
  for (int c0 = 0; c0 < table.num_chunks; c0 += GROUP) {
    int own[GROUP];
#pragma unroll
    for (int u = 0; u < GROUP; u++)
      own[u] = c0 + u < table.num_chunks ? table.chunk_expert[(c0 + u) * NEXP + e] : 0;
#pragma unroll
    for (int u = 0; u < GROUP; u++) {
      if (c0 + u < table.num_chunks) {
        table.chunk_expert[(c0 + u) * NEXP + e] = before;
        if (e == 0) table.chunk_start[c0 + u] = start;
        int routes = own[u];
#pragma unroll
        for (int d = 16; d > 0; d >>= 1)
          routes += __shfl_xor_sync(0xffffffffu, routes, d);
        start += routes;
        before += own[u];
      }
    }
  }
  for (int l = 0; l <= table.num_launches; l++) {
    if (e == 0) table.launch_tokens[l] = num_tokens;
    if (l < table.num_launches) table.launch_counts[l * NEXP + e] = 0;
  }
}

// Runs third (one block per chunk, one thread per token): every token's launch and the launches' first tokens;
// token_rows goes to the count of earlier routes in the whole call; the chunk's routes per expert are added to
// the launches' rows, once per chunk and launch (a chunk has fewer routes than a launch holds: two launches at
// most).
static_assert(CHUNK_TOKENS * TOPK < LAUNCH_FILL_ROWS, "a chunk spans at most two launches");
__global__ void __launch_bounds__(CHUNK_TOKENS)
    route_starts_kernel(const int* __restrict__ ids, int num_tokens, int local_start, RouteTable table) {
  __shared__ unsigned routed[CHUNK_TOKENS / 32][NEXP];  // as in route_counts_kernel
  __shared__ unsigned early[CHUNK_TOKENS / 32];  // per warp: the lanes whose token is in the chunk's first launch
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int chunk = blockIdx.x, t = chunk * CHUNK_TOKENS + tid;
  int local[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; k++)
    local[k] = t < num_tokens ? ids[(size_t)t * TOPK + k] - local_start : -1;
  unsigned mine = 0;
#pragma unroll
  for (int k = 0; k < TOPK; k++)
    if ((unsigned)local[k] < (unsigned)NEXP) mine |= 1u << local[k];
  for (int e = 0; e < NEXP; e++) {
    const unsigned lanes = __ballot_sync(0xffffffffu, (mine >> e & 1u) != 0);
    if (lane == e) routed[warp][e] = lanes;
  }
  const int chunk_start = table.chunk_start[chunk];
  const int first_launch = chunk_start / LAUNCH_FILL_ROWS;
  int launch = first_launch;
  if (t < num_tokens) {
    const int start = chunk_start + table.token_launch[t];
    launch = start / LAUNCH_FILL_ROWS;
    table.token_launch[t] = launch;
    // The token before a launch's first one starts below the launch and has at most TOPK routes.
    if (start - launch * LAUNCH_FILL_ROWS < TOPK) atomicMin(table.launch_tokens + launch, t);
    int slot = 0;
#pragma unroll
    for (int k = 0; k < TOPK; k++)
      if ((unsigned)local[k] < (unsigned)NEXP)
        table.token_rows[(size_t)t * TOPK + slot++] += table.chunk_expert[chunk * NEXP + local[k]];
  }
  const unsigned lanes = __ballot_sync(0xffffffffu, launch == first_launch);
  if (lane == 0) early[warp] = lanes;
  __syncthreads();
  if (warp == 0) {
    int in_first = 0, in_chunk = 0;
    for (int w = 0; w < CHUNK_TOKENS / 32; w++) {
      in_first += __popc(routed[w][lane] & early[w]);
      in_chunk += __popc(routed[w][lane]);
    }
    if (in_first > 0) atomicAdd(table.launch_counts + first_launch * NEXP + lane, in_first);
    if (in_chunk > in_first) atomicAdd(table.launch_counts + (first_launch + 1) * NEXP + lane, in_chunk - in_first);
  }
}

// Runs fourth (one warp, lane e): each expert's first row in every launch.
__global__ void route_experts_kernel(RouteTable table) {
  const int e = threadIdx.x;
  int before = 0;  // the expert's routes in earlier launches
  for (int l = 0; l < table.num_launches; l++) {
    const int count = table.launch_counts[l * NEXP + e];
    int first = count;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, first, d);
      if (e >= d) first += v;
    }
    table.expert_first[l * NEXP + e] = first - count - before;
    before += count;
  }
}

// Runs last (any grid): the rows, and every token's row list.
__global__ void route_rows_kernel(
    const int* __restrict__ ids, const float* __restrict__ weights, int num_tokens, int local_start, RouteTable table) {
  const int stride = gridDim.x * blockDim.x;
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < num_tokens; t += stride) {
    const int launch = table.token_launch[t];
    int slot = 0;
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
      const int id = ids[(size_t)t * TOPK + k];
      if ((unsigned)(id - local_start) < (unsigned)NEXP) {
        int* entry = table.token_rows + (size_t)t * TOPK + slot++;
        const int row = table.expert_first[launch * NEXP + id - local_start] + *entry;
        *entry = row;
        const size_t at = (size_t)launch * MAXM + row;
        table.row_ids[at] = id;
        table.row_weights[at] = weights[(size_t)t * TOPK + k];
        table.row_token[at] = t;
      }
    }
  }
}

}  // namespace

}  // namespace sglang
