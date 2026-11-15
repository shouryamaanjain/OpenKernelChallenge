// The route-row layout kernels: one local route per row, launches of whole tokens.
#pragma once

#include "nvfp4_experts.cuh"

namespace sglang {

namespace {

// A token's routes stay in one launch: the next token opens a new launch once this many rows are laid out, so a
// launch holds at most LAUNCH_FILL_ROWS - 1 + TOPK = MAXM rows.
constexpr int LAUNCH_FILL_ROWS = MAXM - (TOPK - 1);
constexpr int LAYOUT_THREADS = 1024;  // one block scans all counts: the most threads a block can have

// The route-row layout of one call, in one int32 scratch buffer.
struct RouteTable {
  int* row_ids;        // [launches * MAXM] global expert id of each row, -1 on unused rows
  float* row_weights;  // [launches * MAXM]
  int* row_token;      // [launches * MAXM]
  int* token_rows;     // [tokens] first row | route count << TOKEN_ROWS_SHIFT
  int* launch_tokens;  // [launches + 1] first token of each launch; num_tokens past the last token
  int* launch_base;    // [launches] packed (gap-free) index of each launch's first row
  int64_t num_launches;

  static int64_t launches(int64_t num_tokens) {
    return (num_tokens * TOPK + LAUNCH_FILL_ROWS - 1) / LAUNCH_FILL_ROWS;  // enough for every slot being local
  }
  static int64_t ints(int64_t num_tokens) {
    const int64_t n = launches(num_tokens);
    return 3 * n * MAXM + num_tokens + (n + 1) + n;
  }
  RouteTable(int* base, int64_t num_tokens) : num_launches(launches(num_tokens)) {
    row_ids = base;
    row_weights = reinterpret_cast<float*>(row_ids + num_launches * MAXM);
    row_token = row_ids + 2 * num_launches * MAXM;
    token_rows = row_token + num_launches * MAXM;
    launch_tokens = token_rows + num_tokens;
    launch_base = launch_tokens + num_launches + 1;
  }
};

__device__ __forceinline__ int local_routes(const int* ids, int local_start) {
  int n = 0;
#pragma unroll
  for (int k = 0; k < TOPK; k++)
    n += (unsigned)(ids[k] - local_start) < (unsigned)NEXP;
  return n;
}

// The layout of a call's local routes as one row each in (token, slot) order, by three kernels. With the routes
// packed without gaps, token t starts at index start[t] (the routes of the tokens before it); it belongs to launch
// start[t] / LAUNCH_FILL_ROWS, and inside the launch its rows keep their packed offset from the launch's first token.

// Runs first (any grid): the local routes of every token, left in token_rows; every row marked unused.
__global__ void route_counts_kernel(const int* __restrict__ ids, int num_tokens, int local_start, RouteTable table) {
  const int first = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (int t = first; t < num_tokens; t += stride)
    table.token_rows[t] = local_routes(ids + (size_t)t * TOPK, local_start);
  const int num_rows = static_cast<int>(table.num_launches) * MAXM;
  for (int r = first; r < num_rows; r += stride)
    table.row_ids[r] = -1;
}

// Runs second (one block, thread i takes a contiguous run of tokens): the launches' first tokens and every
// token's first row; token_rows goes from the route count to its packed entry.
__global__ void __launch_bounds__(LAYOUT_THREADS, 1) route_starts_kernel(int num_tokens, RouteTable table) {
  __shared__ int warp_routes[LAYOUT_THREADS / 32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int run = (num_tokens + LAYOUT_THREADS - 1) / LAYOUT_THREADS;
  const int t0 = min(tid * run, num_tokens), t1 = min(t0 + run, num_tokens);
  for (int l = tid; l <= table.num_launches; l += LAYOUT_THREADS)
    table.launch_tokens[l] = num_tokens;
  int routes = 0;
  for (int t = t0; t < t1; t++)
    routes += table.token_rows[t];
  // start of this thread's run: the routes of the threads before it
  int before = routes;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, before, d);
    if (lane >= d) before += v;
  }
  if (lane == 31) warp_routes[warp] = before;
  __syncthreads();
  before -= routes;
  for (int w = 0; w < warp; w++)
    before += warp_routes[w];
  // the token that opens a launch: its launch differs from the previous token's
  int launch_prev = t0 > 0 && t0 < t1 ? (before - table.token_rows[t0 - 1]) / LAUNCH_FILL_ROWS : -1;
  int start = before;
  for (int t = t0; t < t1; t++) {
    const int launch = start / LAUNCH_FILL_ROWS;
    if (launch != launch_prev) {
      table.launch_tokens[launch] = t;
      table.launch_base[launch] = start;
    }
    launch_prev = launch;
    start += table.token_rows[t];
  }
  __syncthreads();
  start = before;
  for (int t = t0; t < t1; t++) {
    const int launch = start / LAUNCH_FILL_ROWS, n = table.token_rows[t];
    table.token_rows[t] = (launch * MAXM + (start - table.launch_base[launch])) | n << TOKEN_ROWS_SHIFT;
    start += n;
  }
}

// Runs last (any grid): the rows.
__global__ void route_rows_kernel(
    const int* __restrict__ ids, const float* __restrict__ weights, int num_tokens, int local_start, RouteTable table) {
  const int stride = gridDim.x * blockDim.x;
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < num_tokens; t += stride) {
    int row = table.token_rows[t] & TOKEN_ROWS_FIRST_MASK;
#pragma unroll
    for (int k = 0; k < TOPK; k++) {
      const int id = ids[(size_t)t * TOPK + k];
      if ((unsigned)(id - local_start) < (unsigned)NEXP) {
        table.row_ids[row] = id;
        table.row_weights[row] = weights[(size_t)t * TOPK + k];
        table.row_token[row] = t;
        row++;
      }
    }
  }
}

}  // namespace

}  // namespace sglang
