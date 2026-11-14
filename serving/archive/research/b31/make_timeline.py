"""Batch 31: the test-only timeline instrumentation (-DTEST_TIMELINE) against the wt-b snapshot in ../b29/base/.
Writes timeline.diff (two files) and variant/ (the four headers, two edited) for CPU compiles.
Run: python3 -I make_timeline.py"""
import difflib
import pathlib
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
R = HERE.parent
BASE = R / "b29" / "base"
DIR = "python/sglang/kernels/jit/csrc/muse_spark/"


def rep(text, old, new, count=1):
    assert text.count(old) == count, (text.count(old), old[:100])
    return text.replace(old, new)


k = (BASE / "nvfp4_experts.cuh").read_text()
L = (BASE / "nvfp4_experts_launch.cuh").read_text()

# ---- Sched / Params fields (timeline build only)
k = rep(k, """  unsigned char eid[MAXPAIRS];  // local expert of every (token, slot), NEXP if not local
};""", """  unsigned char eid[MAXPAIRS];  // local expert of every (token, slot), NEXP if not local
#ifdef TEST_TIMELINE
  long long tl[NCW * 8 + 8];  // rig test only (research/b31): the timeline's sums, see TL_SLOTS
#endif
};""")
k = rep(k, """  uint8_t* prevr;  // per copy: the local expert of every (token, slot) of the last call that used it
};
""", """  uint8_t* prevr;  // per copy: the local expert of every (token, slot) of the last call that used it
#ifdef TEST_TIMELINE
  long long* tl;  // rig test only (research/b31): the timeline buffer, after the route table
#endif
};

#ifdef TEST_TIMELINE
// Rig test only, never in a patch (research/b31). Per launch and CTA, TL_SLOTS int64 in the buffer the host places
// after the route table: %globaltimer stamps of events (one timer read and one store each), then at exit Sched::tl.
// Sched::tl (clock64 cycles): [8 w + k] consumer warp w, k = 3 ph + {0 waiting for a stage's data, 1 stages,
// 2 epilogues and posts}, 6 waiting for the stop marker, 7 the warp's last lap; [64 + i]: i = 0 reducer waiting,
// 1 producer waiting for a free slot, 2 loader waiting for packing blocks / W13 counts, 3 / 4 / 5 warp 0's A / W13 /
// W2 units.
static_assert(ROUTE_ROWS, "TEST_TIMELINE instruments the route-row build");
constexpr int TL_SLOTS = 128;
enum : int {
  TL_MAGIC,
  TL_ENTRY,
  TL_IDS,
  TL_COUNTS,
  TL_PAIRS,
  TL_SCHED,
  TL_SETUP,
  TL_PACK_FIRST,
  TL_PACK_LAST,
  TL_CONS_START,
  TL_FIRST_STAGE,
  TL_W13_FIRST_ISSUE,
  TL_W13_FIRST_DONE,
  TL_W13_LAST_DONE,
  TL_W2_FIRST_DONE,
  TL_W2_LAST_DONE,
  TL_LAST_UNIT_DONE,
  TL_CONS_END,
  TL_COMBINE_START,
  TL_COMBINE_END,
  TL_EXIT,
  TL_CLK_ENTRY,
  TL_CLK_EXIT,
  TL_EMPTY_EXIT,
  TL_SUMS = 32
};
__device__ __forceinline__ long long* tl_cta(const Params& p) {
  return p.tl + ((size_t)p.launch * gridDim.x + blockIdx.x) * TL_SLOTS;
}
#define TL_EV(cond, slot) \\
  do {                    \\
    if (cond) tl_cta(p)[slot] = (long long)gtime(); \\
  } while (0)
#define TL_LAP0()                                                         \\
  do {                                                                    \\
    if (lane == 0) const_cast<Sched&>(S).tl[8 * warp + 7] = clock64(); \\
  } while (0)
#define TL_LAP(k)                                                \\
  do {                                                           \\
    if (lane == 0) {                                             \\
      long long* tl_w = const_cast<Sched&>(S).tl + 8 * warp;     \\
      const long long tl_n = clock64();                          \\
      tl_w[k] += tl_n - tl_w[7];                                 \\
      tl_w[7] = tl_n;                                            \\
    }                                                            \\
  } while (0)
#define TL_PH(d) (3 * ((d).kind == 2 || (d).kind == 4))
#define TL_CLK(v) const long long v = clock64()
#define TL_ADD(cond, i, v)                                                       \\
  do {                                                                           \\
    if (cond) const_cast<Sched&>(S).tl[64 + (i)] += clock64() - (v);             \\
  } while (0)
#define TL_UNIT_DONE(d)                                                          \\
  do {                                                                           \\
    if (warp == 0 && lane == 0) {                                                \\
      long long* tl_c = const_cast<Sched&>(S).tl + 64;                           \\
      long long* tl_g = tl_cta(p);                                               \\
      const long long tl_t = (long long)gtime();                                 \\
      tl_g[TL_LAST_UNIT_DONE] = tl_t;                                            \\
      if ((d).kind == 3) {                                                       \\
        if (tl_c[4]++ == 0) tl_g[TL_W13_FIRST_DONE] = tl_t;                      \\
        tl_g[TL_W13_LAST_DONE] = tl_t;                                           \\
      } else if ((d).kind == 4) {                                                \\
        if (tl_c[5]++ == 0) tl_g[TL_W2_FIRST_DONE] = tl_t;                       \\
        tl_g[TL_W2_LAST_DONE] = tl_t;                                            \\
      } else {                                                                   \\
        tl_c[3]++;                                                               \\
      }                                                                          \\
    }                                                                            \\
  } while (0)
#else
#define TL_EV(cond, slot) \\
  do {                    \\
  } while (0)
#define TL_LAP0() \\
  do {            \\
  } while (0)
#define TL_LAP(k) \\
  do {            \\
  } while (0)
#define TL_CLK(v) \\
  do {            \\
  } while (0)
#define TL_ADD(cond, i, v) \\
  do {                     \\
  } while (0)
#define TL_UNIT_DONE(d) \\
  do {                  \\
  } while (0)
#endif
""")

# ---- producer: waiting for a free slot
k = rep(k, """      mbar_wait_s(empty, ((n / NSLOT) & 1) ^ 1);
      // descriptor first (the slot is free)""", """      TL_CLK(tl_p);
      mbar_wait_s(empty, ((n / NSLOT) & 1) ^ 1);
      TL_ADD(true, 1, tl_p);
      // descriptor first (the slot is free)""")
# ---- loader: waiting for the packing block / the expert's W13 count
k = rep(k, """    if (d.stage == 0 && lane == 0) {
      // ready: all packing done (W13)""", """    TL_CLK(tl_l);
    if (d.stage == 0 && lane == 0) {
      // ready: all packing done (W13)""")
k = rep(k, """    if (lane == 0) {
      const uint32_t bytes = d.nv * 256;""", """    TL_ADD(lane == 0, 2, tl_l);
    if (lane == 0) {
      const uint32_t bytes = d.nv * 256;""")
# ---- helper: first and last packing-block release
k = rep(k, """        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XBLK + k / per_block)
                     : "memory");
    }""", """        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + S.cbase + C_XBLK + k / per_block)
                     : "memory");
      TL_EV(lane == 0 && k < per_block, TL_PACK_FIRST);
      TL_EV(lane == 0 && k + 1 == rounds, TL_PACK_LAST);
    }""")
# ---- run_w / run_wide: stage waits, stages, epilogues
k = rep(k, """      const int n = n0 + st, slot = (int)((unsigned)n & (NSLOT - 1));
      mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
""", """      const int n = n0 + st, slot = (int)((unsigned)n & (NSLOT - 1));
      mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
      TL_LAP(TL_PH(d) + 0);
""")
k = rep(k, """    const int n = n0 + st, slot = n % NSLOT;
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
""", """    const int n = n0 + st, slot = n % NSLOT;
    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // weights (producer) and token tile (loader)
    TL_LAP(TL_PH(d) + 0);
""")
k = rep(k, """        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
        continue;""", """        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
        TL_LAP(TL_PH(d) + 1);
        continue;""")
k = rep(k, """      wg_wait<0>();
      mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
    }
  }""", """      wg_wait<0>();
      mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
      TL_LAP(TL_PH(d) + 1);
    }
  }""")
k = rep(k, """    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
  }
  if (d.kind == 3) {""", """    wg_wait<0>();
    mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
    TL_LAP(TL_PH(d) + 1);
  }
  if (d.kind == 3) {""")
k = rep(k, """    epilogue_wc<NV>(p, S, d, acc0, d.mt + m0, lane);
    epilogue_wc<NV>(p, S, d, acc1, d.mt + m1, lane);
  }
}""", """    epilogue_wc<NV>(p, S, d, acc0, d.mt + m0, lane);
    epilogue_wc<NV>(p, S, d, acc1, d.mt + m1, lane);
  }
  TL_LAP(TL_PH(d) + 2);
}""")
k = rep(k, """    epilogue_wc<NV>(p, S, d, acc, d.mt + warp, lane);
  }
}""", """    epilogue_wc<NV>(p, S, d, acc, d.mt + warp, lane);
  }
  TL_LAP(TL_PH(d) + 2);
}""")
# ---- consumer
k = rep(k, """  int n = 0, na = 0, nw13 = 0;
  for (;;) {
    int slot = n % NSLOT;
    Desc d;
    {
      mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // data, the loader's arrival and the descriptor
      d = descs[slot];
    }
    if (d.kind == 0) break;""", """  int n = 0, na = 0, nw13 = 0;
  TL_EV(warp == 0 && lane == 0, TL_CONS_START);
  TL_LAP0();
  for (;;) {
    int slot = n % NSLOT;
    Desc d;
    {
      mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // data, the loader's arrival and the descriptor
      d = descs[slot];
    }
    TL_LAP(d.kind == 0 ? 6 : TL_PH(d) + 0);
    TL_EV(warp == 0 && lane == 0 && n == 0 && d.kind != 0, TL_FIRST_STAGE);
    if (d.kind == 0) break;""")
k = rep(k, """        stage_mma(ring + slot * SLOT, warp, lane, bq, acc);
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
        post(S, part, bars_s, na++, d, acc, warp, lane);
        n++;
        slot = n % NSLOT;
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        d = descs[slot];""", """        stage_mma(ring + slot * SLOT, warp, lane, bq, acc);
        mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
        TL_LAP(TL_PH(d) + 1);
        post(S, part, bars_s, na++, d, acc, warp, lane);
        TL_LAP(TL_PH(d) + 2);
        TL_UNIT_DONE(d);
        n++;
        slot = n % NSLOT;
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        d = descs[slot];
        TL_LAP(d.kind == 0 ? 6 : TL_PH(d) + 0);""")
k = rep(k, """    // a W unit (32 stages)
#ifndef A_PATH_ONLY
""", """    // a W unit (32 stages)
#ifndef A_PATH_ONLY
    TL_EV(warp == 0 && lane == 0 && d.kind == 3 && S.tl[64 + 4] == 0, TL_W13_FIRST_ISSUE);
""")
k = rep(k, """    post(S, part, bars_s, na++, d, nullptr, warp, lane);
  }
  // stop marker for the reducer
  Desc stop;
  stop.kind = 0;
  post(S, part, bars_s, na, stop, nullptr, warp, lane);
}""", """    post(S, part, bars_s, na++, d, nullptr, warp, lane);
    TL_LAP(TL_PH(d) + 2);
    TL_UNIT_DONE(d);
  }
  // stop marker for the reducer
  Desc stop;
  stop.kind = 0;
  post(S, part, bars_s, na, stop, nullptr, warp, lane);
  TL_EV(warp == 0 && lane == 0, TL_CONS_END);
}""")
# ---- reducer: waiting for posts
k = rep(k, """    if (n >= 0) mbar_wait_s(pfull, (n / NPART) & 1);
    Desc d;""", """    TL_CLK(tl_r);
    if (n >= 0) mbar_wait_s(pfull, (n / NPART) & 1);
    TL_ADD(lane == 0, 0, tl_r);
    Desc d;""")
# ---- kernel: entry, phases of the setup, combine, exit
k = rep(k, """  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // A launch past the call's last token has no rows either: it leaves before taking part in the call protocol, so
  // the generation counter does not count it.
  if (ROUTE_ROWS && __ldg(p.launch_tokens + p.launch) == __ldg(p.launch_tokens + p.launch + 1)) return;""",
        """  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
#ifdef TEST_TIMELINE
  if (tid == 0) {
    tl_cta(p)[TL_MAGIC] = 0x544C31;
    tl_cta(p)[TL_CLK_ENTRY] = clock64();
    tl_cta(p)[TL_ENTRY] = (long long)gtime();
  }
#endif
  // A launch past the call's last token has no rows either: it leaves before taking part in the call protocol, so
  // the generation counter does not count it.
  if (ROUTE_ROWS && __ldg(p.launch_tokens + p.launch) == __ldg(p.launch_tokens + p.launch + 1)) {
    TL_EV(tid == 0, TL_EMPTY_EXIT);
    return;
  }""")
k = rep(k, """  if (tid < NEXP) S.cnt[tid] = 0;
  if (tid == 0) {
    S.rr = p.rr;""", """  if (tid < NEXP) S.cnt[tid] = 0;
#ifdef TEST_TIMELINE
  for (int i = tid; i < NCW * 8 + 8; i += NTHREADS)
    S.tl[i] = 0;
#endif
  if (tid == 0) {
    S.rr = p.rr;""")
k = rep(k, """    S.coff = (size_t)S.cpar * CROWS;
  }
  __syncthreads();
  if (blockIdx.x == gridDim.x - 1 && tid < CSET)""", """    S.coff = (size_t)S.cpar * CROWS;
  }
  __syncthreads();
  TL_EV(tid == 0, TL_IDS);
  if (blockIdx.x == gridDim.x - 1 && tid < CSET)""")
k = rep(k, """    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
  if (warp != 0) {""", """    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
  TL_EV(tid == 0, TL_COUNTS);
  if (warp != 0) {""")
k = rep(k, """    if (warp < NCW) {
      build_pairs7(S, p, warp, lane);
    }
  }
  if (warp == 0) warp0_schedule(p, S, descs, ring_s, bars_s, lane);
  __syncthreads();""", """    if (warp < NCW) {
      build_pairs7(S, p, warp, lane);
      TL_EV(warp == 1 && lane == 0, TL_PAIRS);
    }
  }
  if (warp == 0) {
    warp0_schedule(p, S, descs, ring_s, bars_s, lane);
    TL_EV(lane == 0, TL_SCHED);
  }
  __syncthreads();
  TL_EV(tid == 0, TL_SETUP);""")
k = rep(k, """    consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);
    combine(p, S, ring, warp, lane);
  }
  __syncthreads();
  if (tid == 0) {
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(p.ctrl + C_GEN) : "memory");
  }""", """    consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);
    TL_EV(warp == 0 && lane == 0, TL_COMBINE_START);
    combine(p, S, ring, warp, lane);
    TL_EV(warp == 0 && lane == 0, TL_COMBINE_END);
  }
  __syncthreads();
#ifdef TEST_TIMELINE
  if (tid == 0) {
    long long* const tl = tl_cta(p);
    tl[TL_EXIT] = (long long)gtime();
    tl[TL_CLK_EXIT] = clock64();
    for (int i = 0; i < NCW * 8 + 8; i++)
      tl[TL_SUMS + i] = S.tl[i];
  }
#endif
  if (tid == 0) {
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(p.ctrl + C_GEN) : "memory");
  }""")

# ---- host: the timeline buffer after the route table
L = rep(L, """  CHECK_HOST(table_ints.unwrap() == RouteTable::ints(total_tokens))
      << "route_table has " << table_ints.unwrap() << " elements, need " << RouteTable::ints(total_tokens);""",
        """#ifdef TEST_TIMELINE
  // rig test only (research/b31): the timeline buffer follows the route table, 8-byte aligned
  const int64_t tl_ints = 2 + 2 * RouteTable::launches(total_tokens) * num_blocks * TL_SLOTS;
  CHECK_HOST(table_ints.unwrap() >= RouteTable::ints(total_tokens) + tl_ints)
      << "route_table has " << table_ints.unwrap() << " elements, the timeline build needs "
      << RouteTable::ints(total_tokens) + tl_ints;
#else
  CHECK_HOST(table_ints.unwrap() == RouteTable::ints(total_tokens))
      << "route_table has " << table_ints.unwrap() << " elements, need " << RouteTable::ints(total_tokens);
#endif""")
L = rep(L, """      maps);
  const auto* ids = static_cast<const int*>(topk_ids.data_ptr());""", """      maps);
#ifdef TEST_TIMELINE
  p.tl = reinterpret_cast<long long*>(
      (reinterpret_cast<uintptr_t>(static_cast<int*>(route_table.data_ptr()) + RouteTable::ints(total_tokens)) + 7) &
      ~uintptr_t{7});
#endif
  const auto* ids = static_cast<const int*>(topk_ids.data_ptr());""")

var = HERE / "variant"
var.mkdir(exist_ok=True)
for f in BASE.glob("nvfp4_experts*.cuh"):
    shutil.copy(f, var / f.name)
(var / "nvfp4_experts.cuh").write_text(k)
(var / "nvfp4_experts_launch.cuh").write_text(L)
CF = R / "b25" / "venv" / "bin" / "clang-format"
STYLE = R.parent / "wt-b" / "python" / "sglang" / "kernels" / "jit" / ".clang-format"
for name in ("nvfp4_experts.cuh", "nvfp4_experts_launch.cuh"):
    txt = subprocess.run([str(CF), f"--style=file:{STYLE}", str(var / name)], capture_output=True, text=True,
                         check=True).stdout
    (var / name).write_text(txt)
out = []
for name in ("nvfp4_experts.cuh", "nvfp4_experts_launch.cuh"):
    a = (BASE / name).read_text().splitlines(True)
    b = (var / name).read_text().splitlines(True)
    out += difflib.unified_diff(a, b, f"a/{DIR}{name}", f"b/{DIR}{name}", n=3)
(HERE / "timeline.diff").write_text("".join(out))
print("wrote timeline.diff and variant/")
