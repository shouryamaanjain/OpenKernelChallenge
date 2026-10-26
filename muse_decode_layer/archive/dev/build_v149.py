"""v149 = v148 + the MoE kernel's producer warp pulls the unpooler GEMV's first weight tiles into L2 after its last
MoE weight stage (T <= 32). With moe v107 the MoE CTAs all exit at the end, so the unpooler's CTAs (which cannot
co-reside with the moe kernel: registers) launch late and wait on DRAM for their first tiles; real loads (one 4-byte
ld.global.cg per 32-byte sector) leave them in L2. MoE CTA i warms unpooler CTA i's first wm_n units.
python build_v149.py [base] [out] [tag]   (knob: _UWARM units per unpooler CTA, 0 = off)"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v148.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v149.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v149"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:140])
    s = s.replace(old, new)


# Params: the next GEMV's weight tiles
rep("  uint8_t* prevr;            // per copy: the local expert of every (token, slot) of the last call that used it\n",
    "  uint8_t* prevr;            // per copy: the local expert of every (token, slot) of the last call that used it\n"
    "  const uint8_t* wm_base;    // layer: the unpooler's weight tiles (warmed into L2 by the producer warp at the end)\n"
    "  int wm_U, wm_G, wm_n, wm_stride, wm_bytes;   // its units, grid, units warmed per CTA, tile stride / bytes\n")
# the producer warp, after its last stage: warm the unpooler CTA blockIdx.x's first units
rep("""    if (warp == W_PROD) {
      if (lane == 0) producer(p, S, descs, ring_s, bars_s, &tm1, &tm2);
      __syncwarp();
    } else if (warp == W_HELP) {""", """    if (warp == W_PROD) {
      if (lane == 0) producer(p, S, descs, ring_s, bars_s, &tm1, &tm2);
      __syncwarp();
      if (p.wm_n > 0) {   // layer: the unpooler's first tiles into L2 (its CTAs launch only as these exit)
        const int nsec = p.wm_bytes / 32;
        for (int pc = blockIdx.x; pc < p.wm_G; pc += gridDim.x) {
          const int u0 = (int)((long)p.wm_U * pc / p.wm_G), u1 = (int)((long)p.wm_U * (pc + 1) / p.wm_G);
          const int nt = min(p.wm_n & 255, u1 - u0);
          if (p.wm_n & 256) {   // bulk L2 prefetch: fire and forget (does not hold the CTA; partial warming)
            if (lane < nt)
              asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.wm_base + (size_t)(u0 + lane) * p.wm_stride),
                           "r"(p.wm_bytes & ~15) : "memory");
          } else {              // real loads, all in flight at once (one round trip; holds the warp until they land)
            unsigned acc = 0;
            const int tot = nt * nsec;   // sectors over the CTA's first nt tiles
            for (int s0 = lane; s0 < tot; s0 += 32 * 32) {
              unsigned v[32];
#pragma unroll
              for (int j = 0; j < 32; j++) {
                const int s1 = s0 + 32 * j;
                v[j] = 0;
                if (s1 < tot) {
                  const unsigned* w = reinterpret_cast<const unsigned*>(p.wm_base + (size_t)(u0 + s1 / nsec) * p.wm_stride);
                  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v[j]) : "l"(w + 8 * (s1 % nsec)));
                }
              }
#pragma unroll
              for (int j = 0; j < 32; j++) acc ^= v[j];
            }
            if (acc == 0x9E3779B9u && p.wm_U < 0) p.ctrl[0] = 0;   // never: keeps the loads
          }
        }
      }
    } else if (warp == W_HELP) {""")
# moe_forward: wm arguments
SIG_OLD = "torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,\n                 int64_t grid, int64_t rr, torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss"
SIG_NEW = ("torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,\n                 int64_t grid, int64_t rr, torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss,\n"
           "                 torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_n, int64_t wm_stride, int64_t wm_bytes")
assert s.count(SIG_OLD) == 2, s.count(SIG_OLD)   # definition + MOE_CPP declaration
s = s.replace(SIG_OLD, SIG_NEW)
rep("  p.prevr = prevr.data_ptr<uint8_t>();\n",
    "  p.prevr = prevr.data_ptr<uint8_t>();\n"
    "  p.wm_base = wm_n > 0 ? (const uint8_t*)wm.data_ptr() : nullptr;\n"
    "  p.wm_U = (int)wm_U; p.wm_G = (int)wm_G; p.wm_n = wm_n > 0 ? (int)wm_n : 0; p.wm_stride = (int)wm_stride; p.wm_bytes = (int)wm_bytes;\n")
# python: knob, and the unpooler's tiles per T at the three call sites
rep("\ndef kernel_fn(data, st):\n", "\n_UWARM = 0   # T <= 32: units per unpooler CTA warmed into L2 by the moe kernel's producer warp (0: off; + 256: bulk prefetch). H100: real loads delay the moe end (negative), bulk prefetch neutral\n\ndef kernel_fn(data, st):\n")
rep("    assert T <= SIB_MAX_M\n", """    assert T <= SIB_MAX_M
    if _UWARM and T <= 8:      # unpooler slice on wgemm: 128 x 64 bf16 tiles (16 KB), rows < nf
        wm_args = (st["unpooler_t"], (nf // 128) * (D_EXPERT // 64), 132, _UWARM, 16384, 16384)
    elif _UWARM and T <= GEMV_MAX_T:   # wgemmc: 12-bit tiles (CT_GSTRIDE apart, CT_BYTES read)
        wm_args = (st["unp_c"][0], (HIDDEN // 128) * (D_EXPERT // 64), 132, _UWARM, 13312, 12416)
    else:
        wm_args = (_NOZERO[0], 0, 1, 0, 0, 0)
""")
rep('logits, st["router_bias"], 0, st["mss"])', 'logits, st["router_bias"], 0, st["mss"], *wm_args)')
rep('logits, st["router_bias"], 1, st["mss"])', 'logits, st["router_bias"], 1, st["mss"], *wm_args)')
rep('pr, st["router_bias"], 0, st["mss"])', 'pr, st["router_bias"], 0, st["mss"], *wm_args)')
s = re.sub(r'"muse_layer_v\d+(_attn|_moe)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
