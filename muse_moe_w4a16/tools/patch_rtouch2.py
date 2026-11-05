"""RTOUCH2 (A path): the loader's L1 touches (LTOUCH) as NON-BLOCKING plain register loads instead of cp.async.ca:
cp.async fills complete in order behind the SM's in-flight bulk copies (a touch lands about when the consumer needs
the row, and its load then merges into the pending miss), while plain L2-hit loads bypass the stream. RTOUCH (Nov 4)
made the loader wait for its touch loads and lost; here the loads write a persistent 24-register sink that is only
read once, after the loader's last descriptor, so a touch stalls the loader only if the previous touch's loads are
still pending (WAW) when the next key change comes. x rows: ld.global.nc, W2 rows: ld.global.ca (load_b's first
try). HTOUCH is unchanged. Default off = unchanged. usage: python tools/patch_rtouch2.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
END = src.index('_D1K_CUDA = r"""')


def rep(a, b, n=1):
    global src
    head, tail = src[:END], src[END:]
    assert head.count(a) == n, (a[:80], head.count(a))
    src = head.replace(a, b) + tail


# sink declaration at the head of both loaders
rep("""  bool xready = false;
  int key_prev = -1;""", """  bool xready = false;
  int key_prev = -1;
#ifdef RTOUCH2
  uint32_t lsink[LT_MAXR * 8];
#pragma unroll
  for (int k = 0; k < LT_MAXR * 8; k++) lsink[k] = 0u;
#endif""", n=2)
# the sink's only reader, at the end marker (before break)
rep("""#ifdef DBG_B
      if (lane == 0) { TRACEV(120, dbg_r2); TRACEV(121, dbg_t2); }
#endif
      break;""", """#ifdef DBG_B
      if (lane == 0) { TRACEV(120, dbg_r2); TRACEV(121, dbg_t2); }
#endif
#ifdef RTOUCH2
      {
        uint32_t t = 0u;
#pragma unroll
        for (int k = 0; k < LT_MAXR * 8; k++) t ^= lsink[k];
        if (t == 0x9e3779b9u && d.ncols == 12345) S.tscr[0].x = t;  // (never: keeps the sink's loads)
      }
#endif
      break;""", n=1)
LT_OLD = """          for (int i = lane; i < d.ncols * (HD * 2 / 32); i += 32) {
            const int r = i / (HD * 2 / 32), sct = i % (HD * 2 / 32);
            const int pair = S.pairs[S.off[d.e] + d.col0 + r];
            const char* row = reinterpret_cast<const char*>(d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD
                                                                         : p.inter + S.coff + (size_t)pair * HD);
            cp_async16_ca(smem_u32(S.tscr + lane), row + sct * 32);
          }
          asm volatile("cp.async.commit_group;" ::: "memory");"""
LT_NEW = """#ifdef RTOUCH2
          {
            const char* rw[LT_MAXR];
#pragma unroll
            for (int r = 0; r < LT_MAXR; r++) {
              const int pair = r < d.ncols ? (int)S.pairs[S.off[d.e] + d.col0 + r] : 0;
              rw[r] = reinterpret_cast<const char*>(d.kind == 1 ? p.x + (size_t)(pair >> 3) * HD
                                                               : p.inter + S.coff + (size_t)pair * HD);
            }
            if (d.kind == 1) {
#pragma unroll
              for (int k = 0; k < LT_MAXR * 8; k++)
                if ((k >> 3) < d.ncols)
                  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(lsink[k]) : "l"(rw[k >> 3] + (lane + 32 * (k & 7)) * 32) : "memory");
            } else {
#pragma unroll
              for (int k = 0; k < LT_MAXR * 8; k++)
                if ((k >> 3) < d.ncols)
                  asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(lsink[k]) : "l"(rw[k >> 3] + (lane + 32 * (k & 7)) * 32) : "memory");
            }
          }
#else
""" + LT_OLD + """
#endif"""
rep(LT_OLD, LT_NEW, n=2)
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
