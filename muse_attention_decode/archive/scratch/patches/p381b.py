# p381: D1F (decode1 full) prologue page-table entries by coalesced 4-byte loads (one 128-byte line per warp instruction)
# instead of 4-byte cp.async copies (processed ~1 lane per clock per SM, 2 CTAs per SM): they land with the length.
import sys
src, dst, mod = sys.argv[1:4]
s = open(src).read()
import re
m = re.search(r'load_inline\("([^"]+)"', s)
s = s.replace(m.group(0), f'load_inline("{mod}"')
old = "  } else for (int tl = 0; tl < (D1S ? 2 : 2 * STAGES - 1); tl++) issue_idx(tl);\n  cp_commit();\n"
assert s.count(old) == 1
new = """  } else if (!D1F) for (int tl = 0; tl < (D1S ? 2 : 2 * STAGES - 1); tl++) issue_idx(tl);
  // D1F: the first 2 STAGES - 1 tiles' entries by coalesced loads (positions p0 + tid + 128 i), stored after the rows
  constexpr int D1FE = 2 * STAGES - 1;
  int d1fe[(D1FE * TILE + NTHR - 1) / NTHR];
  if constexpr (D1F) {
    #pragma unroll
    for (int i = 0; i < (D1FE * TILE + NTHR - 1) / NTHR; i++) {
      const int k = tid + NTHR * i, pos = p0 + k;
      d1fe[i] = 0;   // volatile asm: the loads issue here, ahead of the barriers (a plain __ldg was sunk past them)
      if (k < D1FE * TILE && k < ntiles * TILE && pos < maxpos)
        asm volatile("ld.global.nc.b32 %0, [%1];\\n" : "=r"(d1fe[i]) : "l"(ptab + pos));
    }
  }
  cp_commit();
"""
s = s.replace(old, new)
old2 = """      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
  }
  cp_wait<0>();
  csync();
  if (ptbulk) {"""
assert s.count(old2) == 1
new2 = """      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
  }
  if constexpr (D1F) {   // slot layout of issue_idx: token t of tile tl at 4 (t & 15) + (t >> 4)
    #pragma unroll
    for (int i = 0; i < (D1FE * TILE + NTHR - 1) / NTHR; i++) {
      const int k = tid + NTHR * i, tl = k >> 6, tk = k & 63;
      if (k < D1FE * TILE) idxr[(tl % (2 * STAGES)) * TILE + 4 * (tk & 15) + (tk >> 4)] = d1fe[i];
    }
  }
  cp_wait<0>();
  csync();
  if (ptbulk) {"""
s = s.replace(old2, new2)
open(dst, "w").write(s)
print("wrote", dst)
