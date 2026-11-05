"""Make a fine-startup-trace copy of a submission (FT slots 90-101; item traces capped at 60, stage traces off).
usage: python tools/mkft.py sub_v120.py sub_v120ft.py"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n >= count, (old, n)
    s = s.replace(old, new, count)
rep('#define TRACE(slot) do { g_trace[blockIdx.x * 128 + (slot)] = gtime(); } while (0)',
    '#define TRACE(slot) do { g_trace[blockIdx.x * 128 + (slot)] = gtime(); } while (0)\n#define FT(slot) TRACE(slot)')
rep('#define TRACE(slot) do {} while (0)', '#define TRACE(slot) do {} while (0)\n#define FT(slot) do {} while (0)')
if '#define TRACE(slot) do { s_trace[(slot)] = gtime(); } while (0)' in s:  # TRACE_SMEM builds (v143+)
    rep('#define TRACE(slot) do { s_trace[(slot)] = gtime(); } while (0)',
        '#define TRACE(slot) do { s_trace[(slot)] = gtime(); } while (0)\n#define FT(slot) TRACE(slot)')
s = s.replace('item < 100', 'item < 60').replace('st < 24 && !S.wtr', 'st < 0 && !S.wtr')
# prologue
if '  // [ft90]\n' in s:
    rep('  // [ft90]\n', '  if (tid == 0) FT(90);\n')
else:
    rep('''    idv[u] = i < npairs ? __ldg(p.ids + i) : 0;
  }
''', '''    idv[u] = i < npairs ? __ldg(p.ids + i) : 0;
  }
  if (tid == 0) FT(90);
''')
import re as _re
_m = _re.search(r'  if \(tid == 0\) \{ S\.rr = p\.rr;[^\n]*\}\n(?:#ifdef MOE_WU\n[^\n]*\n#endif\n)?  __syncthreads\(\);\n', s)
assert _m, 'init line'
s = s[:_m.end()] + '  if (tid == 0) FT(91);\n' + s[_m.end():]
rep('''    S.coff = (size_t)S.cpar * CROWS;
  }
  __syncthreads();
''', '''    S.coff = (size_t)S.cpar * CROWS;
  }
  __syncthreads();
  if (tid == 0) FT(92);
''')
rep('''    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
''', '''    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
  if (tid == 0) FT(93);
''')
_bo = [l for l in s.splitlines(keepends=True) if l.startswith('__device__') and 'void build_order(Sched& S, int lane, const Params& p' in l]
assert _bo, 'build_order signature'
for _l in _bo:  # (v143+: two signatures under BOWARM / not; the dry warm-up run stamps too, the real one overwrites)
    s = s.replace(_l, _l + '  if (lane == 0 && !dry) FT(94);\n' if 'bool dry' in _l else _l + '  if (lane == 0) FT(94);\n')
if '    build_order(S, lane, p, ring_s, bars_s, false);\n    __syncwarp();\n' in s:
    rep('''    build_order(S, lane, p, ring_s, bars_s, false);
    __syncwarp();
''', '''    build_order(S, lane, p, ring_s, bars_s, false);
    __syncwarp();
    if (lane == 0) FT(95);
''')
else:
    rep('''    build_order(S, lane, p, ring_s, bars_s);
    __syncwarp();
''', '''    build_order(S, lane, p, ring_s, bars_s);
    __syncwarp();
    if (lane == 0) FT(95);
''')
rep('''      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const size_t xbytes''', '''      asm volatile("cp.async.commit_group;" ::: "memory");
      if (warp == 1 && lane == 0) FT(96);
    }
    const size_t xbytes''')
# producer / loader / reducer entry
import re
i = s.index('__device__ void producer(')
j = s.index('{', i) + 1
s = s[:j] + '\n  FT(97);' + s[j:]
i = s.index('__device__ void loader(')
j = s.index('{', i) + 1
s = s[:j] + '\n  if (lane == 0) FT(98);' + s[j:]
rep('''    const Desc d = descs[slot];
    if (d.kind == 0) {
      mbar_arrive_lane0(bars_s + slot * 8, lane);''', '''    const Desc d = descs[slot];
    if (n == 0 && lane == 0) FT(99);
    if (d.kind == 0) {
      mbar_arrive_lane0(bars_s + slot * 8, lane);''')
# consumer: after the first unit's B load
rep('''          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
''', '''          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
          if (warp == 0 && lane == 0 && n == 0) FT(100);
''')
# reducer: first real epilogue done
rep('''      epilogue(p, S, d, lane, v);
''', '''      epilogue(p, S, d, lane, v);
      if (lane == 0 && n == 0) FT(101);
''')
s = re.sub(r'load_inline\("(muse_moe_v\w+?)"', lambda m_: 'load_inline("' + m_.group(1) + 'ft"', s, count=1)
open(dst, 'w').write(s)
print('wrote', dst)
