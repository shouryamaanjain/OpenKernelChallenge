# v285 = v284 + ERS: early routing for the sibling MoE at 1 < T <= 32 (knob _ERS, default 1).
# The pooler (wgemmc) computes its router rows first and counts them (v271's rsig); moeprep triggers at entry and
# routes from that counter (clear 2 | 8), publishing each routed token (rflag); the MoE kernel polls rflag instead of
# its top-of-kernel PDL wait, builds its schedule and issues its first weight TMAs (warp0_schedule) while the pooler's
# last CTAs drain and moeprep normalizes, and executes griddepcontrol.wait after the schedule barrier, before any role
# reads the token rows (moeprep's normalized output). Ids are read with ld.global.cg (L2-coherent).
# MoE host: rik == 2 means 'logits' carries the int32 flags ([1] = routed tokens).
# usage: python build_v285.py sub_v284.py sub_v285.py
import re, sys
SRC, DST = sys.argv[1:3]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:200])
    s = s.replace(old, new)


# ---------------- MoE kernel (MOE_SRC)
rep('''  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#ifdef IDS8''', '''  if (p.rflag) {   // layer early routing (ERS): the routing ids are published before moeprep finishes
    if (lane == 0) {
      int f_;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f_) : "l"(p.rflag) : "memory");
        if (f_ >= p.M) break;
        __nanosleep(64);
      }
    }
    __syncwarp();
  } else {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#ifdef IDS8''')
rep("    idv[u] = i < npairs ? __ldg(p.ids + i) : 0;", "    idv[u] = i < npairs ? __ldcg(p.ids + i) : 0;")
rep("    const int le = __ldg(p.ids + i) - lstart;\n    S.eid[i]", "    const int le = __ldcg(p.ids + i) - lstart;\n    S.eid[i]")
rep('''#ifndef W0FIRST
  if (warp == 0) warp0_schedule(p, S, descs, ring_s, bars_s, lane);
#endif
  __syncthreads();
  if (tid == 0) {
    TRACE(1);
  }
''', '''#ifndef W0FIRST
  if (warp == 0) warp0_schedule(p, S, descs, ring_s, bars_s, lane);
#endif
  __syncthreads();
  if (tid == 0) {
    TRACE(1);
  }
  if (p.rflag) asm volatile("griddepcontrol.wait;" ::: "memory");   // ERS: token rows (moeprep's normalization) from here on
''')
# Params field
m = re.search(r'^MOE_SRC\s*=\s*r"""(.*?)"""', s, re.S | re.M)
src = m.group(1)
amax_line = re.search(r"\n  int amax;[^\n]*\n", src)
assert amax_line
src2 = src[:amax_line.end()] + "  const int* rflag;          // layer ERS: routed-token count (nullptr: the top-of-kernel PDL wait)\n" + src[amax_line.end():]
src2 = src2.replace('  TORCH_CHECK(rik == 0, "rik is not supported by the rebased moe kernel");',
                    '  TORCH_CHECK(rik == 0 || rik == 2, "rik: 0, or 2 = layer early routing (logits = int32 flags, [1] = routed tokens)");\n  p.rflag = rik == 2 ? logits.data_ptr<int>() + 1 : nullptr;')
assert src2.count("p.rflag = rik == 2") == 1
s = s[:m.start(1)] + src2 + s[m.end(1):]

# ---------------- Python
rep('''_ERT = int(os.environ.get("MUSE_ERT", "0"))''', '''_ERS = int(os.environ.get("MUSE_ERS", "1"))   # v285: early routing for the sibling MoE at 1 < T <= 32 (router-first pooler, moeprep from a counter, MoE polls)
_ERT = int(os.environ.get("MUSE_ERT", "0"))''')
rep('''        ert = bool(_ERT and _MOE8 and T == 1 and T <= _MOE8_MAXT and not _MOE8_FUSE2)
        ws0 = st["ws0"][:nz + (4 if ert else 0)]   # v271: + [router counter, routed tokens] (zero at rest, last boundary)
        rfl = ws0[nz:nz + 4].view(torch.int32) if ert else st["nozi"]''', '''        ert = bool(_ERT and _MOE8 and T == 1 and T <= _MOE8_MAXT and not _MOE8_FUSE2)
        ers = bool(_ERS and 1 < T and not (_MOE8 and T <= _MOE8_MAXT) and T > _RIKMAX)   # v285: the sibling MoE path
        ws0 = st["ws0"][:nz + (4 if (ert or ers) else 0)]   # v271: + [router counter, routed tokens] (zero at rest, last boundary)
        rfl = ws0[nz:nz + 4].view(torch.int32) if (ert or ers) else st["nozi"]''')
rep('''rfl[:1] if ert else st["nozi"])''', '''rfl[:1] if (ert or ers) else st["nozi"])''')
rep('''                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0), rfl, 132)''',
    '''                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if (ert or ers) else 0) | (2 if ers else 0), rfl, 132)''')
L = s.index('''            _moe_mod(_moe_bk(T)).moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],''')
seg_end = s.index("moeA if hy else _NOZERO[0])", L) + len("moeA if hy else _NOZERO[0])")
seg = s[L:seg_end]
assert seg.count("logits, st[\"router_bias\"], 0, st[\"mss\"]") == 1, seg[-300:]
seg2 = seg.replace("logits, st[\"router_bias\"], 0, st[\"mss\"]", "(rfl if ers else logits), st[\"router_bias\"], (2 if ers else 0), st[\"mss\"]")
s = s[:L] + seg2 + s[seg_end:]
s = re.sub(r'"muse_layer_v284(_attn|_px|_m8|_moe)?"', lambda mo: f'"muse_layer_v285{mo.group(1) or ""}"', s)
s = s.replace('load_inline("muse_layer_v284_moe"', 'load_inline("muse_layer_v285_moe"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
