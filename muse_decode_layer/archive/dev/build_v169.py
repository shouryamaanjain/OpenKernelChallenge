"""v169 = v167 + hybrid MoE for T > 32 (knob _MOEH = amax, default 8; 0 = off): moe8 in its hybrid mode takes the
local experts with 1..amax tokens (one 8-token chunk each, its fused W13 -> W2 quads) and moe8c combines their routes
into moeA [T, 4096] bf16; then the moe session's kernel runs with those experts removed (their pairs marked non-local
right after its counts; p.amax) and adds moeA in its combine (p.addend). The small experts are most of the bytes at
v16 / v32 (judge-like routing: ~60%) and moe8 streams them faster than the A path of the moe session's kernel.
python build_v169.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v167.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v169.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v169"
s = open(SRC).read()
m8 = open(D + "dev/moe8_src.py").read()
m8_src = re.search(r'\nMOE8_SRC = r"""(.*?)"""\n', m8, re.S).group(1)
m8_cpp = re.search(r'\nMOE8_CPP = """(.*?)"""\n', m8, re.S).group(1)


def rep(old, new, cnt=1, lo=0, hi=None):
    """replace inside s[lo:hi] (exactly cnt occurrences there)"""
    global s
    hi = len(s) if hi is None else hi
    seg = s[lo:hi]
    assert seg.count(old) == cnt, (seg.count(old), old[:200])
    s = s[:lo] + seg.replace(old, new) + s[hi:]


# ---- moe8: the dev source (hybrid mode), keeping the layer's build defines (16 consumer warps, 3 slots, no fused mode)
i = s.index('\nMOE8_SRC = r"""') + len('\nMOE8_SRC = r"""')
j = s.index('"""', i)
old = s[i:j]
defs = "".join(l + "\n" for l in old.split("#include")[0].splitlines() if l.startswith("#define M8_"))
assert m8_src.startswith("\n") and "M8_NCW 16" in defs, defs
s = s[:i] + "\n" + defs + m8_src[1:] + s[j:]
i = s.index('\nMOE8_CPP = """') + len('\nMOE8_CPP = """')
j = s.index('"""', i)
s = s[:i] + m8_cpp + s[j:]
# existing moe8 calls (T <= 32): no hybrid mode
rep('''_NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts)''', '''_NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts, _NOZERO[0])''')
rep('''                        p, logits, st["router_bias"], st["g_preexp"], wts)''',
    '''                        p, logits, st["router_bias"], st["g_preexp"], wts, _NOZERO[0])''')
rep('''moe, _NOZERO[0], _NOZERO[0], st["mgs2"])''', '''moe, _NOZERO[0], _NOZERO[0], st["mgs2"], _NOZERO[0])''', 2)

# ---- the moe session's kernel: hybrid split + addend
lo = s.index('\nMOE_SRC = r"""')
hi = s.index('\nMOE_CPP = """')
rep('''  int wm_U, wm_G, wm_n, wm_stride, wm_bytes;   // its units, grid, units warmed per CTA, tile stride / bytes
};''', '''  int wm_U, wm_G, wm_n, wm_stride, wm_bytes;   // its units, grid, units warmed per CTA, tile stride / bytes
  int amax;                  // layer hybrid (T > 32): the local experts with 1..amax tokens are moe8's (skipped here)
  const __nv_bfloat16* addend;   // ... and their share of the output [M][HD], added in the combine (nullptr: none)
};''', 1, lo, hi)
hi = s.index('\nMOE_CPP = """')
rep('''    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
''', '''    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
  if (p.amax > 0) {   // layer hybrid: moe8 took the experts with at most amax tokens; their pairs are not local here
    for (int i = tid; i < npairs; i += NTHREADS) {
      const int e = S.eid[i];
      if (e < NEXP && S.cnt[e] <= p.amax) S.eid[i] = (unsigned char)NEXP;
    }
    __syncthreads();
    if (tid < NEXP && S.cnt[tid] <= p.amax) S.cnt[tid] = 0;
    __syncthreads();
  }
''', 1, lo, hi)
hi = s.index('\nMOE_CPP = """')
rep('''    float o[16];
#pragma unroll
    for (int q = 0; q < 16; q++) o[q] = 0.f;
''', '''    float o[16];
    if (p.addend) {   // layer hybrid: moe8's experts' share of this token's output
      const uint4* ap = reinterpret_cast<const uint4*>(p.addend + (size_t)t * HD + f);
      const uint4 a2[2] = {__ldcg(ap), __ldcg(ap + 1)};
      const __nv_bfloat162* ah = reinterpret_cast<const __nv_bfloat162*>(a2);
#pragma unroll
      for (int q = 0; q < 8; q++) { const float2 v = __bfloat1622float2(ah[q]); o[2 * q] = v.x; o[2 * q + 1] = v.y; }
    } else {
#pragma unroll
      for (int q = 0; q < 16; q++) o[q] = 0.f;
    }
''', 1, lo, hi)
hi = s.index('\nMOE_CPP = """')
rep('''                 torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_n, int64_t wm_stride, int64_t wm_bytes) {
  Params p;''', '''                 torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_n, int64_t wm_stride, int64_t wm_bytes,
                 int64_t amax, torch::Tensor addend) {
  Params p;
  p.amax = (int)amax;
  p.addend = addend.numel() ? reinterpret_cast<const __nv_bfloat16*>(addend.data_ptr()) : nullptr;''', 1, lo, hi)
rep('''                 torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_n, int64_t wm_stride, int64_t wm_bytes);
"""''', '''                 torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_n, int64_t wm_stride, int64_t wm_bytes,
                 int64_t amax, torch::Tensor addend);
"""''')

# ---- layer: calls, buffers, knob
# T <= 32 without full moe8 (T > _MOE8_MAXT): optionally the hybrid as well (T >= _MOEH_T)
rep('''          else:
            _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0),
                               logits, st["router_bias"], 0, st["mss"], *wm_args)''',
    '''          else:
            hy = _MOEH > 0 and T >= _MOEH_T   # hybrid here too: the hot experts on the moe session's W path
            if hy:
                m8 = _moe8_mod()
                moeA = st["moeA_buf"][:T]
                m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"],
                            st["mgrid"] | (_M8CAP << 16) | (_MOEH << 24), _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts,
                            st["m8am"])
                m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moeA, _NOZERO[0], _NOZERO[0], st["mgs2"],
                             st["m8am"])
            _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0),
                               logits, st["router_bias"], 0, st["mss"], *wm_args, _MOEH if hy else 0, moeA if hy else _NOZERO[0])''')
rep('''        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0)
        _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0),
                               pr, st["router_bias"], 0, st["mss"], *wm_args)''',
    '''        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0)
        hy = _MOEH > 0 and T <= 256
        if hy:   # hybrid: moe8 takes the experts with at most _MOEH tokens (-> moeA), the moe session's kernel the rest
            m8 = _moe8_mod()
            moeA = st["moeA_buf"][:T]
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"],
                        st["mgrid"] | (_M8CAP << 16) | (_MOEH << 24), _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts,
                        st["m8am"])
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moeA, _NOZERO[0], _NOZERO[0], st["mgs2"],
                         st["m8am"])
        _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0),
                               pr, st["router_bias"], 0, st["mss"], *wm_args, _MOEH if hy else 0, moeA if hy else _NOZERO[0])''')
rep('''st["mss"], *wm_args)''', '''st["mss"], *wm_args, 0, _NOZERO[0])''', 1)
rep('''        st["m8z"] = torch.zeros((32 * 8, 4096), dtype=torch.float32, device=dev)''',
    '''        st["m8z"] = torch.zeros((256 * 8, 4096), dtype=torch.float32, device=dev)   # hybrid: T <= 256 (any _MOEH at run time)
        st["m8am"] = torch.zeros((4,), dtype=torch.int32, device=dev)   # hybrid: moe8's expert mask (moe8c reads it)
        st["moeA_buf"] = torch.empty((256, 4096), dtype=torch.bfloat16, device=dev)''')
rep('''_M8CAP = int(os.environ.get("MUSE_M8CAP", "0"))   # moe8: at most this many weight stages issued but not landed (0: off)
''', '''_M8CAP = int(os.environ.get("MUSE_M8CAP", "0"))   # moe8: at most this many weight stages issued but not landed (0: off)
_MOEH = int(os.environ.get("MUSE_MOEH", "8"))   # T > 32: moe8 takes the local experts with <= _MOEH tokens (0: off)
_MOEH_T = int(os.environ.get("MUSE_MOEH_T", "33"))   # ... and at T >= _MOEH_T below that when full moe8 does not apply
''')
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
