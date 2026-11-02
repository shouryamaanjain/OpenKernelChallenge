"""v411 PQ0: the q_len-8 attention kernels built with -DPQ=0 (FP8 E4M3 queries, one plane, as FA3 / the rules allow)
for batches >= _A_PQ0_MINB; PQ=1 (two FP8 query planes, adopted Oct 26 for the outlier test's routing robustness)
stays for smaller batches. Knob _A_PQ0_MINB (0 = off); _A_PQ0_PRE builds the PQ0 module in prepare's parallel phase.
Applied AFTER dev/build_pxpar.py (its build-list line). usage: python3 dev/build_v411.py src.py out.py"""
import sys

src_f, out_f = sys.argv[1:3]
s = open(src_f).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep("""def _attn_mod():
    global _attn
    if _attn is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _attn = load_inline(_ATTN_NAME, cpp_sources=ATTN_CPP, cuda_sources=ATTN_SRC, functions=["attn_run"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DPQ=1"] if _A_PQ else []), verbose=False)
    return _attn
""", """def _attn_mod():
    global _attn
    if _attn is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _attn = load_inline(_ATTN_NAME, cpp_sources=ATTN_CPP, cuda_sources=ATTN_SRC, functions=["attn_run"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DPQ=1"] if _A_PQ else []), verbose=False)
    return _attn


_attn_pq0 = [None]


def _attn_mod_pq0():   # v411: one FP8 query plane (q_len-8 kernels at B >= _A_PQ0_MINB)
    if _attn_pq0[0] is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _attn_pq0[0] = load_inline(_ATTN_NAME + "_pq0", cpp_sources=ATTN_CPP, cuda_sources=ATTN_SRC, functions=["attn_run"],
                                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DPQ=0"], verbose=False)
    return _attn_pq0[0]
""")
rep("""    else:
     _attn_mod().attn_run(qkv_bf, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],""",
"""    else:
     (_attn_mod_pq0() if (L == 8 and _A_PQ0_MINB and B >= _A_PQ0_MINB) else _attn_mod()).attn_run(qkv_bf, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],""")
rep("""    ths = [threading.Thread(target=run, args=(f,)) for f in ((_px_mod,) if _PX else ()) + (_load, _attn_mod, _A7__att7,""",
"""    ths = [threading.Thread(target=run, args=(f,)) for f in ((_px_mod,) if _PX else ()) + ((_attn_mod_pq0,) if (_A_PQ0_MINB or _A_PQ0_PRE) else ()) + (_load, _attn_mod, _A7__att7,""")
rep("""_A_PQ = True
""", """_A_PQ = True
_A_PQ0_MINB = int(os.environ.get("MUSE_A_PQ0_MINB", "0"))   # v411: q_len-8 attention with one FP8 query plane from this batch
_A_PQ0_PRE = int(os.environ.get("MUSE_A_PQ0_PRE", "0"))
""")
open(out_f, "w").write(s)
compile(s, out_f, "exec")
print("wrote", out_f, len(s.encode()))
