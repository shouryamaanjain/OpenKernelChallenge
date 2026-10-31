"""v325 = v318 + pooler L2 warming by the early-launched o-proj on FULL layers (8 < T <= 32: d16 / d32 full): the
GEMV_WARM loads (one word per 32-B sector of pooler CTA pc's next units) now carry an L2 evict_last policy so they can
survive the full attention's KV stream; _OWARMF units per pooler CTA (env MUSE_OWARMF, default 8; 0 = v318). The
sliding-layer warming (_OWARM) stays off (it lost: the sliding attention window is short and latency-bound).
usage: python dev/build_v325.py   (reads sub_v318.py, writes sub_v325.py)"""
SRC, OUT = "sub_v318.py", "sub_v325.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:150], n)
    s = s.replace(old, new)


rep("""        unsigned acc = 0;   // [U pc / G + skip, + n), CT_GSTRIDE bytes each, one 4-byte load per 32-byte sector
        const int nsec = wm_n * (CT_GSTRIDE_W / 32);""", """        unsigned acc = 0;   // [U pc / G + skip, + n), CT_GSTRIDE bytes each, one 4-byte load per 32-byte sector
        const int nsec = wm_n * (CT_GSTRIDE_W / 32);
        uint64_t wpol;   // v325: evict_last, so the lines outlive a full layer's KV stream
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(wpol));""")
rep("""                    if (s1 < nsec) asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v[j]) : "l"(pw + 8 * s1));""",
    """                    if (s1 < nsec) asm volatile("ld.global.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(v[j]) : "l"(pw + 8 * s1), "l"(wpol));""")
rep('extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcublasLt"]',
    'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DGEMV_WARM"], extra_ldflags=["-lcublasLt"]')
rep('_ext = load_inline("muse_layer_v297", cpp_sources=CPP_SRC', '_ext = load_inline("muse_layer_v297w", cpp_sources=CPP_SRC')
rep("""        if _OWARM and window and T <= _OWARM_MAXT:""", """        if _OWARMF and not window and 8 < T <= 32:   # v325: full layers: the pooler's next units into L2 during the attention
            ext.wgemmw(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], _OPREW | (_opc_field(T) << 8),
                       st["pr_c"][0], (D_EXPERT + 2 * N_EXPERTS) // 128 * (HIDDEN // 64), 132, _PREW, _OWARMF)
        elif _OWARM and window and T <= _OWARM_MAXT:""")
rep('_OWARM_MAXT = 32', '_OWARM_MAXT = 32\n_OWARMF = int(os.environ.get("MUSE_OWARMF", "8"))   # v325: pooler units per CTA warmed (evict_last) during full attention')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()))
