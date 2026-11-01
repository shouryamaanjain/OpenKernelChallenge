"""v339 = v338 + SST: at T <= 8 the o-proj's side warp (wgemm warp 9, before its PDL wait, i.e. during the attention)
touches the small layer state the later kernels read (norm vectors, the T <= 8 slices of the zero-at-rest accumulators,
merge counters, z-mode unpooler / MoE scratch) into L2 (evict_last, one 4-byte load per 32-byte sector, no consumer so
the warp never stalls on them). Reuses wgemmw's dead GEMV_WARM arguments: wm_n < 0 = -(table entries), wm = an int64
[n, 2] (address, bytes) table. Knob _SST / MUSE_SST (default 1). H100: the whole small state pre-touched cuts d1 s by
~1.2 us (dev/kvt_probe.py TOUCH_MODE 1)."""
SRC, OUT = "sub_v338.py", "sub_v339.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep("""    if (warp == 9) {  // side warp: zero the later kernels' accumulators, then the staged split-K flushes
""", """    if (warp == 9) {  // side warp: zero the later kernels' accumulators, then the staged split-K flushes
        if (wm_n < 0 && wm_base != nullptr) {   // v339 SST: small layer state into L2 while the attention runs (never consumed)
            const long long* tab = reinterpret_cast<const long long*>(wm_base);
            uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
            for (int e = 0; e < -wm_n; e++) {
                const char* base = reinterpret_cast<const char*>(tab[2 * e]);
                const long nsec = (tab[2 * e + 1] + 31) >> 5;
                for (long sct = (long)blockIdx.x * 32 + lane; sct < nsec; sct += (long)gridDim.x * 32) {
                    unsigned v_; asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v_) : "l"(base + sct * 32), "l"(pol));
                }
            }
        }
""")
rep("""    const unsigned char* wmb = wm_n > 0 ? (const unsigned char*)wm.data_ptr() : nullptr;
#ifndef GEMV_WARM
    TORCH_CHECK(wm_n == 0, "wgemm: L2 warming is compiled out (GEMV_WARM)");
#endif""", """    const unsigned char* wmb = wm_n != 0 ? (const unsigned char*)wm.data_ptr() : nullptr;
#ifndef GEMV_WARM
    TORCH_CHECK(wm_n <= 0, "wgemm: L2 warming is compiled out (GEMV_WARM); wm_n < 0 = v339 small-state touch");
#endif""")
# prepare: the touch table
rep("""    _lt_tune(st, dev)
    print(f"prepare done in {_tp.time() - _tp0:.1f} s", flush=True)
    return st
""", """    _lt_tune(st, dev)
    _sst_table(st, dev)
    print(f"prepare done in {_tp.time() - _tp0:.1f} s", flush=True)
    return st


def _sst_table(st, dev):
    \"\"\"v339: (address, bytes) of the small state a T <= 8 step reads after the o-proj\"\"\"
    ent = []
    for k in ("a1", "b1", "a2", "b2", "g_preffn", "g_postffn", "g_next", "g_preexp", "post_w32", "mss", "mprevr", "mctrl",
              "router_bias", "ucY", "ucss", "m8am"):
        if k in st and torch.is_tensor(st[k]) and st[k].is_cuda:
            ent.append((st[k].data_ptr(), st[k].numel() * st[k].element_size()))
    for k, nb in (("ws_acc", 1 << 20), ("ws0", 1 << 14), ("m8z", 8 * 4096 * 4)):
        if k in st:
            ent.append((st[k].data_ptr(), min(nb, st[k].numel() * st[k].element_size())))
    st["sst"] = torch.tensor(ent, dtype=torch.int64, device=dev).contiguous()
""")
rep('_LV8 = int(os.environ.get("MUSE_LV8", "1"))   # v338: verify-1 sliding on lean8s',
    '_LV8 = int(os.environ.get("MUSE_LV8", "1"))   # v338: verify-1 sliding on lean8s\n_SST = int(os.environ.get("MUSE_SST", "1"))   # v339: T <= 8 small-state L2 touch by the o-proj side warp')
# the T <= 8 o-proj call: wgemmw with the touch table
rep("""        else:
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))""",
    """        elif _SST and T <= 8 and "sst" in st:   # v339
            ext.wgemmw(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24),
                       st["sst"], 0, 0, 0, -st["sst"].shape[0])
        else:
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))""")
rep('"muse_layer_v297"', '"muse_layer_v339"')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
