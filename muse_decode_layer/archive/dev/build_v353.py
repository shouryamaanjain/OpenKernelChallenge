"""v353 = v352 + _K2P: the 8 < T <= 32 pooler + router in ONE sk2f launch (keell0renz's fused 12-bit pooler with the router
as BF16 hi + lo, FP32 accumulation; bf16 pooled rows + fp32 logits) and moeprep reading bf16 pooled rows (clear bit 4).
usage: python dev/build_v353.py sub_v352.py sub_v353.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


# moeprep: bf16 pooled rows when clear & 16
s = rep(s, """        float v[8];
        float* pr = p + (size_t)t * ldp + i0;
        *(float4*)&v[0] = __ldcg((const float4*)pr); *(float4*)&v[4] = __ldcg((const float4*)(pr + 4));
        float ss = 0.f;""", """        float v[8];
        float* pr = p + (size_t)t * ldp + i0;
        if (clear & 16) {   // v353: bf16 pooled rows (sk2f)
            const uint4 u = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p) + (size_t)t * ldp + i0));
            const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
            #pragma unroll
            for (int k = 0; k < 4; k++) { const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[k])); v[2 * k] = f2.x; v[2 * k + 1] = f2.y; }
        } else {
            *(float4*)&v[0] = __ldcg((const float4*)pr); *(float4*)&v[4] = __ldcg((const float4*)(pr + 4));
        }
        float ss = 0.f;""")
s = rep(s, """        if (clear & 1) { reinterpret_cast<float4*>(pr)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(pr)[1] = make_float4(0.f, 0.f, 0.f, 0.f); }
        else if ((tid & 3) == 0) l2_discard(pr);""", """        if (clear & 1) { reinterpret_cast<float4*>(pr)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(pr)[1] = make_float4(0.f, 0.f, 0.f, 0.f); }
        else if (!(clear & 16) && (tid & 3) == 0) l2_discard(pr);""")
s = rep(s, """    launch_pdl(moeprep_kernel, dim3(T + (route ? (T + 15) / 16 : 0)), dim3(512), 0, at::cuda::getCurrentCUDAStream(), p.data_ptr<float>(),""",
        """    launch_pdl(moeprep_kernel, dim3(T + (route ? (T + 15) / 16 : 0)), dim3(512), 0, at::cuda::getCurrentCUDAStream(), (float*)p.data_ptr(),""")
# K2 prepare: pooler + router streams (router as BF16 hi + lo tile units, no escapes)
s = rep(s, """    layers = (("qkv_gate",) if _K2Q else ()) + (("o",) if _K2O else ()) + (("unpooler",) if _K2U else ())""",
        """    layers = (("qkv_gate",) if _K2Q else ()) + (("o",) if _K2O else ()) + (("unpooler",) if _K2U else ()) + (("pooler", "router") if _K2P else ())""")
s = rep(s, """        if layer not in layers or name not in _k2_SK2_PICK.values():
            continue
        comp = comps.get(layer)""", """        if layer not in layers or name not in _k2_SK2_PICK.values():
            continue
        if layer == "router":   # v353: BF16 hi + lo tile units, streamed with the router config (no escapes)
            w = weights["router"].float()
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            TT, U = w.shape[0] // 8, w.shape[1] // 64
            tub = torch.cat([_k2_sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(TT, U, 1024),
                             _k2_sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(TT, U, 1024)], dim=-1)
            out[name] = (ci, _k2_sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW), None, 0, 0, n_rows)
            continue
        comp = comps.get(layer)""")
s = rep(s, """    out["dummy"] = torch.zeros(8, dtype=torch.int64, device=dev)
    return out""", """    out["dummy"] = torch.zeros(8, dtype=torch.int64, device=dev)
    if "router" in out:
        out["router"] = out["router"][:2] + (out["dummy"],) + out["router"][3:]
        out["fused_part"] = torch.empty(32 * 4 * 32 * 8, dtype=torch.float32, device=dev)
        out["fused_cnt"] = torch.zeros(32, dtype=torch.int32, device=dev)
    return out


def _k2_pool(st, h, T, pre):   # v353: pooler (bf16) + router logits (fp32) in one sk2f launch
    k = st["k2"]
    ci, stream, tab, pmax, b4, n_rows = k["pooler"]
    out = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=h.device)
    outr = torch.empty((T, N_EXPERTS), dtype=torch.float32, device=h.device)
    e = _k2_mod()
    e.sk2_set_pdl((1 << 30) | pre)
    e.sk2f(stream, k["router"][1], h, out, outr, tab, pmax, b4, k["fused_part"], k["fused_cnt"], T, _k2__sk2_tokr(T))
    return out, outr""")
# knobs
s = rep(s, """_K2_PRE = {"qkv": 2, "o": 15, "un": 15}""", """_K2P = int(os.environ.get("MUSE_K2P", "1"))   # v353: sk2f pooler + router for 8 < T <= 32
_K2_PRE = {"qkv": 2, "o": 15, "un": 15, "pool": 2}""")
s = rep(s, "((_k2_mod,) if (_K2Q or _K2O or _K2U) else ())", "((_k2_mod,) if (_K2Q or _K2O or _K2U or _K2P) else ())")
s = rep(s, """    if _K2Q or _K2O or _K2U:   # v351: sk2 streams""", """    if _K2Q or _K2O or _K2U or _K2P:   # v351: sk2 streams""")
# dispatch: pooler + moeprep
s = rep(s, """    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""",
        """    k2p = bool(_K2P and 8 < T <= 32 and "pooler" in st.get("k2", {}))   # v353
    if k2p:
        p, logits = _k2_pool(st, h, T, _K2_PRE["pool"])
    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""")
s = rep(s, """          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0), rfl, 132)""",
        """          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                      (16 if k2p else 1) | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0), rfl, 132)""")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
