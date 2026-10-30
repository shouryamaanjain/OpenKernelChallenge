# v279 = v278 + o-proj-tail boundary (knob _OTB, default 1): at T <= 32 the o-proj GEMV (wgemm) finishes the first residual
# boundary (bnd4 #1) itself: s1 = a1 * s + b1 * rms(a), h = bf16(rms(s1) * g_preffn), the o-proj's fp32 accumulator rows
# zeroed after reading (bnd4's disc 2). T = 1: the last CTA; T > 1: every CTA counts itself done, then CTA t < T does token t.
# Removes the bnd4 #1 kernel + one PDL boundary at d1 (2.4 us), v1 (4.6), d16 (3.1), d32 (4.1 after the o-proj's exit);
# the pooler launches from the o-proj's trigger and prefetches during the o-proj (paced by _PCAP8 at T <= 8).
# usage: python build_v279.py sub_v278.py sub_v279.py
import sys

SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:200])
    s = s.replace(old, new)


# ---- tail: optional gb (nullptr = none) and a last-CTA path at T == 1 for the fp32 case
rep('''        if (e < nb) {
            float* br = out0 + (size_t)t * nb + e;
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                *(float4*)&bv[4 * q] = __ldcg((const float4*)(br + 4 * q));
                *(float4*)(br + 4 * q) = make_float4(0.f, 0.f, 0.f, 0.f);   // persistent split-K accumulator, zero for the next call
            }
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                const float4 g = __ldg((const float4*)(a.gb + e + 4 * q));
                bv[4 * q] *= g.x; bv[4 * q + 1] *= g.y; bv[4 * q + 2] *= g.z; bv[4 * q + 3] *= g.w;
            }
        } else {''', '''        if (e < nb) {
            float* br = out0 + (size_t)t * nb + e;
            #pragma unroll
            for (int q = 0; q < 8; q++) {
                *(float4*)&bv[4 * q] = __ldcg((const float4*)(br + 4 * q));
                *(float4*)(br + 4 * q) = make_float4(0.f, 0.f, 0.f, 0.f);   // persistent split-K accumulator, zero for the next call
            }
            if (a.gb) {
                #pragma unroll
                for (int q = 0; q < 8; q++) {
                    const float4 g = __ldg((const float4*)(a.gb + e + 4 * q));
                    bv[4 * q] *= g.x; bv[4 * q + 1] *= g.y; bv[4 * q + 2] *= g.z; bv[4 * q + 3] *= g.w;
                }
            }
        } else {''')
rep('''    } else {
        if (tid == 0) {
            int v;
            do { asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a.cnt) : "memory"); } while (v < G);
        }
        utb_bar(2, 288);
        const int t = (int)blockIdx.x;
        if (t >= T || warp >= 8) return;''', '''    } else {
        int t = (int)blockIdx.x;
        if (T == 1) {   // the last CTA to finish does token 0 (no wait)
            if (old != G - 1) return;
            __threadfence();
            t = 0;
        } else {
            if (tid == 0) {
                int v;
                do { asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a.cnt) : "memory"); } while (v < G);
            }
            utb_bar(2, 288);
        }
        if (t >= T || warp >= 8) return;''')
rep('''        utb_token(a, bv, t, e, s_red, tid);
        for (int i = t * 256 + tid; i < a.zn4; i += T * 256) a.zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
}''', '''        utb_token(a, bv, t, e, s_red, tid);
        for (int i = t * 256 + tid; i < a.zn4; i += T * 256) a.zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
}''')
# ---- host: the o-proj entry with the boundary (a copy of wgemm's dispatch with ua; gb none, no zb zeroing)
i = s.index("void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,\n           int64_t prew) {")
j = s.index("\n}\n", i) + 3
body = s[i:j]
nb = body.replace("void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,\n           int64_t prew) {",
                  "void wgemm_b1(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,\n           int64_t prew, torch::Tensor cnt, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out) {\n    TORCH_CHECK(x.size(0) <= 32 && N0 == 8192 && out0.scalar_type() == at::kFloat, \"wgemm_b1: the o-proj at T <= 32\");\n    UtbArgs ua = utb_args(cnt, s, alpha, beta, gnext, gnext, s_out, h_out, s_out.slice(0, 0, 0), s_out.slice(0, 0, 0), 1e-8, 1e-5);\n    ua.gb = nullptr; ua.zn4 = 0;")
assert nb != body
# every wgemm_launch call in the copy gets ua appended (they end with ');' on their line)
import re
lines = nb.split("\n")
out = []
cnt_calls = 0
for ln in lines:
    if "wgemm_launch<" in ln and ln.rstrip().endswith(");"):
        r = ln.rstrip()
        if r.endswith("(int)prew, grid);"):
            ln = r[:-2] + ", nullptr, 0, 0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ua);"
        elif r.endswith("(int)prew);"):
            ln = r[:-2] + ", 132, nullptr, 0, 0, 0, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, ua);"
        else:
            raise SystemExit("unexpected wgemm_launch call form: " + r)
        cnt_calls += 1
    out.append(ln)
nb = "\n".join(out)
assert cnt_calls >= 4, cnt_calls
s = s[:j] + nb + s[j:]
decl = "void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);"
assert s.count(decl) == 1
s = s.replace(decl, decl + "\nvoid wgemm_b1(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor cnt, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out);")
rep('"wgemmz_b", "wgemm_b"],', '"wgemmz_b", "wgemm_b", "wgemm_b1"],')

# ---- Python
rep('''_UTB = int(os.environ.get("MUSE_UTB", "1"))   # v278: T <= 8 unpooler-tail boundary (bnd4 #2 / bnd4z inside wgemm / wgemmz)''',
    '''_UTB = int(os.environ.get("MUSE_UTB", "1"))   # v278: T <= 8 unpooler-tail boundary (bnd4 #2 / bnd4z inside wgemm / wgemmz)
_OTB = int(os.environ.get("MUSE_OTB", "1"))   # v279: T <= 32 o-proj-tail boundary (bnd4 #1 inside wgemm)''')
rep('''        ws0 = st["ws0"][:nz + 12]   # v271: + [router counter, routed tokens]; v277 / v278: + [done counters] (zero at rest, last boundary)''',
    '''        ws0 = st["ws0"][:nz + 16]   # v271: + [router counter, routed tokens]; v277-v279: + [done counters] (zero at rest, last boundary)''')
rep('''        assert nz + 12 <= st["ws0"].numel()
        ws0 = st["ws0"][:nz + 12]   # v277 / v278: + [done counters] for the pooler-tail prep and the unpooler-tail boundary''',
    '''        assert nz + 16 <= st["ws0"].numel()
        ws0 = st["ws0"][:nz + 16]   # v277-v279: + [done counters] for the pooler-tail prep and the tail boundaries''')
rep('''        else:
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))''',
    '''        elif _OTB and _BND4_SMALL:   # v279: the o-proj finishes boundary #1 in its tail
            s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
            h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
            otb = True
            ext.wgemm_b1(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24),
                         ws0[nz + 12:nz + 16].view(torch.int32), data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h)
        else:
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))''')
rep('''    s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if T <= 2 and not _BND4_SMALL:
        ext.boundary_mc(a, a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, mom1, 1e-8, 1e-5, 0, st["nozb"][:0])''',
    '''    if not otb:
        s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
        h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if otb:
        pass
    elif T <= 2 and not _BND4_SMALL:
        ext.boundary_mc(a, a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, mom1, 1e-8, 1e-5, 0, st["nozb"][:0])''')
# otb flag defined before the o-proj branch
rep('''    if T <= GEMV_MAX_T:
        # T <= 8 sliding: the o-proj's weight prefetch starts 3 us into the short, latency-bound attention (after its''',
    '''    otb = False
    if T <= GEMV_MAX_T:
        # T <= 8 sliding: the o-proj's weight prefetch starts 3 us into the short, latency-bound attention (after its''')
s = s.replace('"muse_layer_v278"', '"muse_layer_v279"').replace('"muse_layer_v278_attn"', '"muse_layer_v279_attn"')
s = s.replace('"muse_layer_v278_px"', '"muse_layer_v279_px"').replace('"muse_layer_v278_m8"', '"muse_layer_v279_m8"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
