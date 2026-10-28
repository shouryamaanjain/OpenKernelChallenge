"""v210 = v209 + o-proj late-unit L2 warming (knob _OWL, host prew bit 32 -> kernel wm_U = 1 with wm_n = 0): at T <= 32 the
o-proj (wgemm, 132 CTAs x 6 stages) holds ~7.8 weight units per CTA, so the last 1-2 units' TMAs go out after the PDL
wait, a DRAM round trip on the critical path right after the attention. The consumer warps (idle until their wait) now touch
those units' weight tiles (one 4-byte .cg load per 32-byte sector, one round trip per thread) before their PDL wait,
while the attention runs; the post-wait TMAs then hit L2. usage: python build_v210.py src.py out.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:90], n)
    s = s.replace(old, new)


# kernel: the consumer warps (idle until their wait) touch the post-wait units' tiles before their PDL wait
rep("""        if (acc == 0x9E3779B9u && zbuf != nullptr && zn4 == -1) zbuf[0].x = 0.f;   // never: keeps the loads
    }
    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];""", """        if (acc == 0x9E3779B9u && zbuf != nullptr && zn4 == -1) zbuf[0].x = 0.f;   // never: keeps the loads
    }
    if (!zm && wm_n == 0 && wm_U == 1 && nu > npre_) {
        // late-unit warming (v210): the units whose TMAs go out after the wait (the ring holds S) into L2 now, while the
        // previous kernel (the attention) still runs: one 4-byte load per 32-byte sector, independent loads (one round
        // trip per thread: 256 threads x 4 cover two 16 KB units), values folded into a never-true store
        const int nsec = (nu - npre_) * (ABYTES / 32);
        const unsigned* pw = (const unsigned*)(wpk + (size_t)(u0 + npre_) * ABYTES);
        unsigned v0 = 0, v1 = 0, v2 = 0, v3 = 0;
        const int sc = tid;
        if (sc < nsec) asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v0) : "l"(pw + 8 * sc));
        if (sc + 256 < nsec) asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v1) : "l"(pw + 8 * (sc + 256)));
        if (sc + 512 < nsec) asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v2) : "l"(pw + 8 * (sc + 512)));
        if (sc + 768 < nsec) asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v3) : "l"(pw + 8 * (sc + 768)));
        if ((v0 ^ v1 ^ v2 ^ v3) == 0x9E3779B9u && zn4 == -7) zbuf[0].x = 0.f;   // never: keeps the loads
    }
    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];""")
# host: prew bit 32 -> wm_U = 1 (plain wgemm path only; wgemmw keeps its own warming arguments)
rep("""    const int grid = (int)((prew >> 24) & 0xff);   // 0: all 132 SMs; else that many CTAs with 10 stages (T <= 8)
    if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);
    else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
}""", """    const int grid = (int)((prew >> 24) & 0xff);   // 0: all 132 SMs; else that many CTAs with 10 stages (T <= 8)
    const int owl = (int)((prew >> 32) & 1);         // late-unit L2 warming by the side warp (v210)
    if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid, nullptr, owl);
    else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, nullptr, owl);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, nullptr, owl);
    else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, nullptr, owl);
    else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, nullptr, owl);
}""")
# layer: knob + bit 32 on the plain o-proj call
rep('_OPC = int(os.environ.get("MUSE_OPC", "0"))',
    '_OWL = int(os.environ.get("MUSE_OWL", "1"))   # T <= 32 o-proj: late units warmed into L2 before the wait (v210)\n'
    '_OPC = int(os.environ.get("MUSE_OPC", "0"))')
rep("""            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], (10 if og_ else _OPREW) | (_OPCAP << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))""",
    """            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], (10 if og_ else _OPREW) | (_OPCAP << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24) | (_OWL << 32))""")
s = re.sub(r'"muse_layer_v209(_attn|_moe|_m8|_uk)?"', lambda m: f'"muse_layer_v210{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
