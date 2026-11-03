"""v455 M8ER: moe8 (T = 1, FR routing in moe8) routes BEFORE its PDL wait. The pooler (wgemmc) computes its router rows
first and bumps a counter per CTA once its router segments (+ escapes) are drained (the existing rsig path); moe8's routing
warp polls that counter (>= 132 pooler CTAs, ld.acquire) instead of griddepcontrol.wait, routes, builds the tables (so the
producer issues the first weight stages early), and only then waits on the PDL edge before loading the pooler output row
(x). Counter = ws0 slot after the attention counters (zeroed by the final bnd4 as ERT's). grid bit 57; knob _M8ER.
usage: python dev/build_v455.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)


# ---- moe8 params + host
rep("const int* rflag;\nint ecap;\n};", "const int* rflag;\nint ecap;\nconst int* ersig;   // v455 M8ER: the pooler's router-rows-done counter\n};")
rep("""if (p.dynpct > 0) {
TORCH_CHECK(p.dynpct <= 100 && amask.numel() >= 4, "moe8 dynamic tail: pool counters (amask[1..2])");""",
    """if ((grid >> 57) & 1) {   // v455 M8ER
TORCH_CHECK(p.froute && p.amax == 0 && p.dynpct == 0 && amask.numel() >= 1 && amask.scalar_type() == at::kInt, "moe8 M8ER: FR only, counter");
p.ersig = amask.data_ptr<int>();
}
if (p.dynpct > 0) {
TORCH_CHECK(p.dynpct <= 100 && amask.numel() >= 4, "moe8 dynamic tail: pool counters (amask[1..2])");""")
# ---- moe8 kernel: routing pass waits for the router rows only
rep("""__syncwarp();
} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
}
if (p.froute) {
if (lane == 0 && !rdry) tma_load_ef(smem_u32(frp), p.pp, HD * 4, bars_s + FRB * 8, l2_evict_normal());""",
    """__syncwarp();
} else if (p.ersig) {   // v455 M8ER: the router logits are complete once all 132 pooler CTAs drained their router rows
if (lane == 0) {
int f;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(p.ersig) : "memory");
if (f >= 132) break;
__nanosleep(32);
}
}
__syncwarp();
} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
}
if (p.froute) {
if (lane == 0 && !rdry && !p.ersig) tma_load_ef(smem_u32(frp), p.pp, HD * 4, bars_s + FRB * 8, l2_evict_normal());""")
rep("""__syncwarp();
if (lane == 0 && !rdry) mbar_arrive_rel(bars_s + TABB * 8);
}
if (p.froute) {
float ssq = 0.f;""", """__syncwarp();
if (lane == 0 && !rdry) mbar_arrive_rel(bars_s + TABB * 8);
}
if (p.ersig) {   // v455: the pooler output row (x) needs the whole predecessor
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (lane == 0) tma_load_ef(smem_u32(frp), p.pp, HD * 4, bars_s + FRB * 8, l2_evict_normal());
}
if (p.froute) {
float ssq = 0.f;""")
# ---- kernel_fn
rep("""        ert = bool(_ERT and _MOE8 and T == 1 and T <= _MOE8_MAXT and not _MOE8_FUSE2)
        ws0 = st["ws0"][:nz + (4 if ert else 0)]
        rfl = ws0[nz:nz + 4].view(torch.int32) if ert else st["nozi"]""",
    """        ert = bool(_ERT and _MOE8 and T == 1 and T <= _MOE8_MAXT and not _MOE8_FUSE2)
        m8er = bool((_M8ER & 3) and not ert and T == 1 and _M8FR and _MOE8 and T <= _MOE8_MAXT and _UCZ and T > _RIKMAX and not _MOE8_FUSE2 and _MOEH == 0)
        ws0 = st["ws0"][:nz + (4 if (ert or m8er) else 0)]
        rfl = ws0[nz:nz + 4].view(torch.int32) if (ert or m8er) else st["nozi"]""")
rep("""        ws0 = st["ws0"][:nz]
        ert, rfl = False, st["nozi"]""", """        ws0 = st["ws0"][:nz]
        ert, rfl, m8er = False, st["nozi"], False""")
rep("""| (_XFIRST_C << 22), rfl[:1] if ert else st["nozi"])""", """| (_XFIRST_C << 22), rfl[:1] if (ert or m8er) else st["nozi"])""")
rep("""                        | (((1 << 45) | (min(_ECAP, 7) << 46)) if ert else 0),""",
    """                        | (((1 << 45) | (min(_ECAP, 7) << 46)) if ert else 0) | ((1 << 57) if (m8er and fr and (_M8ER & 1)) else 0),""")
rep("""                        st["g_preexp"] if fr else _NOZERO[0], wts, st["m8am"])""",
    """                        st["g_preexp"] if fr else _NOZERO[0], wts, rfl if (m8er and fr and (_M8ER & 1)) else st["m8am"])""")
rep('_ERT = int(os.environ.get("MUSE_ERT", "0"))', '_ERT = int(os.environ.get("MUSE_ERT", "0"))\n_M8ER = int(os.environ.get("MUSE_M8ER", "0"))   # v455: 1 = moe8 routes before its PDL wait (+ pooler router rows first), 2 = pooler router rows first only')
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
