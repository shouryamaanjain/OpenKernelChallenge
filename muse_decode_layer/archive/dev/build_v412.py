"""v412 moe8 FR start-up (T = 1, froute; local in-layer stamps dev/m8il_local.py: PDL wait -> tables 5.4 us cold / 3.2
warm, tables -> XLB 3.1 us, first stage data 11.8 us after entry):
- DRYR (grid bit 52): the routing warp runs its routing code once BEFORE griddepcontrol.wait on stale logits (no TMA,
  no tables arrive, no ids/wts output) so the post-wait pass runs warm (one loop body: #pragma unroll 1).
- CXB (grid bit 53): consumer warps build their x slice (bf16(p * gain)) straight from the landed p / gain tiles (FRB)
  instead of waiting for the routing warp's serial 32-step loop (XLB); a consumer-only named barrier (9) keeps the gain
  tile (PART) intact until every consumer warp has read it; the routing warp keeps only the sum of squares (rr).
Knobs _M8DRYR / _M8CXB (default 1). usage: python3 dev/build_v412.py src.py out.py"""
import sys

src_f, out_f = sys.argv[1:3]
full = open(src_f).read()
a = full.index('\nMOE8_SRC = r"""') + 1
b = full.index('"""', a + 20)
src = full[a:b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:100])
    src = src.replace(old, new)


rep("""int xbulk;
int froute;
""", """int xbulk;
int froute;
int dryr;
int cxb;
""")
rep("""float rr = 1.f;
int fr_e = -1;
if (p.rflag) {
if (lane == 0) {
int f;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(p.rflag) : "memory");
if (f >= p.T) break;
__nanosleep(64);
}
}
__syncwarp();
} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
float* frp = reinterpret_cast<float*>(smem + ZST_OFF) + (NCW / 2) * (MAXT * ZST_LD);
if (p.froute) {
if (lane == 0) tma_load_ef(smem_u32(frp), p.pp, HD * 4, bars_s + FRB * 8, l2_evict_normal());
""", """float rr = 1.f;
int fr_e = -1;
float* frp = reinterpret_cast<float*>(smem + ZST_OFF) + (NCW / 2) * (MAXT * ZST_LD);
#pragma unroll 1
for (int rpass = (p.froute && p.dryr) ? 0 : 1; rpass < 2; rpass++) {   // v412 DRYR: pass 0 = pre-wait dry routing
const bool rdry = rpass == 0;
fr_e = -1;
if (!rdry) {
if (p.rflag) {
if (lane == 0) {
int f;
for (;;) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(f) : "l"(p.rflag) : "memory");
if (f >= p.T) break;
__nanosleep(64);
}
}
__syncwarp();
} else {
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
}
if (p.froute) {
if (lane == 0 && !rdry) tma_load_ef(smem_u32(frp), p.pp, HD * 4, bars_s + FRB * 8, l2_evict_normal());
""")
rep("""if (lane < 8) {
fr_e = e;
if (blockIdx.x == 0) { p.ids_out[lane] = e; p.wts_out[lane] = __fdividef(sv, tot + 1e-15f); }
}
}
{
const int npairs = p.T * TOPK;
int v0 = p.froute ? (fr_e >= 0 ? fr_e - ls : -1) :""", """if (lane < 8) {
fr_e = e;
if (blockIdx.x == 0 && !rdry) { p.ids_out[lane] = e; p.wts_out[lane] = __fdividef(sv, tot + 1e-15f); }
}
}
{
const int npairs = p.T * TOPK;
int v0 = p.froute ? (fr_e >= 0 ? fr_e - ls : -1) :""")
rep("""if (lane == 0) {
S.E = E_; S.U = U_; S.ns = u1 - u0;
if (u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
}
}
__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + TABB * 8);
""", """if (lane == 0) {
S.E = E_; S.U = U_; S.ns = u1 - u0;
if (u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
}
}
__syncwarp();
if (lane == 0 && !rdry) mbar_arrive_rel(bars_s + TABB * 8);
}
""")
rep("""const float4 v = *reinterpret_cast<const float4*>(frp + 128 * j + 4 * lane);
const float4 gg = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(smem + PART_OFF) + 128 * j + 4 * lane);
ssq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
uint2 h;
h.x = bf2(v.x * gg.x, v.y * gg.y); h.y = bf2(v.z * gg.z, v.w * gg.w);
*reinterpret_cast<uint2*>(xb + 128 * j + 4 * lane) = h;
""", """const float4 v = *reinterpret_cast<const float4*>(frp + 128 * j + 4 * lane);
ssq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
if (!p.cxb) {   // v412 CXB: the consumers build their own x slices
const float4 gg = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(smem + PART_OFF) + 128 * j + 4 * lane);
uint2 h;
h.x = bf2(v.x * gg.x, v.y * gg.y); h.y = bf2(v.z * gg.z, v.w * gg.w);
*reinterpret_cast<uint2*>(xb + 128 * j + 4 * lane) = h;
}
""")
rep("""const bool valid = !dry && idx < S.ntok[e];
if ((p.xbulk || p.froute) && !dry) {""", """const bool valid = !dry && idx < S.ntok[e];
if (p.froute && p.cxb && !dry) {   // v412 CXB: x = bf16(p * gain) from the landed tiles
const float* pr = reinterpret_cast<const float*>(smem + ZST_OFF) + (NCW / 2) * (MAXT * ZST_LD) + warp * KPW + 16 * c;
const float* gr = reinterpret_cast<const float*>(smem + PART_OFF) + warp * KPW + 16 * c;
#pragma unroll
for (int jj = 0; jj < JPW; jj++)
#pragma unroll
for (int hh = 0; hh < 2; hh++) {
uint4 q = make_uint4(0u, 0u, 0u, 0u);
if (valid) {
const float4 a0 = *reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh), a1 = *reinterpret_cast<const float4*>(pr + jj * 64 + 8 * hh + 4);
const float4 g0 = *reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh), g1 = *reinterpret_cast<const float4*>(gr + jj * 64 + 8 * hh + 4);
q = make_uint4(bf2(a0.x * g0.x, a0.y * g0.y), bf2(a0.z * g0.z, a0.w * g0.w), bf2(a1.x * g1.x, a1.y * g1.y), bf2(a1.z * g1.z, a1.w * g1.w));
}
bq[jj][hh] = q;
}
return;
}
if ((p.xbulk || p.froute) && !dry) {""")
rep("""mbar_wait(bars_s + TABB * 8, 0);
if (p.xbulk || p.froute) mbar_wait(bars_s + XLB * 8, 0);
n = 0;
}
const int uf = dry ? DRYU : getu(0);
load_bq(uf == UL_END ? DRYU : uf, dry || uf == UL_END);
""", """mbar_wait(bars_s + TABB * 8, 0);
if (p.froute && p.cxb) mbar_wait(bars_s + FRB * 8, 0);
else if (p.xbulk || p.froute) mbar_wait(bars_s + XLB * 8, 0);
n = 0;
}
const int uf = dry ? DRYU : getu(0);
load_bq(uf == UL_END ? DRYU : uf, dry || uf == UL_END);
if (k == 0 && p.froute && p.cxb) asm volatile("bar.sync 9, %0;" ::"n"(NCW * 32) : "memory");   // v412: gain tile read
""")
rep("""p.froute = (int)((grid >> 51) & 0x1) && x.size(0) == 1;
""", """p.froute = (int)((grid >> 51) & 0x1) && x.size(0) == 1;
p.dryr = (int)((grid >> 52) & 0x1);
p.cxb = (int)((grid >> 53) & 0x1);
""")
full = full[:a] + src + full[b:]


def rep2(old, new, cnt=1):
    global full
    n = full.count(old)
    assert n == cnt, (n, old[:100])
    full = full.replace(old, new)


rep2("""(_M8XB << 50) | ((1 << 51) if fr else 0))""", """(_M8XB << 50) | ((1 << 51) if fr else 0) | (_M8DRYR << 52) | (_M8CXB << 53))""")
rep2("""_M8WARM = int(os.environ.get("MUSE_M8WARM", "1"))
""", """_M8WARM = int(os.environ.get("MUSE_M8WARM", "1"))
_M8DRYR = int(os.environ.get("MUSE_M8DRYR", "1"))   # v412: pre-wait dry routing pass (FR)
_M8CXB = int(os.environ.get("MUSE_M8CXB", "1"))   # v412: consumers build x from the landed p / gain tiles (FR)
""")
open(out_f, "w").write(full)
compile(full, out_f, "exec")
print("wrote", out_f, len(full.encode()))
