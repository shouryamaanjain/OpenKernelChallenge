"""M8BR: moe8's W2 consumers hand their per-batch z partials (64 contiguous floats per route row in zst) to the TMA engine
with cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 (lanes 0 / 16: even / odd routes) instead of 16 lanes x
red.global.add.v4 per route, keeping the consumer warps free of LSU/MIO global ops during the weight stream. zst reuse is
guarded by cp.async.bulk.wait_group.read 0 (before the next stage_z and before exit); stage_z writes are made visible to
the async proxy by fence.proxy.async.shared::cta. Only the pw path (production M8_FIXED + M8_PWC) is patched.
Knobs: _M8BR (grid bit 58), _M8NR (grid bit 59: TIMING-ONLY bound, skips the z reductions = wrong results).
usage: python3 dev/patch_m8br.py IN OUT
M8BR2 variant (this file = dev/patch_m8br2.py): the bulk path only for the CTA's LAST unit (getu(kk + 1) == UL_END), where no
weight TMA is queued ahead of it; earlier units keep red.add.v4. Knob _M8BR (grid bit 58); no NR switch."""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep("""int ecap;
""", """int ecap;
int bred;
""")
rep("""p.fastr = (int)((grid >> 56) & 0x1);
""", """p.fastr = (int)((grid >> 56) & 0x1);
p.bred = (int)((grid >> 58) & 0x1);
""")
rep("""__device__ __forceinline__ void stage_z(float* zst, const float (&acc)[4][4], int g, int c, int nt) {""",
    """__device__ __forceinline__ void bulk_red_f32(float* gdst, const float* ssrc, uint32_t bytes) {
asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
:: "l"(gdst), "r"((uint32_t)__cvta_generic_to_shared(ssrc)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void stage_z(float* zst, const float (&acc)[4][4], int g, int c, int nt) {""")
old = """__syncwarp();
stage_z(zst, acc, g, c, nt);
__syncwarp();
if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);
const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
#pragma unroll
for (int i = 0; i < MAXT / 2; i++) {
const int idx = lane + 32 * i;
if (idx < 16 * nt) {
const float4 v = *reinterpret_cast<const float4*>(zst + (idx >> 4) * ZST_LD + 4 * (idx & 15));
if (!dry) red_add_v4(zt[i] + rb, v);
}
}"""
new = """if (p.bred && (lane & 15) == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
__syncwarp();
stage_z(zst, acc, g, c, nt);
if (p.bred) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
__syncwarp();
if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);
const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
if (p.bred && lastu) {
if ((lane & 15) == 0 && !dry) {
#pragma unroll
for (int i = 0; i < MAXT / 2; i++) {
const int t = (lane + 32 * i) >> 4;
if (t < nt) bulk_red_f32(zt[i] + rb, zst + t * ZST_LD, 256);
}
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
} else {
#pragma unroll
for (int i = 0; i < MAXT / 2; i++) {
const int idx = lane + 32 * i;
if (idx < 16 * nt) {
const float4 v = *reinterpret_cast<const float4*>(zst + (idx >> 4) * ZST_LD + 4 * (idx & 15));
if (!dry) red_add_v4(zt[i] + rb, v);
}
}
}"""
assert s.count(old) == 1, s.count(old)
print("W2 block at line", s[:s.index(old)].count("\n") + 1)
i = s.index(old)
s = s[:i] + new + s[i + len(old):]
rep("""M8T(59);
}
__syncwarp();
cluster_sync();""", """M8T(59);
if (p.bred && (lane & 15) == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
__syncwarp();
cluster_sync();""")
rep("""if (!dry) mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);
if (!dry) M8T(4 + 2 * kk);""", """if (!dry) mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);
if (!dry) M8T(4 + 2 * kk);
const bool lastu = !dry && getu(kk + 1) == UL_END;""")
rep("""constexpr int ZST_OFF = XS_OFF + XS_BYTES;""", """constexpr int ZST_OFF = XS_OFF + XS_BYTES;
static_assert(ZST_OFF % 16 == 0 && (ZST_LD * 4) % 16 == 0, "M8BR: 16-byte aligned zst rows");""")
rep("""(_M8FASTR << 56)""", """(_M8FASTR << 56) | (_M8BR << 58)""")
rep("""_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))""", """_M8BR = int(os.environ.get("MUSE_M8BR", "0"))   # moe8 W2: z partials via cp.reduce.async.bulk (TMA engine) instead of red.v4
_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))""")
s = s.replace('load_inline("muse_layer_v384_m8"', 'load_inline("muse_layer_v384b2_m8"')
compile(s, out, "exec")
open(out, "w").write(s)
print("wrote", out, len(s.encode()))
