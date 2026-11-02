"""v402 = v397 + UPF (knob _UPF): at T = 1 (moe8 + z-mode unpooler) moe8's 16 consumer warps, right after their PDL wait
(the routing window: DRAM idle), load their CTA's 1/G share of the T <= 8 unpooler slice (first 8 MiB of unpooler_t) into
L2 with an evict_last policy (one 4-byte load per 32-byte sector; dev/l2/l2pf4.py: survives a 112 MB evict_first stream,
prefetch instructions do not). The z-mode unpooler then reads U from L2 instead of competing with moe8's last expert
stages for DRAM; its drain warp discards the CTA's U tiles at the end (clean lines, no write-back) so nothing carries
over into the next replay.
usage: python dev/build_v402.py sub_v397.py sub_v402.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


# moe8 params
s = rep(s, """int froute;
const int* rflag;
int ecap;
};""", """int froute;
const int* rflag;
int ecap;
const unsigned char* upf;
long long upf_total;
};""")
# moe8 consumers: U -> L2 (evict_last) during routing
s = rep(s, """asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.rflag && p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
mbar_wait(bars_s + TABB * 8, 0);""", """asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.rflag && p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (p.upf) {
uint64_t upol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(upol));
const long long uch = ((p.upf_total + gridDim.x - 1) / gridDim.x + 31) & ~31LL, ua0 = (long long)blockIdx.x * uch;
const long long ua1 = ua0 + uch < p.upf_total ? ua0 + uch : p.upf_total;
#pragma unroll
for (int r = 0; r < 4; r++) {
const long long o = ua0 + ((long long)r * (NCW * 32) + threadIdx.x) * 32;
unsigned dv;
if (o < ua1) asm volatile("ld.global.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(dv) : "l"(p.upf + o), "l"(upol));
}
}
mbar_wait(bars_s + TABB * 8, 0);""")
# moe8 host
s = rep(s, """torch::Tensor gain, torch::Tensor wts, torch::Tensor amask) {
m8::Params p = {};""", """torch::Tensor gain, torch::Tensor wts, torch::Tensor amask, torch::Tensor upf) {
m8::Params p = {};
if (upf.numel() > 0) { p.upf = (const unsigned char*)upf.data_ptr(); p.upf_total = (long long)upf.numel() * upf.element_size(); }""")
s = rep(s, """torch::Tensor gain, torch::Tensor wts, torch::Tensor amask);""", """torch::Tensor gain, torch::Tensor wts, torch::Tensor amask, torch::Tensor upf);""")
# z-mode unpooler: drop the CTA's U tiles from L2 after its drain (prew bit 30)
s = rep(s, """if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane, cm);
return;""", """if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane, cm);
if constexpr (zm) {
if ((prew >> 30) & 1)
for (int i = 0; i < nu; i++)
for (int l = lane; l < ABYTES / 128; l += 32) asm volatile("discard.global.L2 [%0], 128;" :: "l"(wpk + (size_t)(u0 + i) * ABYTES + l * 128) : "memory");
}
return;""")
s = rep(s, """const int pr = (int)(prew & 0xff);
wgemm_launch<8, 6, true>(""", """const int pr = (int)(prew & 0xff) | (int)(prew & (1 << 30));
wgemm_launch<8, 6, true>(""")
# python: knob + the four moe8_run calls + the z-mode unpooler flag
s = rep(s, """_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))""", """_UPF = int(os.environ.get("MUSE_UPF", "1"))   # v402: T = 1 unpooler slice -> L2 (evict_last) during moe8's routing
_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))""")
n0 = s.count('st["g_preexp"] if fr else _NOZERO[0], wts, st["m8am"])')
s = s.replace('st["g_preexp"] if fr else _NOZERO[0], wts, st["m8am"])', 'st["g_preexp"] if fr else _NOZERO[0], wts, st["m8am"], _upf_t(st, T, ucz))')
print("fr calls patched", n0)
old1 = """                        p, logits, st["router_bias"], st["g_preexp"], wts, st["m8am"])"""
assert s.count(old1) == 1
s = s.replace(old1, """                        p, logits, st["router_bias"], st["g_preexp"], wts, st["m8am"], _NOZERO[0])""")
old2 = """_NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts,
                            st["m8am"])"""
assert s.count(old2) == 2, s.count(old2)
s = s.replace(old2, """_NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts,
                            st["m8am"], _NOZERO[0])""")
import re
calls = [m.start() for m in re.finditer(r"m8\.moe8_run\(", s)]
print("moe8_run calls", len(calls))
s = rep(s, """    if T <= 8 and ucz:
        ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW,""",
        """    if T <= 8 and ucz:
        ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW | ((1 << 30) if _upf_t(st, T, ucz).numel() else 0),""")
s = rep(s, """def kernel_fn(data, st):""", """def _upf_t(st, T, ucz):
    return st["unpooler_t"].view(-1)[:1024 * 4096] if (_UPF and T == 1 and ucz) else _NOZERO[0]

def kernel_fn(data, st):""")
s = rep(s, 'load_inline("muse_layer_v384", cpp_sources=CPP_SRC', 'load_inline("muse_layer_v402", cpp_sources=CPP_SRC')
s = rep(s, 'load_inline("muse_layer_v384_m8"', 'load_inline("muse_layer_v402_m8"')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
