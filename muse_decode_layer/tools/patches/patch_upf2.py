"""UPF2 = v402's unpooler L2 warming, re-timed (v402 died because its loads were issued at the PDL wait, ahead of W_RED's
routing loads on every SM). At T = 1 (moe8 FR path + z-mode unpooler), moe8's NCW consumer warps load their CTA's 1/G
share of unpooler_t (8 MiB = the whole T = 1 unpooler) into L2 with an evict_last policy, one 4-byte load per 32-byte
sector, 4 independent loads per thread per round. Timing knob _UPF:
  1 = after W_RED has ISSUED its p TMA + logits loads (named barrier 12: W_RED bar.arrive after the logits loads,
      consumers bar.sync) -> the warming queues behind the routing loads and fills the idle-DRAM routing window;
  2 = after the p TMA has LANDED (FRB).
_UPF_KB = KB of unpooler_t to warm (default 8192 = all). The z-mode unpooler then reads U from L2; its drain warp demotes
its U tiles back to evict_normal (applypriority, data untouched; prew bit 22 in z mode) so no evict_last line carries
over into the next replay (plain-normal lines behave like any other kernel's lines).
usage: python3 dev/patch_upf2.py IN OUT [MAIN_MODULE_NAME] [M8_MODULE_NAME]"""
import sys

src, out = sys.argv[1], sys.argv[2]
main_name = sys.argv[3] if len(sys.argv) > 3 else "muse_layer_v384u62"
m8_name = sys.argv[4] if len(sys.argv) > 4 else "muse_layer_v384u_m8"
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


# 1. moe8 params
rep("""int ecap;
""", """int ecap;
const unsigned char* upf;
long long upf_total;
int upf_mode;
""")
# 2. W_RED: signal after the p TMA + logits loads are issued (mode 1)
rep("""for (int k = 0; k < 8; k++) lg[k] = __ldcg(p.lg + k * 32 + lane);
""", """for (int k = 0; k < 8; k++) lg[k] = __ldcg(p.lg + k * 32 + lane);
if (p.upf && !(p.upf_mode & 1) && !rdry) asm volatile("bar.arrive 12, %0;" ::"n"((NCW + 1) * 32) : "memory");
""")
# 3. consumers: warm U during the routing window
rep("""asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.rflag && p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
mbar_wait(bars_s + TABB * 8, 0);""", """asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.rflag && p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (p.upf) {
if (p.upf_mode & 1) mbar_wait(bars_s + FRB * 8, 0);
else asm volatile("bar.sync 12, %0;" ::"n"((NCW + 1) * 32) : "memory");
uint64_t upol;
asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(upol));
const long long uch = ((p.upf_total + gridDim.x - 1) / gridDim.x + 31) & ~31LL, ua0 = (long long)blockIdx.x * uch;
const long long ua1 = ua0 + uch < p.upf_total ? ua0 + uch : p.upf_total;
constexpr long long UST = (long long)NCW * 32 * 32;
for (long long o = ua0 + (long long)threadIdx.x * 32; o < ua1; o += 4 * UST) {
const unsigned char* a0 = p.upf + o;
const unsigned char* a1 = p.upf + (o + UST < ua1 ? o + UST : o);
const unsigned char* a2 = p.upf + (o + 2 * UST < ua1 ? o + 2 * UST : o);
const unsigned char* a3 = p.upf + (o + 3 * UST < ua1 ? o + 3 * UST : o);
unsigned d0, d1, d2, d3;
asm volatile("ld.global.L2::cache_hint.b32 %0, [%4], %8;\\n\\tld.global.L2::cache_hint.b32 %1, [%5], %8;\\n\\t"
"ld.global.L2::cache_hint.b32 %2, [%6], %8;\\n\\tld.global.L2::cache_hint.b32 %3, [%7], %8;"
: "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "l"(a0), "l"(a1), "l"(a2), "l"(a3), "l"(upol) : "memory");
}
}
mbar_wait(bars_s + TABB * 8, 0);""")
# 4. moe8 host
rep("""torch::Tensor gain, torch::Tensor wts, torch::Tensor amask) {
m8::Params p = {};""", """torch::Tensor gain, torch::Tensor wts, torch::Tensor amask, torch::Tensor upf, int64_t upfm) {
m8::Params p = {};""")
rep("""p.fastr = (int)((grid >> 56) & 0x1);
""", """p.fastr = (int)((grid >> 56) & 0x1);
if (upf.numel() > 0 && p.froute) { p.upf = (const unsigned char*)upf.data_ptr(); p.upf_total = (long long)upf.numel() * upf.element_size(); p.upf_mode = (int)upfm; }
""")
rep("""torch::Tensor gain, torch::Tensor wts, torch::Tensor amask);
void moe8c_run(""", """torch::Tensor gain, torch::Tensor wts, torch::Tensor amask, torch::Tensor upf, int64_t upfm);
void moe8c_run(""")
# 5. z-mode unpooler: demote its U tiles to evict_normal after the drain (z mode: prew bit 22)
rep("""if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1 - (((cdr & 1) && !zm) ? 1 : 0), out0, out1, T, N0, N1, lane, cm);
return;""", """if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1 - (((cdr & 1) && !zm) ? 1 : 0), out0, out1, T, N0, N1, lane, cm);
if constexpr (zm) {
if ((prew >> 22) & 1)
for (int i = 0; i < nu; i++)
for (int l = lane; l < ABYTES / 128; l += 32) asm volatile("applypriority.global.L2::evict_normal [%0], 128;" :: "l"(wpk + (size_t)(u0 + i) * ABYTES + l * 128) : "memory");
}
return;""")
rep("""const int pr = (int)(prew & 0xff) | (zk << 24);""", """const int pr = (int)(prew & 0xff) | (zk << 24) | (int)(prew & (1 << 22));""")
# 6. python: knobs, the moe8_run call, the z-mode unpooler flag
rep("""_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))""", """_UPF = int(os.environ.get("MUSE_UPF", "0"))   # UPF2: T = 1 unpooler -> L2 (evict_last) during moe8's routing (1: after W_RED issued its loads, 2: after p landed)
_UPF_KB = int(os.environ.get("MUSE_UPF_KB", "8192"))
_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))""")
rep("""                        st["g_preexp"] if fr else _NOZERO[0], wts, st["m8am"])""",
    """                        st["g_preexp"] if fr else _NOZERO[0], wts, st["m8am"], _upf_t(st, T, ucz, fr), 1 if _UPF == 2 else 0)""")
rep("""nf, _PREW | (_UZK << 24)""", """nf, _PREW | (_UZK << 24) | ((1 << 22) if (_UPF and fr) else 0)""")
rep("""def kernel_fn(data, st):""", """def _upf_t(st, T, ucz, fr):
    if not (_UPF and T == 1 and ucz and fr):
        return _NOZERO[0]
    u = st["unpooler_t"].view(-1).view(torch.uint8)
    return u[:min(u.numel(), _UPF_KB * 1024)]

def kernel_fn(data, st):""")
# 7. unique module names (shared torch-extension cache)
import re
m = re.search(r'load_inline\("(muse_layer_v384[a-z0-9]*)", cpp_sources=CPP_SRC', s)
assert m, "main module"
rep('load_inline("%s", cpp_sources=CPP_SRC' % m.group(1), 'load_inline("%s", cpp_sources=CPP_SRC' % main_name)
rep('load_inline("muse_layer_v384_m8"', 'load_inline("%s"' % m8_name)
compile(s, out, "exec")
open(out, "w").write(s)
print("wrote", out, len(s.encode()), "bytes; main", m.group(1), "->", main_name)
