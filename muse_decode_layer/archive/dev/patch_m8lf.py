"""M8LF: at T = 1 (moe8 FR path) W_RED issues its 8 logits loads BEFORE the 16 KB p TMA (today: p TMA first, logits queue
behind it). Knob _M8LF (grid word bit 57, default 0). usage: python3 dev/patch_m8lf.py IN OUT"""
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
int lfirst;
""")
rep("""p.fastr = (int)((grid >> 56) & 0x1);
""", """p.fastr = (int)((grid >> 56) & 0x1);
p.lfirst = (int)((grid >> 57) & 0x1);
""")
rep("""if (lane == 0 && !rdry) tma_load_ef(smem_u32(frp), p.pp, HD * 4, bars_s + FRB * 8, l2_evict_normal());
float lg[8], sc[8];
#pragma unroll
for (int k = 0; k < 8; k++) lg[k] = __ldcg(p.lg + k * 32 + lane);
""", """if (lane == 0 && !rdry && !p.lfirst) tma_load_ef(smem_u32(frp), p.pp, HD * 4, bars_s + FRB * 8, l2_evict_normal());
float lg[8], sc[8];
#pragma unroll
for (int k = 0; k < 8; k++) lg[k] = __ldcg(p.lg + k * 32 + lane);
if (lane == 0 && !rdry && p.lfirst) tma_load_ef(smem_u32(frp), p.pp, HD * 4, bars_s + FRB * 8, l2_evict_normal());
""")
rep("""(_M8FASTR << 56)""", """(_M8FASTR << 56) | (_M8LF << 57)""")
rep("""_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))""", """_M8LF = int(os.environ.get("MUSE_M8LF", "0"))   # moe8 FR: logits loads before the p TMA
_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))""")
compile(s, out, "exec")
open(out, "w").write(s)
print("wrote", out, len(s.encode()))
