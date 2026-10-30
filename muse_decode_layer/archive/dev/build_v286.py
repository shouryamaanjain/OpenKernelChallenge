# v286 = v285 + router-first on few CTAs: with rsig the pooler's router units go to the first RCTAS (32) CTAs only
# (16 units each: ~8-way split-K per router row block instead of ~33-way), the pooler units are split so that every
# CTA streams the same total; v285's all-CTA router-first made the router logits' red.adds collide (T = 32: pooler +2 us).
# + knob _ERS_MAXT (default 32).
# usage: python build_v286.py sub_v285.py sub_v286.py
import re, sys
SRC, DST = sys.argv[1:3]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:200])
    s = s.replace(old, new)


rep('''    const int UP = (rsig ? N0 / 128 : RB) * KC, UR = U - UP;
    const int r0 = (int)((long)UR * blockIdx.x / gridDim.x), r1 = (int)((long)UR * (blockIdx.x + 1) / gridDim.x);
    const int u0 = (int)((long)UP * blockIdx.x / gridDim.x), u1 = (int)((long)UP * (blockIdx.x + 1) / gridDim.x);''',
    '''    const int UP = (rsig ? N0 / 128 : RB) * KC, UR = U - UP;
#ifndef RCTAS
#define RCTAS 32
#endif
    // v286: the router units on the first RCTAS CTAs only (few-way split-K), the pooler units balanced around them
    const int G_ = gridDim.x, b_ = blockIdx.x, NRC = UR > 0 ? min(RCTAS, G_) : 1;
    const int r0 = b_ < NRC ? (int)((long)UR * b_ / NRC) : UR, r1 = b_ < NRC ? (int)((long)UR * (b_ + 1) / NRC) : UR;
    auto pstart = [&](int b) -> int { return (int)((long)U * b / G_ - (long)UR * min(b, NRC) / NRC); };
    const int u0 = pstart(b_), u1 = pstart(b_ + 1);''')
rep('''        ers = bool(_ERS and 1 < T and not (_MOE8 and T <= _MOE8_MAXT) and T > _RIKMAX)   # v285: the sibling MoE path''',
    '''        ers = bool(_ERS and 1 < T <= _ERS_MAXT and not (_MOE8 and T <= _MOE8_MAXT) and T > _RIKMAX)   # v285: the sibling MoE path''')
rep('''_ERS = int(os.environ.get("MUSE_ERS", "1"))''', '''_ERS_MAXT = int(os.environ.get("MUSE_ERS_MAXT", "32"))   # v286: ERS for 1 < T <= this
_ERS = int(os.environ.get("MUSE_ERS", "1"))''')
s = re.sub(r'"muse_layer_v285(_attn|_px|_m8|_moe)?"', lambda mo: f'"muse_layer_v286{mo.group(1) or ""}"', s)
s = s.replace('load_inline("muse_layer_v285_moe"', 'load_inline("muse_layer_v286_moe"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
