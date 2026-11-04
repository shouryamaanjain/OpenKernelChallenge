# sub_v588.py = sub_v586.py + 4-stage (STAGES = 4) FX sliding DT instances (C8 / C7, L1_SPEC): bit 61 also selects FB == 2 on the
# default-ring path, so SLIDE_DT with SLIDE_ST3 = () gives "4 stages + delayed tiles 1..2".
import re
s = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v586.py').read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:90], s.count(a))
    s = s.replace(a, b)
for C in (8, 7):
    old = (f'if (l1st == STAGES && window != 0 && tcm && !(pt_prefetch & 4194304) && fx1 && C == {C}) kern = ((pt_prefetch >> 50) & 1) ? attn_kernel<1, STAGES, true, false, false, false, false, {C}, 1, false, false, true> : attn_kernel<1, STAGES, true, false, false, false, false, {C}, 1>;')
    new = (f'if (l1st == STAGES && window != 0 && tcm && !(pt_prefetch & 4194304) && fx1 && C == {C}) kern = ((pt_prefetch >> 50) & 1) ? (((pt_prefetch >> 61) & 1) ? attn_kernel<1, STAGES, true, false, false, false, false, {C}, 1, false, false, true, 2> : attn_kernel<1, STAGES, true, false, false, false, false, {C}, 1, false, false, true>) : attn_kernel<1, STAGES, true, false, false, false, false, {C}, 1>;')
    rep(old, new)
m = re.findall(r'load_inline\("(muse_attn_[^"]+)"', s)
assert len(set(m)) == 1, m
s = s.replace(f'"{m[0]}"', '"muse_attn_v588"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v588.py', 'w').write(s)
print("wrote sub_v588.py", len(s))
