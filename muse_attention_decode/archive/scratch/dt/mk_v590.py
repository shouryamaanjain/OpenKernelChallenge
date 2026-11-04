# sub_v590.py = sub_v627.py + HS_DT: decode-full hidden-sort instances (C = 2, non-TCM; SP1 on / off) with the delayed second
# prologue tile (FB == 2); host bit 62 on the q_len-1 FULL path (unused there: bit 62 is SLIDE_FB / G3_SMALL on sliding paths only).
import re
s = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v627.py').read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:100], s.count(a))
    s = s.replace(a, b)
rep('(C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2, 0, false, false, true> : attn_kernel<1, 3, false, false, true, false, false, 0, 0, false, false, true>)',
    '(C == 2 ? (((pt_prefetch >> 62) & 1) ? attn_kernel<1, 3, false, false, true, false, false, 2, 0, false, false, true, 2> : attn_kernel<1, 3, false, false, true, false, false, 2, 0, false, false, true>) : attn_kernel<1, 3, false, false, true, false, false, 0, 0, false, false, true>)')
rep('(C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2> : attn_kernel<1, 3, false, false, true>)',
    '(C == 2 ? (((pt_prefetch >> 62) & 1) ? attn_kernel<1, 3, false, false, true, false, false, 2, 0, false, false, false, 2> : attn_kernel<1, 3, false, false, true, false, false, 2>) : attn_kernel<1, 3, false, false, true>)')
rep('SLIDE_DT_BATCHES = (16, 32)\n', 'SLIDE_DT_BATCHES = (16, 32)\nHS_DT = False            # decode-full hidden-sort instances (C 2): delayed second prologue tile (bit 62 on the q_len-1 full path)\n')
rep('                  | ((1 << 61) if (SLIDE_DT and length == 1 and cfg["window"] and batch in SLIDE_DT_BATCHES) else 0)\n',
    '                  | ((1 << 61) if (SLIDE_DT and length == 1 and cfg["window"] and batch in SLIDE_DT_BATCHES) else 0)\n'
    '                  | ((1 << 62) if (HS_DT and length == 1 and not cfg["window"]) else 0)\n')
m = re.findall(r'load_inline\("(muse_attn_[^"]+)"', s)
assert len(set(m)) == 1, m
s = s.replace(f'"{m[0]}"', '"muse_attn_v590"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v590.py', 'w').write(s)
print("wrote sub_v590.py", len(s))
