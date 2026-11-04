# sub_v586.py = sub_v585.py + SLIDE_DT: decode16/32 sliding (attn_kernel FX, 3 stages) with a DELAYED second prologue tile:
# the prologue gathers tile 0 only, prepares the query / key / value rows, then gathers tile 1 (FB == 2). Every CTA's first
# tile is requested before any CTA's second -> earlier first tiles; tile 1 still lands before tile 0's compute ends.
# attn_kernel's FB becomes int (0 off, 1 fair burst, 2 delayed); host bit 61 on the q_len-1 sliding path (unused there).
import re
s = open('/home/ubuntu/okc-work/muse_attention_decode/sub_v585.py').read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:80], s.count(a))
    s = s.replace(a, b)
rep('bool SP1 = false, bool FB = false>', 'bool SP1 = false, int FB = 0>')
rep('    if (FB && it == 0) cp_wait<0>(); else cp_wait<STAGES - 2>();', '    if (FB == 1 && it == 0) cp_wait<0>(); else cp_wait<STAGES - 2>();')
rep('    if (FB && it == 0) {   // the prologue gathered tile 0 only', '    if (FB == 1 && it == 0) {   // the prologue gathered tile 0 only')
rep('  csync();\n  if (has_new) patch_new();\n',
    '  if constexpr (FB == 2) {   // delayed second tile: every CTA\'s tile 0 is requested before any tile 1\n'
    '    for (int tl = 1; tl < STAGES - 1; tl++) { issue_gather(tl, false); cp_commit(); }\n'
    '  }\n'
    '  csync();\n  if (has_new) patch_new();\n')
for C in (8, 7):
    old = (f'kern = ((pt_prefetch >> 50) & 1) ? (((pt_prefetch >> 62) & 1) ? attn_kernel<1, 3, true, false, false, false, false, {C}, 1, false, false, true, true> : attn_kernel<1, 3, true, false, false, false, false, {C}, 1, false, false, true>) : (((pt_prefetch >> 62) & 1) ? attn_kernel<1, 3, true, false, false, false, false, {C}, 1, false, false, false, true> : attn_kernel<1, 3, true, false, false, false, false, {C}, 1>);')
    new = (f'kern = ((pt_prefetch >> 50) & 1) ? (((pt_prefetch >> 62) & 1) ? attn_kernel<1, 3, true, false, false, false, false, {C}, 1, false, false, true, true> : (((pt_prefetch >> 61) & 1) ? attn_kernel<1, 3, true, false, false, false, false, {C}, 1, false, false, true, 2> : attn_kernel<1, 3, true, false, false, false, false, {C}, 1, false, false, true>)) : (((pt_prefetch >> 62) & 1) ? attn_kernel<1, 3, true, false, false, false, false, {C}, 1, false, false, false, true> : attn_kernel<1, 3, true, false, false, false, false, {C}, 1>);')
    rep(old, new)
rep('SLIDE_FB_BATCHES = (16, 32)\n', 'SLIDE_FB_BATCHES = (16, 32)\nSLIDE_DT = False         # decode16/32 sliding FX 3-stage (C 8 / C 7, L1_SPEC): delayed second prologue tile (bit 61)\nSLIDE_DT_BATCHES = (16, 32)\n')
rep('                  | ((1 << 62) if (SLIDE_FB and length == 1 and cfg["window"] and batch in SLIDE_FB_BATCHES) else 0)\n',
    '                  | ((1 << 62) if (SLIDE_FB and length == 1 and cfg["window"] and batch in SLIDE_FB_BATCHES) else 0)\n'
    '                  | ((1 << 61) if (SLIDE_DT and length == 1 and cfg["window"] and batch in SLIDE_DT_BATCHES) else 0)\n')
m = re.findall(r'load_inline\("(muse_attn_[^"]+)"', s)
assert len(set(m)) == 1, m
s = s.replace(f'"{m[0]}"', '"muse_attn_v586"')
open('/home/ubuntu/okc-work/muse_attention_decode/sub_v586.py', 'w').write(s)
print("wrote sub_v586.py", len(s))
