# p364: attn8g3: the consumers issue their prologue row copies BEFORE the length / scale loads (a warp's cp.async issue
# waits for its outstanding LDGs: the rows went out ~0.75 us late).
import sys, re
src_path, dst_path, mod = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(src_path).read()
a = src.index('template <bool FULL, bool V1S = false, bool V1F = false>   // full attention / sliding windows compiled apart')
b = src.index('// ================================================================ lean verify1 sliding')
k = src[a:b]
def cut(start, end):
    global k
    i = k.index(start); j = k.index(end, i) + len(end)
    blk = k[i:j]; k = k[:i] + k[j:]
    return blk
rows = cut('  if (tid < 384) {   // the consumers load the prologue rows (the gatherer\'s copy groups hold only its own loads)\n',
           '      cp_async16f(smem_u32(gs + ri * 128 + c * 16), p.qkv + (tok0 + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (hkv * 8 + i) * 64 + c * 8);\n    }\n    cp_commit();\n  }\n')
anchor = '  const int s = __ldg(p.seq_lens + b);\n'
assert k.count(anchor) == 1
k = k.replace(anchor, rows + anchor)
src = src[:a] + k + src[b:]
m = re.search(r'load_inline\("([^"]+)"', src)
src = src.replace(m.group(0), f'load_inline("{mod}"')
open(dst_path, 'w').write(src)
print("ok")
