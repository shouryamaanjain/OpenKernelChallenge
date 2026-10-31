# p370: attn_kernel (q_len 1): the prologue row copies (and, for decode1 full, the first tiles' page-table entries, which
# need no length) are issued BEFORE the length / scale LDGs: a warp's cp.async issue waits for its outstanding LDGs, so
# they went out only once the length had landed (~0.5-0.8 us).
import sys, re
src_path, dst_path, mod = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(src_path).read()
a = src.index('__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {')
b = src.index('__global__', a + 100)
k = src[a:b]
def cut(start, end):
    global k
    i = k.index(start); j = k.index(end, i) + len(end)
    blk = k[i:j]; k = k[:i] + k[j:]
    return blk
rows = cut('  {   // q_len 1: the group\'s 16 query rows are 2 KB contiguous (one 16-byte chunk per thread), its new key\n',
           '      cp_async16f(smem_u32(gs + k * 16), grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);\n  }\n  cp_commit();\n')
rows = rows.replace('  {   // q_len 1: the group', '  if (!HS || tid < NTHR) {   // q_len 1: the group', 1)
early_ent = '''  if constexpr (D1F) {   // decode1 full: the first tiles' page-table entries (fixed chunk, no length needed)
    const int p0e = q * chunk, nte = (chunk + TILE - 1) / TILE;
    const int* ptabe = p.page_table + (size_t)b * p.max_pages;
    #pragma unroll 1
    for (int tl = 0; tl < 2 * STAGES - 1; tl++)
      if (tl < nte && tid < TILE) {
        const int pos = p0e + tl * TILE + tid;
        const bool ok = pos < p.max_pages;
        cp_async4(smem_u32(idxr + (tl % (2 * STAGES)) * TILE + 4 * (tid & 15) + (tid >> 4)), ptabe + (ok ? pos : 0), ok ? 4 : 0);
      }
    cp_commit();
  }
'''
anchor = '  const int s = __ldg(p.seq_lens + b);\n'
assert k.count(anchor) == 1
k = k.replace(anchor, '  // ---- 0. copies before the length / scale LDGs (a warp\'s cp.async issue waits for its outstanding LDGs)\n' + rows + early_ent + anchor)
old = '  } else for (int tl = 0; tl < (D1S ? 2 : 2 * STAGES - 1); tl++) issue_idx(tl);\n  cp_commit();\n'
assert k.count(old) == 1
k = k.replace(old, '  } else if (!D1F) for (int tl = 0; tl < (D1S ? 2 : 2 * STAGES - 1); tl++) issue_idx(tl);\n  if (!D1F) cp_commit();\n')
src = src[:a] + k + src[b:]
m = re.search(r'load_inline\("([^"]+)"', src)
src = src.replace(m.group(0), f'load_inline("{mod}"')
open(dst_path, 'w').write(src)
print("ok")
