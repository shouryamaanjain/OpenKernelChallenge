# p370b: attn_kernel D1F (decode1 full): the first tiles' page-table entries (fixed chunk, no length needed) are requested
# before the length / scale LDGs (a warp's cp.async issue waits for its outstanding LDGs). Rows unchanged.
import sys, re
src_path, dst_path, mod = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(src_path).read()
a = src.index('__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {')
b = src.index('__global__', a + 100)
k = src[a:b]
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
k = k.replace(anchor, early_ent + anchor)
old = '  } else for (int tl = 0; tl < (D1S ? 2 : 2 * STAGES - 1); tl++) issue_idx(tl);\n  cp_commit();\n'
assert k.count(old) == 1
k = k.replace(old, '  } else if (!D1F) for (int tl = 0; tl < (D1S ? 2 : 2 * STAGES - 1); tl++) issue_idx(tl);\n  if (!D1F) cp_commit();\n')
src = src[:a] + k + src[b:]
m = re.search(r'load_inline\("([^"]+)"', src)
src = src.replace(m.group(0), f'load_inline("{mod}"')
open(dst_path, 'w').write(src)
print("ok")
