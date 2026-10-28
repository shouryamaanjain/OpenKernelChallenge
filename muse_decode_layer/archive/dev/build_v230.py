"""v230 = v228 + verify full attention (q_len 8, no window) with more than 32 requests on attn8q: the generic
attn8 / attn8w path's split picks one-CTA clusters there (B 33-42, >= 65) and needs 240.5 KB of shared memory (> 227 KB),
so the launch failed silently (wrong outputs, graph capture invalidated) on nearby shapes like verify 33 full.
Also: every attention launch's return code is checked (TORCH_CHECK). usage: python build_v230.py sub_v228.py sub_v230.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
old = "if (L == 8 and not window and B in _A_SPLITPROD_BATCHES) else 0)"
assert s.count(old) == 1
s = s.replace(old, "if (L == 8 and not window and (B in _A_SPLITPROD_BATCHES or B > 32)) else 0)")
m = re.search(r'^ATTN_SRC\s*=\s*r?"""', s, re.M)
j = s.index('"""', m.end())
a = s[m.end():j]
n0 = a.count("cudaLaunchKernelEx(&cfg, ")
a = re.sub(r'cudaLaunchKernelEx\(&cfg, (\w+(?:<[^>]*>)?), p, \(int\)chunk\);',
           lambda mm: f'{{ const cudaError_t e_ = cudaLaunchKernelEx(&cfg, {mm.group(1)}, p, (int)chunk); TORCH_CHECK(e_ == cudaSuccess, "attention launch: ", cudaGetErrorString(e_)); }}', a)
assert a.count('"attention launch: "') == n0 == 6, (n0, a.count('"attention launch: "'))
s = s[:m.end()] + a + s[j:]
s = re.sub(r'"muse_layer_v228', '"muse_layer_v230', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
