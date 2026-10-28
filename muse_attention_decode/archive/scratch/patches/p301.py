# page-table row prefetch into L2 for verify1 sliding too (q_len 8, one request): the window's entries then come from L2
# once the length lands (decode1 sliding already does this). Port of v281's host flag.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
old = '(1 if (cfg["window"] and batch * ngrp <= 2 and length == 1) else 0)'
assert s.count(old) == 1
s = s.replace(old, '(1 if (cfg["window"] and batch * ngrp <= 2 and (length == 1 or batch == 1)) else 0)')
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
