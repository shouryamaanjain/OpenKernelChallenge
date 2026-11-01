# v118s = v118 with the VS escape loop's x pick written as a 3-level select tree on literal indices: the old
# "for q: bx = (q == 2 s + kh) ? b[i][q] : bx" made nvcc put the x fragments b[][] in local memory (VS builds had
# 16-64 B stack frames / spills: the whole main loop paid for it). usage: python3 mk_sub_v118s.py <in> <out> <module>
import re, sys
inp, outp, mod = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(inp).read()
old = '''          uint32_t bx = 0u;
#pragma unroll
          for (int q = 0; q < 8; q++) bx = (q == 2 * s_ + kh) ? b[i][q] : bx;
'''
new = '''          // x pick by a select tree on literal indices (a runtime-indexed pick sent b[][] to local memory)
          const uint32_t t0_ = kh ? b[i][1] : b[i][0], t1_ = kh ? b[i][3] : b[i][2];
          const uint32_t t2_ = kh ? b[i][5] : b[i][4], t3_ = kh ? b[i][7] : b[i][6];
          const uint32_t u0_ = (s_ & 1) ? t1_ : t0_, u1_ = (s_ & 1) ? t3_ : t2_;
          const uint32_t bx = (s_ & 2) ? u1_ : u0_;
'''
assert s.count(old) == 1
s = s.replace(old, new)
s, n = re.subn(r'load_inline\("muse_proj_(\w+)"', f'load_inline("muse_proj_{mod}"', s, count=1)
assert n == 1
open(outp, 'w').write(s)
print(len(s))
