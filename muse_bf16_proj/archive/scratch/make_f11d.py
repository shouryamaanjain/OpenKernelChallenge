# F11D host side (rd code bits 21 + 28): deferred escape correction records for 11-bit units (scratch/f11/f11.py
# compress11_full / plan_rd11d): per-warp blocks [8 count bytes (row pair g, g + 8)][8 pad][u32 records h | k << 1 |
# e7 << 14 | sign << 21 | low << 22]. <base generator> + this.   usage (as GEN): GEN=make_f11d.py F11D_BASE=<base> ...
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('F11D_BASE', 'make_rqzc8.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()
f = open(root + 'scratch/f11/f11.py').read()
i = f.index('def compress11_full(')
j = f.index('def rd11_stream_rec(')
fns = f[i:j]
k = s.index('\ndef plan_rd11(')
s = s[:k] + '\n\n' + fns.rstrip() + '\n' + s[k:]
old = '''                      sh_ = bool((ch[5] >> 30) & 1)   # F11S: shifted exponent pairing
                      ck_ = name + ("_c11s" if sh_ else "_c11")
                      if ck_ not in st:
                          st[ck_] = compress11(w, shift=sh_)'''
assert s.count(old) == 1, 'F11 prepare not found'
s = s.replace(old, '''                      sh_ = bool((ch[5] >> 30) & 1)   # F11S: shifted exponent pairing
                      dd_ = bool((ch[5] >> 28) & 1)   # F11D: deferred correction records
                      ck_ = name + ("_c11s" if sh_ else "_c11") + ("f" if dd_ else "")
                      if ck_ not in st:
                          st[ck_] = compress11_full(w) if dd_ else compress11(w, shift=sh_)''')
old2 = '''                      blk_, rs_ = plan_rd11(S, KB, WK_, CS_, WR_, c11_)'''
assert s.count(old2) == 1
s = s.replace(old2, '''                      blk_, rs_ = plan_rd11d(S, KB, WK_, CS_, WR_, c11_) if dd_ else plan_rd11(S, KB, WK_, CS_, WR_, c11_)''')
open(root + out, 'w').write(s)
print("f11d: F11D deferred-correction records")
