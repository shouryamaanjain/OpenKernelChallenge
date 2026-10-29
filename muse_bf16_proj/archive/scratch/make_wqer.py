# wq ER (early W slot release, DPX + 10240) / MP (4 issuing producer lanes, DPX + 20480) / MMS (mma.sync, DPX + 40960): tuple fields 13 / 14 / 15 -> wq_run
# abl_dp bits 35 / 36. <base generator> + this.
# usage (as GEN): GEN=make_wqer.py WQER_BASE=<base> ...
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('WQER_BASE', 'make_rqzc8.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()
old = '| (ri << 32) | (gs << 33))'
assert s.count(old) == 1, 'wq dispatch abl_dp not found'
s = s.replace(old, '| (ri << 32) | (gs << 33) | ((ch[13] if len(ch) > 13 else 0) << 35) | ((ch[14] if len(ch) > 14 else 0) << 36) | ((ch[15] if len(ch) > 15 else 0) << 37))')
# DPX flags of tuple field 6: the host decodes WC / MC / AL from bits 25-27 and PP / LA / NB from bits 29-31 (bit 28 is
# XPF), so pack each flag at its own bit (the old (ch[6] // 20) << 25 put PP / LA / NB one bit low)
old6 = "((ch[6] // 20) << 25)"
assert s.count(old6) == 1, s.count(old6)
s = s.replace(old6, "(((ch[6] // 20) & 1) << 25) | (((ch[6] // 40) & 1) << 26) | (((ch[6] // 80) & 1) << 27) | "
                    "(((ch[6] // 160) & 1) << 29) | (((ch[6] // 320) & 1) << 30) | (((ch[6] // 640) & 1) << 31)")
open(root + out, 'w').write(s)
print("wqer: wq early-release field 13")
