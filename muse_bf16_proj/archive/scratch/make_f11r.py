# F11R streams (rd code bit 29 with F11): each warp's escape-record block sits right after its unit 0, so the records
# arrive with unit 0 instead of as a separate read served late behind the weight burst. Stream = [G][1408 + rs] (step 0:
# unit 0 + record block), then [KU - 1][G][1408]. <base generator> + this host layout.
# usage (as GEN): GEN=make_f11r.py F11R_BASE=<base> ...
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('F11R_BASE', 'make_rqzc8.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()
old_d = 'ext.rd_run(st[f"{layer}_rdu11{sx}_{ch[3]}_{ch[4]}_{wr}"], x, out, blk,'
assert s.count(old_d) == 1, 'F11 dispatch not found'
s = s.replace(old_d, 'ext.rd_run(st[f"{layer}_rdu11{sx}_{ch[3]}_{ch[4]}_{wr}" + ("_r" if (d9 >> 29) & 1 else "")], x, out, blk,')
old_p = '''                      blk_, rs_ = plan_rd11(S, KB, WK_, CS_, WR_, c11_)
                      st["plans"][key] = (blk_.to(dev), rs_)'''
assert s.count(old_p) == 1, 'F11 prepare not found'
s = s.replace(old_p, '''                      blk_, rs_ = plan_rd11(S, KB, WK_, CS_, WR_, c11_)
                      st["plans"][key] = (blk_.to(dev), rs_)
                      if (ch[5] >> 29) & 1 and uk + "_r" not in st:   # F11R: record blocks inline after unit 0
                          u_ = st[uk]
                          st[uk + "_r"] = torch.cat([torch.cat([u_[0], blk_.to(u_.device)], dim=1).flatten(), u_[1:].flatten()]).contiguous()''')
open(root + out, 'w').write(s)
print("f11r: F11R inline record streams")
