# v89 generator: v88 (scratch/agent_router2/make_rq.py on make_v86.py: router rq kernels) + rd VEI host side (code
# bit 33: each warp's 16 VE record words right after its unit 0 in the stream, see src/rd.cu code_opt; bit 34 VEG).
# usage (as GEN): GEN=make_v89.py python3 scratch/make_from_cands.py vNN cands.txt
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
env = dict(os.environ, RQ_BASE=os.environ.get('RQ_BASE', 'make_v86.py'))
subprocess.run(['python3', root + 'scratch/agent_router2/make_rq.py', out, cands], check=True, cwd=root, env=env)
s = open(root + out).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, old[:90]
    s = s.replace(old, new)


rep('''                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 23) & 1 and not (ch[5] >> 27) & 1:   # VE records
                          st["plans"][key] = plan_rd_ve(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_).to(dev)''',
    '''                      if ch[0] == "rd" and len(ch) > 5 and (ch[5] >> 23) & 1 and not (ch[5] >> 27) & 1:   # VE records
                          st["plans"][key] = plan_rd_ve(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_).to(dev)
                          if (ch[5] >> 33) & 1 and uk + "_vei" not in st:   # VEI stream: [G][unit 0 + 64 record bytes], units 1..
                              u_ = st[uk]
                              rec_ = st["plans"][key].contiguous().view(torch.uint8).view(u_.shape[1], 64).to(u_.device)
                              st[uk + "_vei"] = torch.cat([torch.cat([u_[0], rec_], dim=1).flatten(), u_[1:].flatten()]).contiguous()''')
rep('''        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''',
    '''        if (d9 >> 33) & 1:   # VEI: inline record words (rs = 64 bytes per warp in base bits 8+)
            ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "") + "_vei"], x, out, esc, KB, base | (64 << 8), ch[1], ch[2], ch[3], ch[4], 1, d9)
            return
        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{wr}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)''')
open(root + out, 'w').write(s)
print("v89: rd VEI (inline VE records) host side")
