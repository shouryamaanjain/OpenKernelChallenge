# v90 generator: v89 (make_v89.py: router rq + rd VEI host side) + wq inline escape records (RI): wq tuple field 11 = 1
# puts each CTA's record block right after its k-block-0 tile in the stream-order W (needs SO, field 8); the kernel
# reads it from there (Params.ri, flag word bit 32). See src/wq_body.cu Params.ri.
# usage (as GEN): GEN=make_v90.py python3 scratch/make_from_cands.py vNN cands.txt
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
subprocess.run(['python3', root + 'scratch/make_v89.py', out, cands], check=True, cwd=root)
s = open(root + out).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)


rep('''                          try:
                              st["plans"][key] = plan_wq(S, KB, ch[2], ch[3], r_, c_, h_, ch[7]).to(dev)
                          except AssertionError as e:   # too many escapes for a warp: the tuner skips it
                              print(f"[tune] {name} {ch} skipped: {e}", flush=True)''',
    '''                          try:
                              st["plans"][key] = plan_wq(S, KB, ch[2], ch[3], r_, c_, h_, ch[7]).to(dev)
                              if len(ch) > 11 and ch[11]:   # RI: [G][tile 0 + records], then k-blocks 1.. [KB - 1][G][WB]
                                  assert len(ch) > 8 and ch[8], "wq RI needs SO"
                                  so_ = st[f"{name}_wqu{ch[2]}_so{ch[3]}"]
                                  G_ = so_.shape[1]
                                  rec_ = st["plans"][key].contiguous().view(torch.uint8).view(G_, -1).to(so_.device)
                                  st[f"{name}_wqri_{ch[2]}_{ch[3]}_{ch[7]}"] = torch.cat(
                                      [torch.cat([so_[0], rec_], dim=1).flatten(), so_[1:].flatten()]).contiguous()
                          except AssertionError as e:   # too many escapes for a warp: the tuner skips it
                              print(f"[tune] {name} {ch} skipped: {e}", flush=True)''')
rep('''        so = ch[8] if len(ch) > 8 else 0
        ext.wq_run(st[f"{layer}_wqu{ch[2]}" + (f"_so{ch[3]}" if so else "")], x, out, st["plans"][(layer, ch)], st[layer + "_KB"],''',
    '''        so = ch[8] if len(ch) > 8 else 0
        ri = ch[11] if len(ch) > 11 else 0
        wsrc_ = st[f"{layer}_wqri_{ch[2]}_{ch[3]}_{ch[7]}"] if ri else st[f"{layer}_wqu{ch[2]}" + (f"_so{ch[3]}" if so else "")]
        ext.wq_run(wsrc_, x, out, st["plans"][(layer, ch)], st[layer + "_KB"],''')
rep('''((ch[6] // 20) << 25) | ((ch[9] if len(ch) > 9 else 0) << 28))''',
    '''((ch[6] // 20) << 25) | ((ch[9] if len(ch) > 9 else 0) << 28) | (ri << 32))''')
# rx inline records (tuple field 6 = 1): rd's units + rx's 16 record words per warp right after unit 0 (the VEI layout)
rep('''                          pr_ = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_)[:, :, 0]
                          assert bool((pr_[:, 16:] == -1).all()), "rd: more than 16 escape records in a warp"
                          st["plans"][key] = pr_[:, :16].contiguous().to(dev)   # RD_ER4 + RD_ESR=16: word0, 16 slots per warp''',
    '''                          pr_ = plan_rd(Sl, KB, WK_, CS_, r_, c_, h_, l_, WR_)[:, :, 0]
                          assert bool((pr_[:, 16:] == -1).all()), "rd: more than 16 escape records in a warp"
                          st["plans"][key] = pr_[:, :16].contiguous().to(dev)   # RD_ER4 + RD_ESR=16: word0, 16 slots per warp
                          if ch[0] == "rx" and len(ch) > 6 and ch[6] and uk + "_vei" not in st:   # rx inline records
                              u_ = st[uk]
                              rec_ = st["plans"][key].contiguous().view(torch.uint8).view(u_.shape[1], 64).to(u_.device)
                              st[uk + "_vei"] = torch.cat([torch.cat([u_[0], rec_], dim=1).flatten(), u_[1:].flatten()]).contiguous()''')
rep('''        ext.rx_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{ch[5]}" + ("_s" if sliced else "")], x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], ch[5])''',
    '''        rxi_ = len(ch) > 6 and ch[6]
        ext.rx_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}_{ch[5]}" + ("_s" if sliced else "") + ("_vei" if rxi_ else "")], x, out, esc, KB, base,
                   ch[1], ch[2], ch[3], ch[4], ch[5] | (256 if rxi_ else 0))''')
open(root + out, 'w').write(s)
print("v90: wq inline escape records (RI), rx inline records")
