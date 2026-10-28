# wq chunked W (WG): <base generator> + wq tuple field 12 = GS: 2^GS consecutive k-blocks of a CTA per W bulk copy and
# ring slot (WS counts chunks). Many small 6 KB TMA copies stream slower on the H200 than 24-48 KB ones (probe43b /
# probe47), and the wq W stream at m=32 runs at ~3.8 TB/s. Needs SO (stream order) and no RI; every K rank's k-block
# count must divide by 2^GS. Kernel side: src/wq_body.cu (DPX + 1280 GS, abl_dp bits 33-34); WQ_LIST entries carry
# DPX + 1280 GS (make_from_cands.py / make_sweep.py add it from field 12).
# usage (as GEN): GEN=make_wqg.py python3 scratch/make_from_cands.py vNN cands.txt   (env WQG_BASE: base generator)
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('WQG_BASE', 'agent_router3/make_rtx.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:90], s.count(old))
    s = s.replace(old, new)


rep('''        wsrc_ = st[f"{layer}_wqri_{ch[2]}_{ch[3]}_{ch[7]}"] if ri else st[f"{layer}_wqu{ch[2]}" + (f"_so{ch[3]}" if so else "")]''',
    '''        gs = ch[12] if len(ch) > 12 else 0
        wsrc_ = st[f"{layer}_wqri_{ch[2]}_{ch[3]}_{ch[7]}"] if ri else st[f"{layer}_wqu{ch[2]}" + (f"_so{ch[3]}" if so else "") + (f"_g{gs}" if gs else "")]''')
rep('''| ((ch[9] if len(ch) > 9 else 0) << 28) | (ri << 32))''',
    '''| ((ch[9] if len(ch) > 9 else 0) << 28) | (ri << 32) | (gs << 33))''')
rep('''                      assert not (ch[7] > 1 and (ch[4] % ch[7] or ch[5] % ch[7])), "wq: ring % KQ"''',
    '''                      _gw = 1 << (ch[12] if len(ch) > 12 else 0)
                      assert not (ch[7] > 1 and ((ch[4] * _gw) % ch[7] or ch[5] % ch[7])), "wq: ring % KQ"
                      assert _gw == 1 or (len(ch) > 8 and ch[8] and not (len(ch) > 11 and ch[11])), "wq chunked W: SO, no RI"''')
rep('''                              st[f"{name}_wqu{ch[2]}_so{ch[3]}"] = wq_stream(st[f"{name}_wqu{ch[2]}"], KB, ch[3])''',
    '''                              st[f"{name}_wqu{ch[2]}_so{ch[3]}"] = wq_stream(st[f"{name}_wqu{ch[2]}"], KB, ch[3])
                          if _gw > 1 and f"{name}_wqu{ch[2]}_so{ch[3]}_g{ch[12]}" not in st:
                              # chunked stream order [KBm / GW][G][GW][WB]: a CTA's GW consecutive k-blocks contiguous
                              so_ = st[f"{name}_wqu{ch[2]}_so{ch[3]}"]
                              assert all((((r_k + 1) * KB) // ch[3] - (r_k * KB) // ch[3]) % _gw == 0 for r_k in range(ch[3])), "wq chunked W: KBc % GW"
                              st[f"{name}_wqu{ch[2]}_so{ch[3]}_g{ch[12]}"] = so_.view(so_.shape[0] // _gw, _gw, so_.shape[1], so_.shape[2]).permute(0, 2, 1, 3).contiguous()''')
open(root + out, 'w').write(s)
print("wqg: wq chunked-W candidates (tuple field 12)")
