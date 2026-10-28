# r8 RI (records inline, OB bit 5 = 32, with VE): <base generator> + r8 candidates whose VE records ride inline after
# each warp's units ([S8][NW][KU 1536 + 64]), loaded from the same DRAM span as the units (src/r8.cu).
# usage (as GEN): GEN=make_r8ri.py python3 scratch/make_from_cands.py vNN cands.txt   (env R8RI_BASE: base generator)
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('R8RI_BASE', 'make_wqg.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:90], s.count(old))
    s = s.replace(old, new)


rep('''        ext.r8_run(st[layer + "_r8u" + ("_s" if sliced else "")], x, out, st["plans"][(layer + ("_s" if sliced else ""), ch)],''',
    '''        ext.r8_run(st[layer + (f"_r8ri{ch[1]}" if (ch[2] >> 5) & 1 else "_r8u") + ("_s" if sliced else "")], x, out, st["plans"][(layer + ("_s" if sliced else ""), ch)],''')
rep('''                          if (ch[2] >> 3) & 1:   # VE records
                              st["plans"][key] = plan_r8_ve(c8["S8"], c8["KH"], ch[1], c8["rows"], c8["cols"], c8["hb"], c8["lb"]).to(dev)''',
    '''                          if (ch[2] >> 3) & 1:   # VE records
                              st["plans"][key] = plan_r8_ve(c8["S8"], c8["KH"], ch[1], c8["rows"], c8["cols"], c8["hb"], c8["lb"]).to(dev)
                              if (ch[2] >> 5) & 1 and name + f"_r8ri{ch[1]}" + sfx not in st:   # RI: [S8][NW][KU 1536 + 64]
                                  u8_ = st[name + "_r8u" + sfx].view(c8["S8"], ch[1], -1)
                                  r8r_ = st["plans"][key].contiguous().view(torch.uint8).view(c8["S8"], ch[1], 64).to(u8_.device)
                                  st[name + f"_r8ri{ch[1]}" + sfx] = torch.cat([u8_, r8r_], dim=2).contiguous()''')
open(root + out, 'w').write(s)
print("r8ri: r8 inline-record candidates (OB bit 5)")
