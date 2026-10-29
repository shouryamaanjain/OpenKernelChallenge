# wqx GX (src/wqx_gx.cu, built by scratch/gx/make_gx_src.py): K split S >= 3 on plain-launched CTAs with a global
# reduce-scatter epilogue. Host: even K-rank splits (each rank an even k-block count >= 4), per-(layer, S) staging
# [RT][S][16][2][128][4] FP32 + sync (G ticks + 2 G flags, int32), zeroed once. <base generator, usually make_wqx.py>.
# usage (as GEN): GEN=make_wqxg.py WQXG_BASE=make_wqx.py WQX_SRC=src/wqx_gx.cu ...
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('WQXG_BASE', 'make_wqx.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()
def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:80], s.count(old))
    s = s.replace(old, new)
rep('ch[4], kbs_, st["wqx_dumf"], st["wqx_dumi"])', 'ch[4], kbs_, *(st[f"{layer}_wqxg{ch[3]}"] if ch[3] >= 3 else (st["wqx_dumf"], st["wqx_dumi"])))')
rep('                          starts_ = wqg_starts(KB, ch[3], 2, 0)',
    '''                          if ch[3] >= 3:   # GX: even k-block counts per rank (the last ranks take the remainder)
                              h2_ = KB // 2
                              cnt_ = [2 * (((r + 1) * h2_) // ch[3] - (r * h2_) // ch[3]) for r in range(ch[3])]
                              starts_ = [0]
                              for c_x in cnt_: starts_.append(starts_[-1] + c_x)
                              assert starts_[-1] == KB and min(cnt_) >= 4
                              if f"{name}_wqxg{ch[3]}" not in st:
                                  rt_ = w.shape[0] // 128
                                  st[f"{name}_wqxg{ch[3]}"] = (torch.zeros(rt_ * ch[3] * 16384, dtype=torch.float32, device=dev),
                                                               torch.zeros(3 * rt_ * ch[3], dtype=torch.int32, device=dev))
                          else:
                              starts_ = wqg_starts(KB, ch[3], 2, 0)''')
open(root + out, 'w').write(s)
print("wqxg: GX staging + even K splits")
