# wqx S = 4 (pooler m=128: 128-row tiles x K/4, cluster pairs + LL global exchange between pairs): real staging / sync
# buffers per layer (stg: RT x 4 x 2 x 2 x 4096 FP32, sync: 3 G int32, zeroed once; epoch 0 never matches) instead of the
# S = 2 dummies. <base generator, usually make_wqx.py> + this.   usage (as GEN): GEN=make_wqx4.py WQX4_BASE=<base> ...
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('WQX4_BASE', 'make_wqx.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()
old = 'ch[4], kbs_, st["wqx_dumf"], st["wqx_dumi"])'
assert s.count(old) == 1, 'wqx dispatch (stg / sync) not found'
s = s.replace(old, 'ch[4], kbs_, *(st[layer + "_wqx4"] if ch[3] == 4 else (st["wqx_dumf"], st["wqx_dumi"])))')
old2 = '''                          if "wqx_dumf" not in st:   # stg / sync are used only by S = 4'''
assert s.count(old2) == 1
s = s.replace(old2, '''                          if ch[3] == 4 and name + "_wqx4" not in st:   # S = 4: LL staging + per-CTA ticks / flags
                              rt_ = w.shape[0] // 128
                              st[name + "_wqx4"] = (torch.zeros(rt_ * 4 * 2 * 2 * 4096, dtype=torch.float32, device=dev),
                                                    torch.zeros(3 * rt_ * 4, dtype=torch.int32, device=dev))
                          if "wqx_dumf" not in st:   # stg / sync are used only by S = 4''')
open(root + out, 'w').write(s)
print("wqx4: S = 4 staging buffers")
