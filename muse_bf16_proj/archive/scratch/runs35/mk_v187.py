#!/usr/bin/env python3
"""v187 = v186 + OFK candidates for the o shapes (m = 1 / 8 / 16 / 32): full-K 64-row CTAs on BF16 128x64 tiles, plain
BF16 stores (scratch/oproj/ofk.cu; separate module muse_proj_ofk_v187). The tuner keeps the incumbents unless OFK wins by
TUNE_MARGIN. usage: mk_v187.py BASE OUT"""
import sys
base, out = sys.argv[1], sys.argv[2]
s = open(base).read()
def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100]); return t.replace(a, b)
ofk_src = open("/home/ubuntu/okc-work/muse_bf16_proj/scratch/runs35/ofk_bf.cu").read()
LOADER = '''

OFK_SRC = r"""''' + ofk_src + '''"""
OFK_CPP = "void ofk_run(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, int64_t pcap);\\n"
_ofk = None


def _ofk_ext():
    """OFK: the o projection on full-K 64-row CTAs (no split-K; scratch/oproj/ofk.cu)."""
    global _ofk
    if _ofk is None:
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        _ofk = load_inline("muse_proj_ofk_v187", cpp_sources=OFK_CPP, cuda_sources=OFK_SRC, functions=["ofk_run"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    return _ofk


def _pack_tiles_o(w):
    """BF16 [N, K] -> 128-row x 64-k tiles, 16-byte chunks XOR-swizzled by row % 8 (wgmma 128B swizzle), tile-major."""
    N, K = w.shape
    t = w.reshape(N // 128, 128, K // 64, 8, 8)
    row = torch.arange(128, device=w.device)
    chunk = torch.arange(8, device=w.device)
    phys = chunk[None, :] ^ (row[:, None] % 8)
    idx = phys[None, :, None, :, None].expand(N // 128, 128, K // 64, 8, 8)
    o = torch.empty_like(t)
    o.scatter_(3, idx, t)
    return o.permute(0, 2, 1, 3, 4).contiguous()

'''
i = s.index("\ndef _get_ext():")
s = s[:i] + LOADER + s[i:]
s = rep1(s, '''                  if ch[0] == "ogq":
                      if name + "_ogpk" not in st:''', '''                  if ch[0] == "ofk":
                      if name + "_ot" not in st:
                          st[name + "_ot"] = _pack_tiles_o(w.contiguous())
                      continue
                  if ch[0] == "ogq":
                      if name + "_ogpk" not in st:''')
s = rep1(s, '''    if ch[0] == "ol":
        ext.ol_run(st[layer], x, out, ch[1])
        return''', '''    if ch[0] == "ol":
        ext.ol_run(st[layer], x, out, ch[1])
        return
    if ch[0] == "ofk":   # ("ofk", PCAP): full-K 64-row CTAs, K = 1024 (o), m <= 32
        _ofk_ext().ofk_run(st[layer + "_ot"], x, out, ch[1])
        return''')
s = rep1(s, '''    _get_ext()
    # autotune: check every candidate''', '''    _get_ext()
    _ofk_ext()
    # autotune: check every candidate''')
for b in (1, 8, 16, 32):
    k0 = s.index("    ('o', %d): [" % b)
    k1 = s.index("],\n", k0)
    s = s[:k1] + ", ('ofk', 0)" + s[k1:]
s = rep1(s, 'load_inline("muse_proj_v182_v186", ', 'load_inline("muse_proj_v182_v187", ')
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()))
