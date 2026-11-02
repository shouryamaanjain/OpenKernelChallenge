"""Timing-only ablation build (WRONG RESULTS when _SKIP != 0): sub_v375r.py + knob _SKIP that drops individual
launches from kernel_fn; h / s1 / ids / wts become persistent buffers so a dropped producer leaves its consumer
valid-looking (stale) data from the previous replay. Bits: 1 bnd #1, 2 moeprep, 4 final boundary, 8 unpooler,
16 attention, 32 o-proj, 64 qkv, 128 pooler, 256 MoE (moe8 / sibling / XMOE).
usage: python dev/build_abl.py SRC OUT"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rep("def kernel_fn(data, st):\n    ext = _load()\n",
    "_SKIP = 0\n_ABUF = {}\n\n\ndef _abuf(name, shape, dtype, dev):\n"
    "    k = (name, dev)\n    if k not in _ABUF:\n        _ABUF[k] = torch.zeros(1 << 20, dtype=dtype, device=dev)\n"
    "    n = 1\n    for d_ in shape:\n        n *= d_\n    return _ABUF[k][:n].view(*shape)\n\n\n"
    "def kernel_fn(data, st):\n    ext = _load()\n")
rep("    s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)\n    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)\n",
    "    s1 = _abuf('s1', (T, HIDDEN), torch.float32, dev)\n    h = _abuf('h', (T, HIDDEN), torch.bfloat16, dev)\n")
rep("    ids = torch.empty((T, TOP_K), device=dev, dtype=torch.int32)\n    wts = torch.empty((T, TOP_K), device=dev, dtype=torch.float32)\n",
    "    ids = _abuf('ids', (T, TOP_K), torch.int32, dev)\n    wts = _abuf('wts', (T, TOP_K), torch.float32, dev)\n")
# bnd #1 (small T)
rep("    if T <= GEMV_MAX_T:\n        ext.bnd4(a, a, 0, data[\"stream\"],",
    "    if _SKIP & 1:\n        pass\n    elif T <= GEMV_MAX_T:\n        ext.bnd4(a, a, 0, data[\"stream\"],")
# moeprep (moe8 / sibling path, T <= GEMV_MAX_T)
rep("        elif True:\n          ext.moeprep(p, D_EXPERT, logits,",
    "        elif True:\n          if not (_SKIP & 2): ext.moeprep(p, D_EXPERT, logits,")
# final boundary
rep("    if T <= 8 and ucz:\n        ext.bnd4z(", "    if _SKIP & 4:\n        pass\n    elif T <= 8 and ucz:\n        ext.bnd4z(")
# unpooler
rep("    if T <= 8 and ucz:\n        ext.wgemmz(", "    if _SKIP & 8:\n        pass\n    elif T <= 8 and ucz:\n        ext.wgemmz(")
# attention: wrap the three launch branches
rep("    if _A7 and L == 1 and (_A7 & (1 if window else 2))", "    if _SKIP & 16:\n        pass\n    elif _A7 and L == 1 and (_A7 & (1 if window else 2))")
# o-proj (small T)
rep("    if T <= GEMV_MAX_T:\n        og_ = _OGRID", "    if _SKIP & 32:\n        pass\n    elif T <= GEMV_MAX_T:\n        og_ = _OGRID")
# pooler (small T)
rep("    if T <= GEMV_MAX_T:\n        ext.wgemmc(*st[\"pr_c\"], h, p, logits,", "    if _SKIP & 128:\n        pass\n    elif T <= GEMV_MAX_T:\n        ext.wgemmc(*st[\"pr_c\"], h, p, logits,")
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s))
