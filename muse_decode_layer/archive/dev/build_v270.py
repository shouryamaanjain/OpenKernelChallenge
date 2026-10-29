# v270 = v269 + muse_bf16_proj's m = 128 dense GEMMs (their sub_v103 picks, H200-validated) for T == 128: qkv on dg_run
# ('dg', 128, 80, 4, 107), o-proj on og_run ('og', 128, 1, 1, 8, 1; weights pack_w_og = a lossless 128B-swizzle tile
# permutation). Own CUDA module (px: their dg / og sections, comments stripped). Knob _PX (bit 1: qkv, bit 2: o).
# usage: python build_v270.py layer.py proj_sub.py out.py
import re, sys

SRC, PROJ, DST = sys.argv[1:4]
s = open(SRC).read()
p = open(PROJ).read()
a = p.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
b = p.index('"""', a)
cu = p[a:b]
starts = [0] + [m.start() for m in re.finditer(r'^#include <cuda_bf16\.h>', cu, re.M)] + [len(cu)]


def sec_with(name):
    for i in range(len(starts) - 1):
        t = cu[starts[i]:starts[i + 1]]
        if re.search(r'^void ' + name + r'\(', t, re.M):
            return t
    raise SystemExit("no section for " + name)


def strip(t):
    return "\n".join(l for l in t.split("\n") if not l.strip().startswith("//"))


px = ('#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAStream.h>\n'
      'namespace at { namespace cuda { using c10::cuda::getCurrentCUDAStream; } }\n'
      '#define OG_LIST OGL(128, 1, 1, 8, 1, 0, 1, 1)\n'
      + strip(sec_with("dg_run")) + "\n" + strip(sec_with("og_run")))
mcpp = re.search(r'^CPP_SRC\s*=\s*r?"""(.*?)"""', p, re.M | re.S).group(1)
decl = [l for l in mcpp.split("\n") if l.startswith("void dg_run(") or l.startswith("void og_run(")]
assert len(decl) == 2, decl
i = p.index('def pack_w_og(w):')
j = p.index('\ndef ', i + 10)
pack = p[i:j].rstrip() + "\n"
assert '"""' not in px


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


# module source + loader, before the attention module's source
anchor = 'ATTN_SRC = r"""'
k = s.index(anchor)
s = s[:k] + ('# ---- muse_bf16_proj m = 128 dense GEMMs (their sub_v103: dg = qkv, og = o-proj), H200-validated picks\n'
             'PX_SRC = r"""\n' + px + '\n"""\n\nPX_CPP = """\n' + "\n".join(decl) + '\n"""\n\n_px = None\n\n\n'
             'def _px_mod():\n    global _px\n    if _px is None:\n        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"\n'
             '        _px = load_inline("muse_layer_v270_px", cpp_sources=PX_CPP, cuda_sources=PX_SRC, functions=["dg_run", "og_run"],\n'
             '                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)\n'
             '    return _px\n\n\n' + pack + '\n\n') + s[k:]
# prepare: og-packed o weights + the module (built in parallel with the others? compile on first use in prepare)
rep('''    _gpart(st, 1, dev)
    _lt_tune(st, dev)
    return st''', '''    _gpart(st, 1, dev)
    if _PX:   # v270: muse_bf16_proj's m = 128 GEMMs (compiled here, untimed)
        st["o_ogpk"] = pack_w_og(weights["o"].contiguous())
        st["nodbg"] = torch.zeros(0, dtype=torch.int64, device=dev)
        _px_mod()
    _lt_tune(st, dev)
    return st''')
rep('''        qkv_bf = _gemm(st, "qkv", data["attn_input"], torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16))''',
    '''        if T == 128 and (_PX & 1):   # v270: their dg (m = 128)
            qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
            _px_mod().dg_run(st["qkv"], data["attn_input"], qkv_bf, 128, 80, 4, 107, st["nodbg"])
        else:
            qkv_bf = _gemm(st, "qkv", data["attn_input"], torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16))''')
rep('''    else:
        a = _gemm(st, "o", og, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["o"]))''',
    '''    elif T == 128 and (_PX & 2) and _LT_ODT["o"] == torch.bfloat16:   # v270: their og (m = 128)
        a = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
        _px_mod().og_run(st["o_ogpk"], og, a, 128, 1, 1, 8, 1, st["nodbg"], 0, 1, 1)
    else:
        a = _gemm(st, "o", og, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["o"]))''')
rep('''_BF16OUT = 1   # T > 32: o-proj and unpooler outputs in BF16 (bnd5 reads them)''',
    '''_BF16OUT = 1   # T > 32: o-proj and unpooler outputs in BF16 (bnd5 reads them)
_PX = int(os.environ.get("MUSE_PX", "3"))   # v270: T == 128 qkv (bit 1) / o-proj (bit 2) on muse_bf16_proj's dg / og''')
s = re.sub(r'"muse_layer_v269', '"muse_layer_v270', s)
s = s.replace('_ATTN_NAME = "muse_layer_v269_attn"', '_ATTN_NAME = "muse_layer_v270_attn"')
open(DST, "w").write(s)
print("wrote", DST, len(s), "px", len(px))
