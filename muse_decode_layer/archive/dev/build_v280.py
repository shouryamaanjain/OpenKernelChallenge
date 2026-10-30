# v280 = v274 + moeS (dev/moes/gen.py): the layer's own MoE kernel for 8 < T <= _MOES_MAXT (knob _MOES, default 1).
# Decoupled schedule: dynamic unit claims over a cost-sorted list, W2 units deferred until their expert's W13 is done,
# weights streamed through a TMA ring at the DRAM rate, B tiles (packed K-permuted token rows) per stage, red-free
# combine kernel. Weight layout [expert][unit16][granule][m-tile][1152] (mw1s / mw2s, from the sibling's mw1 / mw2).
# usage: python build_v280.py sub_v274.py sub_v280.py
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "moes"))
from gen import source as moes_source, CPP as MOES_CPP_STR

SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:200])
    s = s.replace(old, new)


msrc = moes_source()
assert "'''" not in msrc
block = '''
# ---------------------------------------------------------------- moeS (v280): the layer's own T > 8 MoE kernel
MOES_SRC = r\'\'\'''' + msrc + '''\'\'\'
MOES_CPP = """''' + MOES_CPP_STR.strip() + '''"""
_MOES = int(os.environ.get("MUSE_MOES", "1"))   # v280: moeS for 8 < T <= _MOES_MAXT (0: the moe session's kernel)
_MOES_MAXT = int(os.environ.get("MUSE_MOES_MAXT", "256"))
_MOES_FLAGS = [f for f in os.environ.get("MUSE_MOES_FLAGS", "").split() if f]
_MOES_GRID = 132
_moes_build = None


def _moes_mod():
    global _moes_build
    if _moes_build is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _moes_build = load_inline("muse_layer_v282_moes" + "".join("_" + f[2:].replace("=", "").lower() for f in _MOES_FLAGS),
                                  cpp_sources=MOES_CPP, cuda_sources=MOES_SRC, functions=["moes_maps", "moes_forward", "moes_trace", "moes_reset"],
                                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + _MOES_FLAGS, verbose=False)
    return _moes_build


def _moes_prepare(st, mw1, mw2, dev):
    """weights in the moeS unit layout + the kernel's persistent buffers (zero at rest) + tensor maps"""
    st["mw1s"] = mw1.view(LOCAL_EXPERTS, 32, 16, 32, 1152).permute(0, 1, 3, 2, 4).contiguous()
    st["mw2s"] = mw2.view(LOCAL_EXPERTS, 16, 16, 32, 1152).permute(0, 1, 3, 2, 4).contiguous()
    st["ms_xp"] = torch.zeros((2560, D_EXPERT), dtype=torch.bfloat16, device=dev)
    st["ms_h1"] = torch.zeros((2560, D_EXPERT), dtype=torch.bfloat16, device=dev)
    st["ms_z"] = torch.zeros((2560, D_EXPERT), dtype=torch.bfloat16, device=dev)
    st["ms_ss"] = torch.zeros((2560,), dtype=torch.float32, device=dev)
    st["ms_sched"] = torch.zeros((12288,), dtype=torch.int32, device=dev)
    st["ms_ctrl"] = torch.zeros((512,), dtype=torch.int32, device=dev)
    st["ms_tmaps"] = torch.zeros((22 * 128,), dtype=torch.uint8, device=dev)
    _moes_mod().moes_maps(st["ms_tmaps"], st["mw1s"], st["mw2s"], st["ms_xp"], st["ms_h1"])
    _moes_mod().moes_reset(st["ms_ctrl"], _MOES_GRID)


def _moes_run(st, data, pn, ids, wts, moe):
    _moes_mod().moes_forward(pn, ids, wts, data["local_start"], st["mw1s"], st["mw2s"], st["mgs1"], st["mgs2"], st["post_w32"],
                             st["ms_xp"], st["ms_h1"], st["ms_z"], st["ms_ss"], st["ms_sched"], st["ms_ctrl"], st["ms_tmaps"], moe,
                             _MOES_GRID, 1)


'''
anchor = "def _moe8_mod(fixed=False):"
assert s.count(anchor) == 1
s = s.replace(anchor, block + anchor)

# prepare: the moeS state after the sibling layout is built
rep('''    st["mw1"], st["mw2"] = mw1, mw2
    st["mgs1"] = (weights["w13_gs"][:LOCAL_EXPERTS].float() * 128.0).contiguous()''',
    '''    st["mw1"], st["mw2"] = mw1, mw2
    if _MOES:
        _moes_prepare(st, mw1, mw2, dev)
    st["mgs1"] = (weights["w13_gs"][:LOCAL_EXPERTS].float() * 128.0).contiguous()''')

# kernel_fn: every moe_forward call of the moe session's kernel gets the moeS alternative for 8 < T <= _MOES_MAXT
pat = re.compile(r"^( +)(_moe_mod\(_moe_bk\(T\)\)\.moe_forward\(pn, ids, wts, data\[\"local_start\"\].*?_NOZERO\[0\]\))\n", re.S | re.M)
n = 0
def sub(m):
    global n
    n += 1
    ind = m.group(1)
    call = m.group(2)
    inner = "\n".join((("    " + ln) if ln.strip() else ln) for ln in call.split("\n"))
    return (f"{ind}if _MOES and 8 < T <= _MOES_MAXT:\n{ind}    _moes_run(st, data, pn, ids, wts, moe)\n{ind}else:\n{ind}    " + inner.lstrip() + "\n")
s = pat.sub(sub, s)
assert n == 3, n
s = s.replace('"muse_layer_v274"', '"muse_layer_v282"').replace('"muse_layer_v274_attn"', '"muse_layer_v282_attn"')
s = s.replace('"muse_layer_v274_px"', '"muse_layer_v282_px"').replace('"muse_layer_v274_m8"', '"muse_layer_v282_m8"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
