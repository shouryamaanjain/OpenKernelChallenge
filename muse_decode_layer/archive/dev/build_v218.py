"""v218 = v252 (v209 + fork B's moe8 start-up) with the T >= 16 MoE rebased from moe v128 onto v134 (= v128 + WMAX_NV:
builds that compile only the W token variants a batch size can meet; bitwise-identical outputs) and per-T builds
(knob _MOEBK, default 1): T <= 16 -> -DWMAX_NV=16, T <= 32 -> -DWMAX_NV=32, else the full kernel. Smaller kernels
start faster after the L2 flush (cold instruction fetch; the moe session measured ~1.5 us at d1 for the A-only build).
usage: python build_v218.py out.py [tag]"""
import re, subprocess, sys
D = "/home/ubuntu/okc-work/muse_decode_layer/"
OUT = sys.argv[1]
TAG = sys.argv[2] if len(sys.argv) > 2 else "v218"
subprocess.run([sys.executable, D + "dev/rebase_moe2.py", "/home/ubuntu/okc-work/muse_moe_w4a16/sub_v128.py",
                "/home/ubuntu/okc-work/muse_moe_w4a16/sub_v134.py", D + "sub_v252.py", OUT, TAG], check=True, stdout=subprocess.DEVNULL)
s = open(OUT).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


m = re.search(r'\ndef _moe_mod\(\):\n    global _moe\n    if _moe is None:\n        os.environ\["TORCH_CUDA_ARCH_LIST"\] = "9.0a"\n'
              r'        _moe = load_inline\("muse_layer_(\w+?)_moe", cpp_sources=MOE_CPP, cuda_sources=MOE_SRC, functions=\["moe_forward"\],\n'
              r'                           extra_cuda_cflags=(\[.*?\]) \+ (\[.*?\]), verbose=False\)\n    return _moe\n', s)
assert m, "moe_mod"
new = ('\ndef _moe_bk(T):\n    """smallest MoE build covering T tokens (moe v134 buckets): 16 / 32 compile only W16 / W32 units, 0 = full"""\n'
       '    return (16 if T <= 16 else 32 if T <= 32 else 0) if _MOEBK else 0\n\n\n'
       '_moe_builds = {}\n\n\n'
       'def _moe_mod(b=0):\n'
       '    if b not in _moe_builds:\n'
       '        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"\n'
       f'        _moe_builds[b] = load_inline("muse_layer_{m.group(1)}_moe" + (f"_b{{b}}" if b else ""), cpp_sources=MOE_CPP, cuda_sources=MOE_SRC, functions=["moe_forward"],\n'
       f'                                     extra_cuda_cflags={m.group(2)} + {m.group(3)} + ([f"-DWMAX_NV={{b}}"] if b else []), verbose=False)\n'
       '    return _moe_builds[b]\n')
s = s[:m.start()] + new + s[m.end():]
# build threads: all three buckets in parallel
rep("ths = [threading.Thread(target=run, args=(f,)) for f in (_load, _attn_mod, _moe_mod, _proj_mod)",
    "ths = [threading.Thread(target=run, args=(f,)) for f in (_load, _attn_mod, _moe_mod, (lambda: _moe_mod(16)), (lambda: _moe_mod(32)), _proj_mod)")
# call sites
n0 = s.count("_moe_mod().moe_forward(")
assert n0 >= 2, n0
s = s.replace("_moe_mod().moe_forward(", "_moe_mod(_moe_bk(T)).moe_forward(")
# knob
rep('_MOEDQ1 = int(os.environ.get("MUSE_MOEDQ1", "2"))',
    '_MOEBK = int(os.environ.get("MUSE_MOEBK", "1"))   # per-T MoE builds (moe v134 WMAX_NV buckets): T <= 16 / <= 32 / full\n'
    '_MOEDQ1 = int(os.environ.get("MUSE_MOEDQ1", "2"))')
open(OUT, "w").write(s)
print("wrote", OUT, len(s), "call sites", n0)
