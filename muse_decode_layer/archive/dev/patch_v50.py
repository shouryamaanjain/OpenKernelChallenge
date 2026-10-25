"""sub_v50 = sub_v46 (v30 MoE merged) + parallel module compilation in prepare() (from v48). T > 32 stays on cuBLAS:
the stream-K wgemm at 128/256-token tiles reached only 165-400 TFLOP/s (o-proj T=256: 26 us vs cuBLAS 9 us)."""
import re
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v46.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v50.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


rep("""def prepare(weights):
    ext = _load()
    _attn_mod()
    dev = weights["qkv_gate"].device
""", """def _build_start():
    import threading
    errs = []

    def run(f):
        try:
            f()
        except BaseException as e:  # re-raised on the main thread
            errs.append(e)
    ths = [threading.Thread(target=run, args=(f,)) for f in (_load, _attn_mod, _moe_mod)]
    for t in ths:
        t.start()
    return ths, errs


def _build_join(ths, errs):
    for t in ths:
        t.join()
    if errs:
        raise errs[0]


def prepare(weights):
    # the three CUDA modules compile in parallel threads (nvcc runs as subprocesses) while the weights are repacked
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    ths, errs = _build_start()
    dev = weights["qkv_gate"].device
""")
rep("""    st["a2"], st["b2"] = _residual_coefficients(weights["ffn_residual_gate"])
    _moe_mod()
""", """    st["a2"], st["b2"] = _residual_coefficients(weights["ffn_residual_gate"])
""")
rep("""    st["post_w"] = (1.0 + weights["post_expert_norm"].float()).to(torch.bfloat16).contiguous()
    torch.cuda.synchronize()
    return st
""", """    st["post_w"] = (1.0 + weights["post_expert_norm"].float()).to(torch.bfloat16).contiguous()
    _build_join(ths, errs)
    torch.cuda.synchronize()
    return st
""")
for a, b in (('"muse_layer_v46"', '"muse_layer_v50"'), ('"muse_layer_v46_attn"', '"muse_layer_v50_attn"'),
             ('"muse_layer_v46_moe"', '"muse_layer_v50_moe"')):
    rep(a, b)
open(OUT, "w").write(s)
print("wrote", OUT)
