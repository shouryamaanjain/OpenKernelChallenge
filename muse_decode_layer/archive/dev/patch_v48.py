"""sub_v48 = sub_v47 with the three CUDA modules compiled in parallel threads during prepare() (ninja/nvcc run as
subprocesses, so the GIL is not held) while the weight repacks run on the main thread: prepare limit is 300 s."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v47.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v48.py"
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
    os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    ths, errs = _build_start()
    dev = weights["qkv_gate"].device
""")
rep("""    st["a2"], st["b2"] = _residual_coefficients(weights["ffn_residual_gate"])
    _moe_mod()
""", """    st["a2"], st["b2"] = _residual_coefficients(weights["ffn_residual_gate"])
""")
for a, b in (('"muse_layer_v47"', '"muse_layer_v48"'), ('"muse_layer_v47_attn"', '"muse_layer_v48_attn"'),
             ('"muse_layer_v47_moe"', '"muse_layer_v48_moe"')):
    rep(a, b)
open(OUT, "w").write(s)
print("wrote", OUT)
