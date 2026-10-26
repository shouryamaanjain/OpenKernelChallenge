"""v153 = v152 + muse_attention_decode v157 (= their v156 submission + PQ: precise q_len-8 queries, fp8 hi + lo planes in
Q.K^T for attn8g / attn8w / attn8q; ~8x lower attention error, removes the routing-check risk) via build_attn_sib2.py,
built with -DPQ=1; their v156 cross-cluster merges add into zeroed accumulators (red.global.add.v4.f32) that the last
arriver re-zeroes, so gpart is a persistent zeroed buffer (st["gpart"], allocated in prepare()).
python build_v153.py [base] [out] [tag] [sibling]"""
import re, subprocess, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v152.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v153.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v153"
SIB = sys.argv[4] if len(sys.argv) > 4 else "/home/ubuntu/okc-work/muse_attention_decode/sub_v157.py"
subprocess.run([sys.executable, D + "dev/build_attn_sib2.py", SIB, SRC, OUT, TAG], check=True)
s = open(OUT).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:140])
    s = s.replace(old, new)


assert "#ifdef PQ" in s or "#if PQ" in s or "PQ" in s, "sibling without PQ"
rep(f'''        _attn = load_inline("muse_layer_{TAG}_attn", cpp_sources=ATTN_CPP, cuda_sources=ATTN_SRC, functions=["attn_run"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)''',
    f'''        _attn = load_inline("muse_layer_{TAG}_attn", cpp_sources=ATTN_CPP, cuda_sources=ATTN_SRC, functions=["attn_run"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DPQ=1"] if _A_PQ else []), verbose=False)''')
rep("\n_BND4_SMALL = True\n", "\n_A_PQ = True   # attention: precise q_len-8 queries (fp8 hi + lo planes)\n_BND4_SMALL = True\n")
rep("    gpart = torch.empty(max(1, B * Ka * L * 16 * 68 if Ka > 1 else 1), dtype=torch.float32, device=dev)\n",
    "    gpart = _gpart(st, max(1, B * Ka * L * 16 * 68 if Ka > 1 else 1), dev)\n")
rep("\ndef kernel_fn(data, st):\n", '''
def _gpart(st, n, dev):
    """the attention's cross-cluster merge accumulators: zero at rest (attention v156+: red.add into zeroed rows,
    re-zeroed by the last arriver); allocated in prepare(), grown only for unusually large shapes"""
    g = st.get("gpart")
    if g is None or g.numel() < n:
        g = torch.zeros(max(n, 8 << 20), dtype=torch.float32, device=dev)
        st["gpart"] = g
    return g[:n]

def kernel_fn(data, st):
''')
# allocate in prepare (before any graph capture)
m = re.search(r"\n    _lt_tune\(st, dev\)\n    return st\n", s)
assert m, "prepare tail"
s = s[:m.start()] + "\n    _gpart(st, 1, dev)\n    _lt_tune(st, dev)\n    return st\n" + s[m.end():]
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
