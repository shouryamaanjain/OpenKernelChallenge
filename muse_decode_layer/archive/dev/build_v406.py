"""v406 = v405 + attn8ys: the attention session's batched verify-sliding kernel on 128-key tiles (sub_v505.py: two-plane
PQ queries via QPL, griddepcontrol launch_dependents / wait under ATTN_PDL) for L 8 sliding, K 1, C 2 / 3, Hkv 2, page 1,
RoPE (v16 s C 3, v32 s C 2). Host dispatch before the attn8g3 branch on pt_prefetch bit 48; Python knob _G3WS (1).
Spans copied from ../muse_attention_decode/sub_v505.py (our own team's code): the 128-key helpers (TW .. softmax_w, lines
6843..), attn8ys_kernel<CC> (7437-8012) and its host block (9618-9631); comments / whitespace stripped like release2.
usage: python dev/build_v406.py sub_v405.py sub_v406.py"""
import sys
sys.path.insert(0, "dev")
from cstrip import strip_c
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()
V = open("../muse_attention_decode/sub_v505.py").read().split("\n")


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


def tidy(code):
    return "\n".join(l.strip() for l in strip_c(code).split("\n") if l.strip()) + "\n"


h0 = 6843 - 1
ky = next(i for i in range(h0, 7434) if "attn8y_kernel(Params p" in V[i])
tmpl = max(i for i in range(h0, ky + 1) if V[i].startswith("template"))
assert V[h0].startswith("// ----") and "attn8y" in V[h0]
helpers = "\n".join(V[h0:tmpl])
assert "constexpr int TW = 128;" in helpers and "DEVI void softmax_w(" in helpers
kern = "\n".join(V[7437 - 1:8012])
assert "attn8ys_kernel(Params p, int chunk)" in kern and kern.rstrip().endswith("}")
host = "\n".join(V[9618 - 1:9631])
assert host.lstrip().startswith("if (((pt_prefetch >> 48) & 1)") and host.rstrip().endswith("}")
host = host.replace("    cudaLaunchKernelEx(&cfg, ky, p, (int)chunk);",
                    "    { const cudaError_t e_ = cudaLaunchKernelEx(&cfg, ky, p, (int)chunk); TORCH_CHECK(e_ == cudaSuccess, \"attention launch: \", cudaGetErrorString(e_)); }")
assert "TORCH_CHECK(e_ == cudaSuccess" in host
a = s.index('ATTN_SRC = r"""') + 15
b = s.index('"""', a)
src = s[a:b]
src = rep(src, "constexpr int QPL = PQ ? 2 : 1;\n", "constexpr int QPL = PQ ? 2 : 1;\n#define ATTN_PDL 1\n")
i = src.index("void attn_run(")
src = src[:i] + tidy(helpers) + tidy(kern) + src[i:]
g3 = "if (L == 8 && (window != 0 || (pt_prefetch & 32)) && (pt_prefetch & 2097152)) {\n"
src = rep(src, g3, tidy(host) + g3)
s = s[:a] + src + s[b:]
old = "| (2097152 if (L == 8 and ((window and G3) or (headf and _A_G3F)) and B in G3_BATCHES) else 0)"
s = rep(s, old, old + "\n                         | ((1 << 48) if (_G3WS and L == 8 and window and ps == 1 and Ka == 1 and Ca in (2, 3) and cfg[\"rope_theta\"]) else 0)")
s = rep(s, "G3_BATCHES = (1, 16)\n", "G3_BATCHES = (1, 16)\n_G3WS = int(os.environ.get(\"MUSE_G3WS\", \"1\"))   # v406: verify sliding on the attention session's attn8ys (bit 48)\n")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
