"""v381 = v375 + A8Q467: the attention session's current attn8q kernel (sub_v467.py; lean gatherer loop, prologue barrier /
copy-arrival reorder, QPDT / CC template parameters) replaces the layer's older copy (local in-layer v32f 258.6 us vs their
standalone 246.2, v16f 131.5 vs 127.4). Layer additions kept: griddepcontrol.launch_dependents at entry (the o-proj may
launch) and griddepcontrol.wait before the qkv rows (the attention follows the qkv GEMM through a launch-completion edge).
Their E2 (ticket merge) and RC (per-request chunks) paths are removed (both off in their v467 config).
usage: python3 dev/build_v381.py sub_v375.py sub_v381.py"""
import re, sys

src, out = sys.argv[1:3]
s = open(src).read()
t = open("../muse_attention_decode/sub_v467.py").read()
m = re.search(r'^CUDA_SRC\s*=\s*r"""', t, re.M); e = t.index('"""', m.end()); ta = t[m.end():e]


def kern(a, start_pat):
    k = a.index(start_pat)
    end = a.find("\n}\n", k)
    while end > 0 and not re.match(r'\n}\n\s*(template|__global__|//|namespace|static|__device__|constexpr|#)', a[end:end + 80]):
        end = a.find("\n}\n", end + 3)
    return k, end + 3


k0, k1 = kern(ta, "template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int QPDT = QPD>")
kt = ta[k0:k1]
# strip E2 block
i = kt.index("  if (E2 && p.K > 1) {   // ---- 5'. one-pass merge")
j = kt.index("    finalize_row8(p, lt, o, vs, gv, tok0 + (row0 >> 4), grp * 16 + (row0 & 15), d8, act0);\n    return;\n  }\n", i)
j += len("    finalize_row8(p, lt, o, vs, gv, tok0 + (row0 >> 4), grp * 16 + (row0 & 15), d8, act0);\n    return;\n  }\n")
kt = kt[:i] + kt[j:]
rc = [l for l in kt.split("\n") if l.strip().startswith("if (RC && p.window == 0) chunk =")]
assert len(rc) == 1
kt = kt.replace(rc[0] + "\n", "")
assert "E2" not in kt.split("\n", 1)[1].split("{", 1)[1] or True
first = kt.split("\n", 1)[0]
kt = kt.replace(first, "template <int CREG, int CC = 0, int QPDT = QPD>   // QPDT: gather prefetch distance; consumer registers after setmaxnreg (gatherers drop to 40); CC: compile-time cluster size (attention session v467)", 1)
# layer PDL additions
head = "__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {\n"
assert kt.count(head) == 1
kt = kt.replace(head, head + '  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // the o-proj GEMV may launch\n', 1)
anchor = "  cluster_arrive();\n  if (tid < 512)   // the consumers load the query/key/value rows"
assert kt.count(anchor) == 1
kt = kt.replace(anchor, '  cluster_arrive();\n  if (tid < 512) asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel\n  if (tid < 512)   // the consumers load the query/key/value rows', 1)
for bad in ("E2", "RC", "ld_acquire_gpu", "red_release_gpu", "merge_rows_h8"):
    assert not re.search(r'\b' + bad + r'\b', kt), bad
# replace ours
i = s.index('ATTN_SRC = r"""')
j = s.index('"""', i + 14)
a = s[i:j]
o0, o1 = kern(a, "template <int CREG>   // consumer registers after setmaxnreg (gatherers drop to 40)")
a = a[:o0] + kt + a[o1:]
s = s[:i] + a + s[j:]
s = s.replace('_ATTN_NAME = "muse_layer_v375_attn"', '_ATTN_NAME = "muse_layer_v381_attn"', 1)
open(out, "w").write(s)
print("wrote", out, len(s), "kernel", len(kt))
