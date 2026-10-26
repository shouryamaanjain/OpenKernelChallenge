# v41 = v40 (src/sub40d9_tmpl.py) + wq candidates (compressed RS-wgmma GEMM, src/wq.cu) for m = 16, 32, 128, 256.
# Usage: python3 scratch/make_v41.py [out_tmpl]   then   python3 src/mk.py src/sub41_tmpl.py sub_v41.py
import sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out_name = sys.argv[1] if len(sys.argv) > 1 else 'src/sub41_tmpl.py'
s = open(root + 'src/sub40d9_tmpl.py').read()
s = s.replace('load_inline("muse_proj_v40"', 'load_inline("muse_proj_v41"').replace('(v40).', '(v41).')

assert s.count('@@RD_CU@@\n') == 1
s = s.replace('@@RD_CU@@\n', '@@RD_CU@@\n@@WQ_CU@@\n')
old = 'void rrb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK);\n'
assert s.count(old) == 1
s = s.replace(old, old + 'void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,\n'
              '            int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl);\n'
              'int64_t wq_maxclusters(int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS);\n')
old = '"rd_run", "rr_run", "rrb_run"],'
assert s.count(old) == 1
s = s.replace(old, '"rd_run", "rr_run", "rrb_run", "wq_run", "wq_maxclusters"],')
old = 'extra_ldflags=["-lcublasLt"]'
assert s.count(old) == 1
s = s.replace(old, 'extra_ldflags=["-lcublasLt", "-lcuda"]')

# _run: wq candidates ("wq", NT, NWG, CL, WS, XS) on natural units interleaved per row group (wg_units)
old = '    sliced = layer == "unpooler" and m <= 8\n    esc = st["plans"]'
assert s.count(old) == 1
s = s.replace(old, '    if ch[0] == "wq":\n'
              '        ext.wq_run(st[f"{layer}_wqu{ch[2]}"], x, out, st["plans"][(layer, ch)], st[layer + "_KB"], st[layer + "_base"],\n'
              '                   ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"], 0)\n'
              '        return\n' + old)

# prepare: units + escape records per candidate
old = '                if key in st["plans"] or ch[0] in ("cublas", "dg"):\n                    continue\n'
assert s.count(old) == 1
s = s.replace(old, '                if ch[0] == "wq":\n'
              '                    assert not sliced\n'
              '                    if key not in st["plans"]:\n'
              '                        if name + "_nunits" not in st:\n'
              '                            cn = compress_nat(w)\n'
              '                            assert cn["base"] == comp["base"]\n'
              '                            st[name + "_nunits"] = cn["units"]\n'
              '                        if f"{name}_wqu{ch[2]}" not in st:\n'
              '                            st[f"{name}_wqu{ch[2]}"] = wg_units(st[name + "_nunits"], ch[2])\n'
              '                        try:\n'
              '                            st["plans"][key] = plan_wg4(S, KB, ch[2], ch[3], r_, c_, h_).to(dev)\n'
              '                        except AssertionError as e:   # too many escapes for a warp: the tuner skips it\n'
              '                            print(f"[tune] {name} {ch} skipped: {e}", flush=True)\n'
              '                    continue\n' + old)

WQ = {
    ("qkv_gate", 16): [(16, 1, 3, 20, 8)],
    ("qkv_gate", 32): [(32, 1, 3, 20, 8)],
    ("pooler", 16): [(16, 1, 2, 24, 8), (16, 1, 2, 16, 8)],
    ("pooler", 32): [(32, 1, 2, 24, 8), (32, 1, 2, 16, 8)],
    ("unpooler", 16): [(16, 1, 1, 24, 8)],
    ("unpooler", 32): [(32, 1, 1, 24, 8), (32, 1, 1, 16, 8)],
    ("o", 16): [(16, 1, 1, 24, 8)],
    ("o", 32): [(32, 1, 1, 24, 8)],
    ("qkv_gate", 128): [(128, 1, 3, 12, 7), (128, 1, 3, 14, 6)],
    ("pooler", 128): [(128, 1, 2, 8, 8), (128, 1, 2, 12, 8), (128, 2, 4, 6, 5)],
    ("unpooler", 128): [(128, 2, 2, 9, 5), (128, 2, 2, 7, 6), (128, 1, 1, 16, 6)],
    ("o", 128): [(128, 1, 1, 16, 6), (128, 2, 2, 9, 5)],
    ("qkv_gate", 256): [(128, 2, 3, 7, 5)],
    ("pooler", 256): [(128, 2, 2, 9, 5), (128, 2, 2, 7, 6)],
    ("unpooler", 256): [(128, 2, 1, 8, 6)],
    ("o", 256): [(128, 2, 1, 8, 6)],
}
for (layer, b), lst in WQ.items():
    key = f'    ("{layer}", {b}): ['
    assert s.count(key) == 1, key
    i = s.index(key) + len(key)
    s = s[:i] + ", ".join(f'("wq", {a}, {c}, {d}, {e}, {f})' for a, c, d, e, f in lst) + ", " + s[i:]
open(root + out_name, 'w').write(s)
print("wrote", out_name)
