"""v326 = v318 + (1) the attention session's attn8h / attn8v kernels removed (unreachable: _A_GATHER2_MIN_BATCH 1 always
sets flag 64 -> attn8g, _A_ATTN8Q True never sets 32768; the dispatcher now TORCH_CHECKs both) + (2) muse_bf16_proj's
T = 128 dg / og kernels restored from sub_v315.py (_PX 3; H200 ab116: PX on +0.84% at v16).
usage: python dev/build_v326.py   (reads sub_v318.py + sub_v315.py, writes sub_v326.py)"""
import re
SRC, PXSRC, OUT = "sub_v318.py", "sub_v315.py", "sub_v326.py"
s = open(SRC).read()
px = open(PXSRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


def cut(start_marker, end_marker):
    """remove [start_marker, end_marker) inside ATTN_SRC (both unique)"""
    global s
    a = s.index('ATTN_SRC = ')
    i = s.index(start_marker, a)
    j = s.index(end_marker, i)
    assert s.count(start_marker) == 1 and s.count(end_marker) == 1, (start_marker, end_marker)
    s = s[:i] + s[j:]


# (1) dead kernels
cut("constexpr int NT9 = 512;", "constexpr int NTQ = 640;")
cut("template <int OCC>   // CTAs per SM: 2 (80 registers at launch", "constexpr int NTG = 4 * 128;")
rep("auto kh = (pt_prefetch & 64) ? (pdh == 12 ? attn8g_kernel<12> : attn8g_kernel<H_PD>) : ((pt_prefetch & 2) ? attn8h_kernel<1> : attn8h_kernel<2>);",
    "TORCH_CHECK(pt_prefetch & 64, \"v326: attn8h removed\");\n    auto kh = pdh == 12 ? attn8g_kernel<12> : attn8g_kernel<H_PD>;")
rep("if (pt_prefetch & 64) cfg.blockDim = dim3(4 * 128, 1, 1);", "cfg.blockDim = dim3(4 * 128, 1, 1);")
m = re.search(r"\n(\s*)if \(wide && \(pt_prefetch & 32768\)\) \{\n", s)
assert m and s.count("if (wide && (pt_prefetch & 32768)) {") == 1
i = m.start() + 1
j = s.index("\n" + m.group(1) + "}\n", i) + len("\n" + m.group(1) + "}\n")
blk = s[i:j]
assert "attn8v_kernel" in blk and blk.count("return;") == 1, blk[:400]
s = s[:i] + m.group(1) + "TORCH_CHECK(!(pt_prefetch & 32768), \"v326: attn8v removed\");\n" + s[j:]
assert "attn8h_kernel" not in s and "attn8v_kernel" not in s

# (2) PX restore
for name in ("PX_SRC", "PX_CPP"):
    m = re.search(r'^' + name + r' = r?("""|\'\'\')', px, re.M)
    assert m, name
    q = m.group(1)
    blk = px[m.start():px.index(q, m.end()) + 3]
    old = name + ' = ""   # v316: removed (T = 128 qkv / o-proj on cuBLASLt)'
    rep(old, blk)
rep('_PX = int(os.environ.get("MUSE_PX", "0"))', '_PX = int(os.environ.get("MUSE_PX", "3"))')

# (3) muse_bf16_proj's sk16 / sk18 qkv kernels removed: T <= 16 qkv runs on rd (_QRD 1), T 17..32 on mk; the tuner only
# timed sk16 / sk18 at m = 1 / 8, which kernel_fn never used.
a = s.index('PJ_SRC = ')
i = s.index('namespace sk16 {', a)
endm = 'TORCH_CHECK(false, "sk16: no instantiation for MT=", MT, " SPC=", SPC, " R=", R, " router=", router);\n}\n'
j = s.index(endm, i) + len(endm)
s = s[:i] + s[j:]
i = s.index('namespace sk18 {', a)
endm = 'TORCH_CHECK(false, "sk18: no instantiation for R=", R, " maxseg=", maxseg, " router=", router);\n}\n'
j = s.index(endm, i) + len(endm)
s = s[:i] + s[j:]
assert "sk16" not in s[a:s.index('PJ_CPP = ')] and "sk18" not in s[a:s.index('PJ_CPP = ')]
rep('void sk16_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t baseb,\n'
    '              int64_t MT, int64_t SPC, int64_t R, int64_t router, int64_t NWa);\n', '')
rep('void sk18_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws,\n'
    '              int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router);\n', '')
rep('_pj = load_inline("muse_layer_v132_pj", cpp_sources=PJ_CPP, cuda_sources=PJ_SRC, functions=["sk16_run", "mk_run", "sk18_run", "pj_set_carve"],',
    '_pj = load_inline("muse_layer_v326_pj", cpp_sources=PJ_CPP, cuda_sources=PJ_SRC, functions=["mk_run", "pj_set_carve"],')
rep('_PJ_CANDS = {1: [("sk18", 4), ("sk16", 8, 2, 4, 16)], 8: [("sk16", 8, 2, 4, 16)],\n             16:',
    '_PJ_CANDS = {16:')
rep('            if ch[0] == "sk18":\n'
    '                plans[ch] = _pj_plan_sk18(S, KB, st["pj_nsm"], rows, cols, hb, lb).to(dev)\n'
    '            elif ch[0] == "sk16":\n'
    '                plans[ch] = _pj_plan_sk16(S, KB, ch[2], rows, cols, hb, lb, ch[4]).to(dev)   # 16-byte records (word0, word1)\n'
    '            elif ch[0] == "mke":', '            if ch[0] == "mke":')
rep('    if ch[0] == "sk18":\n'
    '        G = st["pj_nsm"]\n'
    '        m.sk18_run(units, x, out, esc, st["pj_ws64"], KB, S, base, base, G, ch[1], 3 + S // G, 0)\n'
    '    elif ch[0] == "sk16":\n'
    '        m.sk16_run(units, x, out, esc, KB, base, base, ch[1], ch[2], ch[3], 0, ch[4])\n'
    '    elif ch[0] == "mke":', '    if ch[0] == "mke":')
rep('    b = 1 if T <= 1 else 8 if T <= 8 else 16 if T <= 16 else 32\n'
    '    _pj_run(st, st["pj_choice"][b], x, out)', '    _pj_run(st, st["pj_choice"][16 if T <= 16 else 32], x, out)')
for fn in ("_pj_plan_sk16", "_pj_plan_sk18"):
    i = s.index("\ndef " + fn + "(")
    j = s.index("\ndef ", i + 5)
    s = s[:i] + s[j:]
assert "_pj_plan_sk1" not in s
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
