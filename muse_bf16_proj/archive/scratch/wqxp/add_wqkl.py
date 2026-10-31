# add_wqkl.py: inject the wqkl route (src/wqkl.cu: 64-row CTAs, two K-phase consumer warpgroups, W by LDG into
# registers + L2 prefetch, no W smem ring; S = 1 or a cluster pair S = 2) into a built submission.
# usage: python3 scratch/wqxp/add_wqkl.py <in_sub.py> <out_sub.py> "<layer>:<bucket>:XS:PW:S:ABL;..."
#   candidate tuple ("wqkl", XS, PW, S, ABL); exact options only (4096 XPF, 128 EVN, 32 no W L2 prefetch)
import re, sys, ast

ROOT = "/home/ubuntu/okc-work/muse_bf16_proj/"


def renamed_src(configs, R="wqkl", nts=None):
    src = open(ROOT + f"src/{R}.cu").read()   # namespaced R / R_run / R_LIST
    if R == "wqkn":   # (XS, WS, S, ABL, NT): NT from the bucket (16 -> 16, 32 -> 32, 64 -> 64, else 128)
        lst = " ".join(f"X({xs}, {pw}, {s_}, {ab}, {nt})" for (xs, pw, s_, ab, nt) in sorted(nts))
    else:
        lst = " ".join(f"X({xs}, {pw}, {s_}, {ab})" for (xs, pw, s_, ab) in sorted({c[1:5] for c in configs}))
    return f"\n// ---- {R} (scratch/wqxp/add_wqkl.py, src/{R}.cu) ----\n#define {R.upper()}_LIST(X) " + lst + "\n" + src + "\n"


HOST = '''

def plan_wqkl(S_strips, KB, starts, rows, cols, hb):
    """src/wqkl.cu escape records: K-phase warps of 64-row CTAs (warp h * 4 + w = strip w x local k-blocks n with
    n % 2 == h, via plan_wqx on virtual strips); mask words 40 / 41 re-indexed in patch-call order (bit n // 2)."""
    rows, cols = rows.cpu().long(), cols.cpu().long()
    st_ = torch.tensor(starts, dtype=torch.int64)
    kb = cols // 64
    ks = torch.searchsorted(st_, kb, right=True) - 1
    n = kb - st_[ks]
    strip = rows // 16
    vstrip = (strip // 4) * 8 + (n % 2) * 4 + strip % 4
    out = plan_wqx(S_strips * 2, KB, starts, vstrip * 16 + rows % 16, cols, hb, NCW=8)
    km = (out[:, 40].long() & 0xFFFFFFFF) | ((out[:, 41].long() & 0xFFFFFFFF) << 32)
    nm = torch.zeros(out.shape[0], dtype=torch.int64)
    for nn in range(64):
        nm |= ((km >> nn) & 1) << (nn // 2)
    out[:, 40] = torch.where(nm >= 2**31, nm - 2**32, nm).to(torch.int32)
    out[:, 41] = 0
    return out.contiguous()
'''

RUN_BRANCH = '''    if ch[0] == "wqkl":   # ("wqkl", XS, PW, S, ABL): m <= 128, N % 64 == 0, S = 1 / 2
        ust_, esc_, kbs_ = st["plans"][(layer, ch)]
        ext.wqkl_run(ust_, x, out, esc_, st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], st["nodbg"], ch[4], kbs_)
        return
'''

PREP_BRANCH = '''                  if ch[0] == "wqkl":
                      assert not sliced and ch[3] in (1, 2) and w.shape[0] % 64 == 0
                      if key not in st["plans"]:
                          if name + "_nunits" not in st:
                              cn = compress_nat(w)
                              assert cn["base"] == comp["base"]
                              st[name + "_nunits"] = cn["units"]
                          if f"{name}_wqu1" not in st:
                              st[f"{name}_wqu1"] = wg_units(st[name + "_nunits"], 1)
                          starts_ = wqg_starts(KB, ch[3], 2, 0)
                          assert all((starts_[i + 1] - starts_[i]) % 4 == 0 for i in range(ch[3]))
                          skey_ = f"{name}_wqx64_" + "_".join(map(str, starts_)) + "_g2"
                          if skey_ not in st:
                              st[skey_] = wqg_stream(st[f"{name}_wqu1"], starts_, 2)
                          st["plans"][key] = (st[skey_], plan_wqkl(S, KB, starts_, r_, c_, h_).to(dev),
                                              torch.tensor(starts_, dtype=torch.int64))
                      continue
'''


def main():
    inp, outp, spec = sys.argv[1], sys.argv[2], sys.argv[3]
    R = sys.argv[4] if len(sys.argv) > 4 else "wqkl"   # wqkl (W by LDG) or wqkt (W by a TMA smem ring)
    s = open(inp).read()
    cands = {}
    nts = set()
    for item in [t for t in spec.split(";") if t]:
        p = item.split(":")
        layer, b = p[0], int(p[1])
        cands.setdefault((layer, b), []).append((R,) + tuple(int(v) for v in p[2:6]))
        nts.add(tuple(int(v) for v in p[2:6]) + (16 if b <= 16 else 32 if b <= 32 else 64 if b <= 64 else 128,))
    configs = [c for v in cands.values() for c in v]
    i = s.index('CUDA_SRC = r"""')
    j = s.index('"""', i + 15)
    s = s[:j] + renamed_src(configs, R, nts) + s[j:]
    i = s.index('CPP_SRC = """')
    j = s.index('"""', i + 13)
    s = s[:j] + (f"void {R}_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, "
                 "int64_t XS, int64_t PW, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs);\n") + s[j:]
    fl = re.search(r'functions=\[([^\]]*)\]', s)
    s = s[:fl.end() - 1] + f', "{R}_run"' + s[fl.end() - 1:]
    k = s.index("\nCANDS = {")
    if "def plan_wqkl(" not in s:
        s = s[:k] + HOST + s[k:]
    k = s.index('    if ch[0] == "wqx":   # ("wqx", WS, XS, S, ABL)')
    s = s[:k] + RUN_BRANCH.replace("wqkl", R) + s[k:]
    k = s.index('                  if ch[0] == "wqx":\n')
    s = s[:k] + PREP_BRANCH.replace('ch[0] == "wqkl"', f'ch[0] == "{R}"') + s[k:]
    k = s.index("\nCANDS = {")
    e = s.index("\n}\n", k)
    cd = ast.literal_eval(s[k + len("\nCANDS = "):e + 2])
    for key, v in cands.items():
        cd[key] = list(cd.get(key, [])) + [c for c in v if c not in cd.get(key, [])]
    lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
    s = s[:k + 1] + "\n".join(lines) + s[e + 2:]
    s = re.sub(r'load_inline\("muse_proj_(\w+)"', r'load_inline("muse_proj_\1' + R[-2:] + '"', s, count=1)
    open(outp, "w").write(s)
    print("wrote", outp, R, "candidates:", configs)


if __name__ == "__main__":
    main()
