# add_wqx64.py: inject the wqx64 route (src/wqx64.cu: wqx with 64-row CTAs = one consumer warpgroup; S = 1: no split-K,
# S = 2: cluster pairs). Formerly: add_wqxp.py: inject the wqxp route (src/wqx_px.cu renamed: wqx with S = 4 / 6 K splits over P cluster pairs and a
# one-way LL pair exchange, R0 reader pair, skewed K boundaries) into a built submission next to the existing wqx / GX.
# usage: python3 scratch/wqxp/add_wqxp.py <in_sub.py> <out_sub.py> "<layer>:<bucket>:WS:XS:S:ABL:SKEW;..."
#   candidate tuple ("wqxp", WS, XS, S, ABL, SKEW); exact options only (ABL must contain ST 131072)
import re, sys

ROOT = "/home/ubuntu/okc-work/muse_bf16_proj/"


def renamed_src(configs):
    src = open(ROOT + "src/wqx64.cu").read()   # already namespaced wqx64 / wqx64_run / WQX64_LIST
    lst = " ".join(f"X({ws}, {xs}, {s_}, {ab})" for (ws, xs, s_, ab) in sorted({c[1:5] for c in configs}))
    return "\n// ---- wqx64 (scratch/wqxp/add_wqx64.py, src/wqx64.cu) ----\n#define WQX64_LIST(X) " + lst + "\n" + src + "\n"


HOST = ""

RUN_BRANCH = '''    if ch[0] == "wqx64":   # ("wqx64", WS, XS, S, ABL): m <= 128, N % 64 == 0, S = 1 / 2
        ust_, esc_, kbs_ = st["plans"][(layer, ch)]
        ext.wqx64_run(ust_, x, out, esc_, st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], st["nodbg"], ch[4], kbs_, st["wqx_dumf"], st["wqx_dumi"])
        return
'''

PREP_BRANCH = '''                  if ch[0] == "wqx64":
                      assert not sliced and ch[3] in (1, 2) and w.shape[0] % 64 == 0
                      if key not in st["plans"]:
                          if name + "_nunits" not in st:
                              cn = compress_nat(w)
                              assert cn["base"] == comp["base"]
                              st[name + "_nunits"] = cn["units"]
                          if f"{name}_wqu1" not in st:
                              st[f"{name}_wqu1"] = wg_units(st[name + "_nunits"], 1)
                          gw_ = 2 if ch[4] & 262144 else 1
                          starts_ = wqg_starts(KB, ch[3], 2, 0)
                          skey_ = f"{name}_wqx64_" + "_".join(map(str, starts_)) + f"_g{gw_}"
                          if skey_ not in st:
                              st[skey_] = wqg_stream(st[f"{name}_wqu1"], starts_, gw_)
                          st["plans"][key] = (st[skey_], plan_wqx(S, KB, starts_, r_, c_, h_, NCW=4).to(dev),
                                              torch.tensor(starts_, dtype=torch.int64))
                          if "wqx_dumf" not in st:
                              st["wqx_dumf"] = torch.zeros(1, dtype=torch.float32, device=dev)
                              st["wqx_dumi"] = torch.zeros(1, dtype=torch.int32, device=dev)
                      continue
'''


def main():
    inp, outp, spec = sys.argv[1], sys.argv[2], sys.argv[3]
    s = open(inp).read()
    cands = {}
    for item in [t for t in spec.split(";") if t]:
        p = item.split(":")
        layer, b = p[0], int(p[1])
        cands.setdefault((layer, b), []).append(("wqx64",) + tuple(int(v) for v in p[2:6]))
    configs = [c for v in cands.values() for c in v]
    i = s.index('CUDA_SRC = r"""')
    j = s.index('"""', i + 15)
    s = s[:j] + renamed_src(configs) + s[j:]
    i = s.index('CPP_SRC = """')
    j = s.index('"""', i + 13)
    s = s[:j] + ("void wqx64_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, "
                 "int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg, "
                 "torch::Tensor sync);\n") + s[j:]
    fl = re.search(r'functions=\[([^\]]*)\]', s)
    s = s[:fl.end() - 1] + ', "wqx64_run"' + s[fl.end() - 1:]
    k = s.index("\nCANDS = {")
    s = s[:k] + HOST + s[k:]
    k = s.index('    if ch[0] == "wqx":   # ("wqx", WS, XS, S, ABL)')
    s = s[:k] + RUN_BRANCH + s[k:]
    k = s.index('                  if ch[0] == "wqx":\n')
    s = s[:k] + PREP_BRANCH + s[k:]
    import ast
    k = s.index("\nCANDS = {")
    e = s.index("\n}\n", k)
    cd = ast.literal_eval(s[k + len("\nCANDS = "):e + 2])
    for key, v in cands.items():
        cd[key] = list(cd.get(key, [])) + [c for c in v if c not in cd.get(key, [])]
    lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
    s = s[:k + 1] + "\n".join(lines) + s[e + 2:]
    s = re.sub(r'load_inline\("muse_proj_(\w+)"', r'load_inline("muse_proj_\1w64"', s, count=1)
    open(outp, "w").write(s)
    print("wrote", outp, "wqx64 candidates:", configs)


if __name__ == "__main__":
    main()
