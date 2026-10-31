# add_wqxp.py: inject the wqxp route (src/wqx_px.cu renamed: wqx with S = 4 / 6 K splits over P cluster pairs and a
# one-way LL pair exchange, R0 reader pair, skewed K boundaries) into a built submission next to the existing wqx / GX.
# usage: python3 scratch/wqxp/add_wqxp.py <in_sub.py> <out_sub.py> "<layer>:<bucket>:WS:XS:S:ABL:SKEW;..."
#   candidate tuple ("wqxp", WS, XS, S, ABL, SKEW); exact options only (ABL must contain ST 131072)
import re, sys

ROOT = "/home/ubuntu/okc-work/muse_bf16_proj/"


def renamed_src(configs):
    src = open(ROOT + "src/wqx_px.cu").read()
    for a, b in [(r"\bWQX_LIST\b", "WQXP_LIST"), (r"\bWQXL\b", "WQXPL"), (r"\bwqx_get_encode\b", "wqxp_get_encode"),
                 (r"\bwqx_run\b", "wqxp_run"), (r"\bWQX_TS\b", "WQXP_TS"), (r"\bWQX_PU\b", "WQXP_PU"),
                 (r"\bWQX_ECLK\b", "WQXP_ECLK"), (r"\bECK\b", "ECKP"), (r"\bwqx\b", "wqxp")]:
        src = re.sub(a, b, src)
    lst = " ".join(f"X({ws}, {xs}, {s}, {ab})" for (ws, xs, s, ab) in sorted({c[1:5] for c in configs}))
    return "\n// ---- wqxp (scratch/wqxp/add_wqxp.py, src/wqx_px.cu) ----\n#define WQXP_LIST(X) " + lst + "\n" + src + "\n"


HOST = r'''

def wqxp_starts(KB, S, sk=0):
    """wqxp K rank boundaries: even k-block counts (pairs spread evenly, extras to the first ranks); sk pairs of
    k-blocks moved round robin from the writer ranks 2.. to ranks 0 and 1 (the R0 reader pair)"""
    pairs = KB // 2
    cnt = [2 * (pairs // S + (1 if r < pairs % S else 0)) for r in range(S)]
    for i in range(sk):
        w_ = max(range(2, S), key=lambda r: (cnt[r], -r))
        cnt[i % 2] += 2
        cnt[w_] -= 2
    st_ = [0]
    for c_ in cnt:
        st_.append(st_[-1] + c_)
    assert st_[-1] == KB and min(cnt) >= 4
    return st_
'''

RUN_BRANCH = '''    if ch[0] == "wqxp":   # ("wqxp", WS, XS, S, ABL, SKEW): m <= 128, N % 128 == 0, S = 4 / 6
        ust_, esc_, kbs_, stg_, tick_ = st["plans"][(layer, ch)]
        ext.wqxp_run(ust_, x, out, esc_, st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], st["nodbg"], ch[4], kbs_, stg_, tick_)
        return
'''

PREP_BRANCH = '''                  if ch[0] == "wqxp":
                      assert not sliced and ch[3] in (4, 6) and ch[4] & 131072
                      if key not in st["plans"]:
                          if name + "_nunits" not in st:
                              cn = compress_nat(w)
                              assert cn["base"] == comp["base"]
                              st[name + "_nunits"] = cn["units"]
                          if f"{name}_wqu2" not in st:
                              st[f"{name}_wqu2"] = wg_units(st[name + "_nunits"], 2)
                          gw_ = 2 if ch[4] & 262144 else 1
                          starts_ = wqxp_starts(KB, ch[3], ch[5])
                          skey_ = f"{name}_wqx_" + "_".join(map(str, starts_)) + f"_g{gw_}"
                          if skey_ not in st:
                              st[skey_] = wqg_stream(st[f"{name}_wqu2"], starts_, gw_)
                          bkey_ = f"{name}_wqxp{ch[3]}"
                          if bkey_ not in st:   # LL staging + per-CTA call ticks: zeroed once, persistent (epoch 0 never matches)
                              rt_ = w.shape[0] // 128
                              st[bkey_] = (torch.zeros(rt_ * 4 * (ch[3] // 2 - 1) * 8192, dtype=torch.float32, device=dev),
                                           torch.zeros(rt_ * ch[3], dtype=torch.int32, device=dev))
                          st["plans"][key] = (st[skey_], plan_wqx(S, KB, starts_, r_, c_, h_).to(dev),
                                              torch.tensor(starts_, dtype=torch.int64)) + st[bkey_]
                      continue
'''


def main():
    inp, outp, spec = sys.argv[1], sys.argv[2], sys.argv[3]
    s = open(inp).read()
    cands = {}
    for item in [t for t in spec.split(";") if t]:
        p = item.split(":")
        layer, b = p[0], int(p[1])
        cands.setdefault((layer, b), []).append(("wqxp",) + tuple(int(v) for v in p[2:7]))
    configs = [c for v in cands.values() for c in v]
    i = s.index('CUDA_SRC = r"""')
    j = s.index('"""', i + 15)
    s = s[:j] + renamed_src(configs) + s[j:]
    i = s.index('CPP_SRC = """')
    j = s.index('"""', i + 13)
    s = s[:j] + ("void wqxp_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, "
                 "int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg, "
                 "torch::Tensor sync);\n") + s[j:]
    assert s.count('"mq_run"]') == 1
    s = s.replace('"mq_run"]', '"mq_run", "wqxp_run"]', 1)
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
    s = re.sub(r'load_inline\("muse_proj_(\w+)"', r'load_inline("muse_proj_\1px"', s, count=1)
    open(outp, "w").write(s)
    print("wrote", outp, "wqxp candidates:", configs)


if __name__ == "__main__":
    main()
