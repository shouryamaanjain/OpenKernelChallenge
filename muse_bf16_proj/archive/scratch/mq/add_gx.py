# add_gx.py: swap the wqx kernel of a generated submission for src/wqx_gx.cu (adds the S >= 3 global reduce-scatter
# K split "GX" on plain-launched CTAs) and add GX candidates. Host edits = scratch/make_wqxg.py's.
# usage: python scratch/mq/add_gx.py <in.py> <out.py> "<layer>:<bucket>:<WS>:<XS>:<S>:<ABL>" ...
import sys, re

ROOT = "/home/ubuntu/okc-work/muse_bf16_proj/"


def main():
    inp, outp = sys.argv[1], sys.argv[2]
    specs = [a.split(":") for a in sys.argv[3:]]
    s = open(inp).read()
    gx = open(ROOT + "src/wqx_gx.cu").read()
    i0 = s.index("// wqx (agent_m128b, Oct 28)")
    tail = '  TORCH_CHECK(false, "wqx: no instantiation WS=", WS, " XS=", XS, " S=", S, " abl=", abl);\n}\n'
    i1 = s.index(tail, i0) + len(tail)
    j0 = gx.index("// wqx + GX (Oct 29")
    j1 = gx.index(tail, j0) + len(tail)
    s = s[:i0] + gx[j0:j1] + s[i1:]
    # instantiation list (top of CUDA_SRC)
    m = re.search(r"#define WQX_LIST\(X\) (.*)\n", s)
    lst = m.group(1)
    for sp in specs:
        x = "X(%s, %s, %s, %s)" % (sp[2], sp[3], sp[4], sp[5])
        if x not in lst:
            lst += " " + x
    s = s[:m.start(1)] + lst + s[m.end(1):]

    def rep(old, new):
        nonlocal s
        assert s.count(old) == 1, (old[:80], s.count(old))
        s = s.replace(old, new)
    rep('ch[4], kbs_, st["wqx_dumf"], st["wqx_dumi"])', 'ch[4], kbs_, *(st[f"{layer}_wqxg{ch[3]}"] if ch[3] >= 3 else (st["wqx_dumf"], st["wqx_dumi"])))')
    rep('                          starts_ = wqg_starts(KB, ch[3], 2, 0)',
        '''                          if ch[3] >= 3:   # GX: even k-block counts per rank (the last ranks take the remainder)
                              h2_ = KB // 2
                              cnt_ = [2 * (((r + 1) * h2_) // ch[3] - (r * h2_) // ch[3]) for r in range(ch[3])]
                              starts_ = [0]
                              for c_x in cnt_: starts_.append(starts_[-1] + c_x)
                              assert starts_[-1] == KB and min(cnt_) >= 4
                              if f"{name}_wqxg{ch[3]}" not in st:
                                  rt_ = w.shape[0] // 128
                                  st[f"{name}_wqxg{ch[3]}"] = (torch.zeros(rt_ * ch[3] * 16384, dtype=torch.float32, device=dev),
                                                               torch.zeros(3 * rt_ * ch[3], dtype=torch.int32, device=dev))
                          else:
                              starts_ = wqg_starts(KB, ch[3], 2, 0)''')
    # candidates
    k = s.index("\nCANDS = {")
    e = s.index("\n}\n", k)
    import ast
    cands = ast.literal_eval(s[k + len("\nCANDS = "):e + 2])
    for sp in specs:
        key = (sp[0], int(sp[1]))
        ch = ("wqx", int(sp[2]), int(sp[3]), int(sp[4]), int(sp[5]))
        if ch not in cands.setdefault(key, []):
            cands[key].append(ch)
    lines = ["CANDS = {"] + [f"    {kk!r}: {v!r}," for kk, v in sorted(cands.items())] + ["}"]
    s = s[:k + 1] + "\n".join(lines) + s[e + 2:]
    s = re.sub(r'load_inline\("muse_proj_v(\w+)"', r'load_inline("muse_proj_v\1gx"', s, count=1)
    open(outp, "w").write(s)
    print("wrote", outp, "WQX_LIST:", lst)


if __name__ == "__main__":
    main()
