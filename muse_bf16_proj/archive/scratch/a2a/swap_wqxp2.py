# swap_wqxp2.py: replace the wqxp section of a built submission (which already carries wqxp from add_wqxp.py) by
# src/wqx_px2.cu (A2A = ABL 128: symmetric all-to-all S = 4 exchange), enlarge the per-layer sync buffer (ticks + A2A
# flags), and add wqxp candidates.
# usage: python3 scratch/a2a/swap_wqxp2.py <in_sub.py> <out_sub.py> <module suffix> "<layer>:<bucket>:WS:XS:S:ABL:SKEW;..."
import re, sys, ast
sys.path.insert(0, "/home/ubuntu/okc-work/muse_bf16_proj/scratch/wqxp")
ROOT = "/home/ubuntu/okc-work/muse_bf16_proj/"


def renamed_src(configs):
    src = open(ROOT + "src/wqx_px2.cu").read()
    for a, b in [(r"\bWQX_LIST\b", "WQXP_LIST"), (r"\bWQXL\b", "WQXPL"), (r"\bwqx_get_encode\b", "wqxp_get_encode"),
                 (r"\bwqx_run\b", "wqxp_run"), (r"\bWQX_TS\b", "WQXP_TS"), (r"\bWQX_PU\b", "WQXP_PU"),
                 (r"\bWQX_ECLK\b", "WQXP_ECLK"), (r"\bECK\b", "ECKP"), (r"\bwqx\b", "wqxp")]:
        src = re.sub(a, b, src)
    lst = " ".join(f"X({ws}, {xs}, {s}, {ab})" for (ws, xs, s, ab) in sorted({c[1:5] for c in configs}))
    return "\n// ---- wqxp (scratch/a2a/swap_wqxp2.py, src/wqx_px2.cu) ----\n#define WQXP_LIST(X) " + lst + "\n" + src + "\n"


VEB_HOST = r"""
def plan_wqx_veb(S_strips, KB, starts, rows, cols, hb, lb):
    # wqxp VEB records [RT * S CTAs][352] int32: per 64-row warpgroup h of a 128-row tile and K rank, at word 68 h: 32
    # records (row | kk << 6 | n << 12, hb | lb << 8) sorted by (local k-block n, kk); words 64-65 a 64-bit mask of local
    # k-blocks with escapes, word 66 the record count.
    rows, cols, hb, lb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long(), lb.cpu().long()
    S = len(starts) - 1
    RT = S_strips // 8
    st = torch.tensor(starts, dtype=torch.int64)
    kb = cols // 64
    ks = torch.searchsorted(st, kb, right=True) - 1
    n = kb - st[ks]
    rt, h, row = rows // 128, (rows % 128) // 64, rows % 64
    wg = (rt * S + ks) * 2 + h
    order = torch.argsort(wg * (1 << 20) + n * 64 + cols % 64)
    wg, n, row, kk, hb, lb = wg[order], n[order], row[order], (cols % 64)[order], hb[order], lb[order]
    G2 = RT * S * 2
    counts = torch.bincount(wg, minlength=G2)
    assert int(counts.max()) <= 32, f"wqxp VEB: too many escapes for one warpgroup: {int(counts.max())}"
    assert wg.numel() == 0 or int(n.max()) < 64, "wqxp VEB: local k-block index must be < 64"
    start = torch.zeros(G2 + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(wg.numel()) - start[wg]
    tab = torch.zeros((G2, 68), dtype=torch.int64)
    tab[wg, 2 * pos] = row | (kk << 6) | (n << 12)
    tab[wg, 2 * pos + 1] = hb | (lb << 8)
    km = torch.zeros(G2, dtype=torch.int64)
    for g_, n_ in zip(wg.tolist(), n.tolist()):
        km[g_] |= (1 << n_)
    tab[:, 64] = km & 0xFFFFFFFF
    tab[:, 65] = (km >> 32) & 0xFFFFFFFF
    tab[:, 66] = counts
    out = torch.zeros((RT * S, 352), dtype=torch.int64)
    out[:, :136] = tab.view(RT * S, 136)
    # stash-warp list per CTA: words 136..199 = the CTA's escapes of both warpgroups sorted by (n, h, e), each
    # h | e << 1 | kk << 6 | n << 12; words 200..264 = start index of local k-block n (n = 0..64) in that list
    cta = wg // 2
    o2 = torch.argsort(cta * (1 << 20) + n * 64 + (wg % 2) * 32 + pos)
    cta2, n2, h2, e2, kk2 = cta[o2], n[o2], (wg % 2)[o2], pos[o2], kk[o2]
    cc = torch.bincount(cta2, minlength=RT * S)
    cst = torch.zeros(RT * S + 1, dtype=torch.int64)
    cst[1:] = torch.cumsum(cc, 0)
    p2 = torch.arange(cta2.numel()) - cst[cta2]
    out[cta2, 136 + p2] = h2 | (e2 << 1) | (kk2 << 6) | (n2 << 12)
    for c_ in range(RT * S):
        sel = n2[cta2 == c_]
        ks_ = torch.searchsorted(sel.contiguous(), torch.arange(65, dtype=torch.int64))
        out[c_, 200:265] = ks_
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32)

"""

def main():
    inp, outp, suf, spec = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    s = open(inp).read()
    cands = {}
    for item in [t for t in spec.split(";") if t]:
        p = item.split(":")
        layer, b = p[0], int(p[1])
        cands.setdefault((layer, b), []).append(("wqxp",) + tuple(int(v) for v in p[2:7]))
    configs = [c for v in cands.values() for c in v]
    i = s.index("\n// ---- wqxp (scratch/wqxp/add_wqxp.py, src/wqx_px.cu) ----\n")
    j = s.index("\n// ---- occ (", i)
    s = s[:i] + renamed_src(configs) + s[j:]
    old = "                                           torch.zeros(rt_ * ch[3], dtype=torch.int32, device=dev))"
    assert s.count(old) == 1
    s = s.replace(old, "                                           torch.zeros(rt_ * (ch[3] + 16), dtype=torch.int32, device=dev))")
    # VEB (ABL 8192): per-warpgroup escape records instead of the per-warp patch records
    old = "                          st[\"plans\"][key] = (st[skey_], plan_wqx(S, KB, starts_, r_, c_, h_).to(dev),\n                                              torch.tensor(starts_, dtype=torch.int64)) + st[bkey_]"
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old, "                          st[\"plans\"][key] = (st[skey_], (plan_wqx_veb(S, KB, starts_, r_, c_, h_, l_) if ch[4] & 8192 else plan_wqx(S, KB, starts_, r_, c_, h_)).to(dev),\n                                              torch.tensor(starts_, dtype=torch.int64)) + st[bkey_]")
    k = s.index("\ndef plan_wqx(")
    s = s[:k] + VEB_HOST + s[k:]
    old = "                      assert not sliced and ch[3] in (4, 6) and ch[4] & 131072"
    assert s.count(old) == 1
    s = s.replace(old, "                      assert not sliced and ch[3] in (2, 4, 6) and ch[4] & 131072")
    k = s.index("\nCANDS = {")
    e = s.index("\n}\n", k)
    cd = ast.literal_eval(s[k + len("\nCANDS = "):e + 2])
    for key, v in cands.items():
        cd[key] = list(cd.get(key, [])) + [c for c in v if c not in cd.get(key, [])]
    lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
    s = s[:k + 1] + "\n".join(lines) + s[e + 2:]
    s, n = re.subn(r'load_inline\("muse_proj_(\w+)"', r'load_inline("muse_proj_\1' + suf + '"', s, count=1)
    assert n == 1
    open(outp, "w").write(s)
    print("wrote", outp, len(s), "bytes; wqxp candidates:", configs)


if __name__ == "__main__":
    main()
