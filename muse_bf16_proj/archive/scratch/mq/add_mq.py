# add_mq.py: inject the mq route (scratch/mq/mq_v4.cu + host helpers) into a generated submission.
# usage: python scratch/mq/add_mq.py <in_sub.py> <out_sub.py> <cands.py>
#   cands.py defines MQ_CANDS = {(layer, bucket): [("mq", MT, NRG, P, Q, NS, ILV, ABL), ...]} (added to CANDS, in front),
#   and optionally DROP = {(layer, bucket): [candidates to remove]} and ONLY = {(layer, bucket): [kept candidates]}.
import os, sys, re, ast

HERE = os.path.dirname(os.path.abspath(__file__))


def mq_cuda(configs):
    src = open(os.path.join(HERE, os.environ.get("MQ_SRC", "mq_v12.cu"))).read()
    lst = " ".join("X(%d, %d, %d, %d, %d, %d, %d, %d)" % (tuple(c[1:8]) + ((c[8] if len(c) > 8 else 1),)) for c in configs)
    # the list goes in front of the kernel's #ifndef default; keep includes (idempotent)
    return "\n// ---- mq (scratch/mq/add_mq.py) ----\n#define MQ_LIST(X) " + lst + "\n" + src + "\n"


TLHOOK = r'''
def _mq_timelines(st, weights):
    """MQ_TL: per-CTA globaltimer timelines (us from the first CTA start, min/median/p90/max) of mq candidates."""
    if not MQ_TL:
        return
    ext = _get_ext()
    dev = weights["qkv_gate"].device
    fl = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    for (layer, m, ch) in MQ_TL:
        try:
            base_ch = ch[:7] + (ch[7] & ~64,) + ch[8:]
            wst_, el_, en_ = st["plans"][(layer, base_ch)]
            w = weights[layer]
            N, K = w.shape
            NRG, P, S_ = ch[2], ch[3], (ch[8] if len(ch) > 8 else 1)
            G, C = N // (NRG * 32) * S_, NRG * P
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            out = torch.empty(m, N, device=dev, dtype=torch.bfloat16)
            dbg = torch.zeros(G * (C + 1) * 4, dtype=torch.int64, device=dev)
            res = []
            for rep in range(3):
                fl.sum()
                ext.mq_run(wst_, x, out, st[layer + "_KB"], st[layer + "_base"], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], S_, dbg, el_, en_)
                torch.cuda.synchronize()
                d = dbg.view(G, C + 1, 4).double().cpu()
                t0 = d[:, 0, 3].min()
                off = (d[:, 0, 3] - t0) / 1e3
                first = d[:, :C, 0].min(dim=1).values / 1e3 + off
                loop = d[:, :C, 1].max(dim=1).values / 1e3 + off
                end = d[:, :C, 2].max(dim=1).values / 1e3 + off
                prod = d[:, C, 0] / 1e3 + off
                res.append((off, first, prod, loop, end))
            q = lambda v: "/".join(f"{v.quantile(z).item():.2f}" for z in (0.0, 0.5, 0.9, 1.0))
            for (off, first, prod, loop, end) in res[1:]:
                print(f"[mqtl] {layer} m={m} {ch}: start {q(off)} | first {q(first)} | producer done {q(prod)} | loop end {q(loop)} | end {q(end)}", flush=True)
        except Exception as e:
            print(f"[mqtl] {layer} m={m} {ch} failed: {str(e)[:200]}", flush=True)
'''

HOST = r'''

# ---- mq host side (scratch/mq/add_mq.py) ----
def mq_pack(units, N, KB, NRG, Q, ILV):
    """units [N/16, KB, 1536] -> mq stream: slot = Q k-blocks x NRG row groups x 2 strips (ILV: [NSL][G][...])."""
    G, NSL = N // (NRG * 32), KB // Q
    u = units.view(G, NRG, 2, NSL, Q, 1536)
    u = u.permute(3, 0, 4, 1, 2, 5) if ILV else u.permute(0, 3, 4, 1, 2, 5)
    return u.contiguous().view(-1)


def mq_records8(N, K, base, rows, cols, hb, NRG, P, S=1, Q=1, MAXR=32):
    """mq v8 escape records per consumer warp: int32 [G S, NRG P, MAXR] (0xFFFFFFFF pads), sorted by iteration;
    rec = it << 24 | idx << 16 | half << 13 | lane << 8 | high byte, idx = (st * 2 + strip) * 4 + reg.
    Returns None when a warp has more than MAXR escapes."""
    R = NRG * 32
    KB = K // 64
    NSQ = KB // Q
    G = N // R
    rows, cols, hb = rows.long(), cols.long(), hb.long()
    kbb = torch.tensor([Q * ((r * NSQ) // S) for r in range(S + 1)])
    kb = cols // 64
    rank = torch.bucketize(kb, kbb[1:], right=True)
    kbl = kb - kbb[rank]
    ph, it = kbl % P, kbl // P
    rin = rows % R
    g, r, row16 = rin // 32, (rin % 32) // 16, rin % 16
    g8, hi = row16 & 7, row16 >> 3
    kk = cols % 64
    t, b = kk // 16, kk % 16
    st, bb = b // 4, b % 4
    q = hi + 2 * (bb >> 1)
    half = bb & 1
    lane = g8 * 4 + t
    idx = (st * 2 + r) * 4 + q
    rec = (it << 24) | (idx << 16) | (half << 13) | (lane << 8) | (hb & 0xFF)
    wid = ((rows // R) * S + rank) * (NRG * P) + g * P + ph
    NW = G * S * NRG * P
    out = torch.full((NW, MAXR), 0xFFFFFFFF, dtype=torch.int64)
    if len(wid):
        order = torch.argsort(wid * (1 << 32) + rec)
        wid_s, rec_s = wid[order], rec[order]
        cnt = torch.bincount(wid_s, minlength=NW)
        if int(cnt.max()) > MAXR:
            return None
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(len(wid_s)) - start[wid_s]
        out[wid_s, pos] = rec_s
    return (((out & 0xFFFFFFFF) + 2 ** 31) % 2 ** 32 - 2 ** 31).to(torch.int32)

# ---- mq18: 18-row CTAs for qkv (N = 2304 = 128 x 18): strip (16 rows) + mini (2 rows) per CTA ----
def mq18_perm(N):
    """row order of the compressed matrix W': [128 CTA strips x 16 rows][16 virtual strips x 16 rows] where virtual strip
    v holds the mini rows of CTAs 8v .. 8v + 7: CTA c (g = c % 8) -> virtual rows g (row 18c + 16) and g + 8 (18c + 17)."""
    G = N // 18
    assert G * 18 == N and G % 8 == 0
    perm = []
    for c in range(G):
        perm += list(range(18 * c, 18 * c + 16))
    for v in range(G // 8):
        vr = [0] * 16
        for g in range(8):
            c = 8 * v + g
            vr[g] = 18 * c + 16
            vr[g + 8] = 18 * c + 17
        perm += vr
    return torch.tensor(perm)


def mq18_pack(units, N, KB, Q, ILV):
    """units of W' [N / 16, KB, 1536] -> stream [slot][CTA][Q][1536 strip + 192 mini] (ILV) or [CTA][slot][Q][1728]."""
    G = N // 18
    NSL = KB // Q
    strips = units[:G]                                    # [G, KB, 1536]
    vs = units[G:].view(G // 8, KB, 3, 8, 64)             # [v, KB, plane, g, 4 lanes x 16 B]
    mini = vs.permute(0, 3, 1, 2, 4).reshape(G, KB, 192)  # CTA c = 8 v + g: its g's 4 lanes of each plane
    blk = torch.cat([strips, mini], dim=2).view(G, NSL, Q, 1728)
    blk = blk.permute(1, 0, 2, 3) if ILV else blk
    return blk.contiguous().view(-1)


def mq18_records(N, K, base, rows_p, cols, hb, P, MAXR=32):
    """escape records of W' (rows_p = row indices in W') per consumer warp (CTA, ph) like mq_records8 with strip index
    r = 0 (strip) / 1 (mini; virtual row g8 = 0, hi = 0 / 1)."""
    G = N // 18
    rows_p, cols, hb = rows_p.long(), cols.long(), hb.long()
    is_mini = rows_p >= 16 * G
    cta_s = rows_p // 16
    vrow = rows_p - 16 * G
    cta_m = (vrow // 16) * 8 + (vrow % 16) % 8
    cta = torch.where(is_mini, cta_m, cta_s)
    row16 = torch.where(is_mini, ((vrow % 16) >= 8).long() * 8, rows_p % 16)   # mini rows -> virtual rows 0 / 8
    r = is_mini.long()
    g8, hi = row16 & 7, row16 >> 3
    kb = cols // 64
    ph, it = kb % P, kb // P
    kk = cols % 64
    t, b = kk // 16, kk % 16
    st, bb = b // 4, b % 4
    q = hi + 2 * (bb >> 1)
    half = bb & 1
    lane = g8 * 4 + t
    idx = (st * 2 + r) * 4 + q
    rec = (it << 24) | (idx << 16) | (half << 13) | (lane << 8) | (hb & 0xFF)
    wid = cta * P + ph
    NW = G * P
    out = torch.full((NW, MAXR), 0xFFFFFFFF, dtype=torch.int64)
    if len(wid):
        order = torch.argsort(wid * (1 << 32) + rec)
        wid_s, rec_s = wid[order], rec[order]
        cnt = torch.bincount(wid_s, minlength=NW)
        if int(cnt.max()) > MAXR:
            return None
        start = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(len(wid_s)) - start[wid_s]
        out[wid_s, pos] = rec_s
    return (((out & 0xFFFFFFFF) + 2 ** 31) % 2 ** 32 - 2 ** 31).to(torch.int32)
'''

RUN_BRANCH = '''    if ch[0] == "mq":   # ("mq", MT, NRG, P, Q, NS, ILV, ABL): m <= 8 MT, N % (32 NRG) == 0
        wst_, el_, en_ = st["plans"][(layer, ch)]
        ext.mq_run(wst_, x, out, st[layer + "_KB"], st[layer + ("_mq18base" if ch[7] & 512 else "_base")], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], ch[8] if len(ch) > 8 else 1, st["nodbg"], el_, en_)
        return
'''

PREP_BRANCH = '''                  if ch[0] == "mq" and ch[7] & 512:   # mq18: 18-row CTAs (qkv N = 2304)
                      assert not sliced and (S * 16) % 144 == 0 and KB % ch[4] == 0 and (ch[3] % ch[4] == 0 or ch[4] % ch[3] == 0)
                      if key not in st["plans"]:
                          if name + "_mq18c" not in st:
                              perm_ = mq18_perm(S * 16)
                              st[name + "_mq18c"] = compress_bf16(w[perm_.to(w.device)])
                              st[name + "_mq18base"] = st[name + "_mq18c"]["base"]
                          c18_ = st[name + "_mq18c"]
                          wst_ = mq18_pack(c18_["units"], S * 16, KB, ch[4], ch[6])
                          rec_ = mq18_records(S * 16, KB * 64, c18_["base"], c18_["rows"].cpu(), c18_["cols"].cpu(), c18_["hb"].cpu(), ch[3])
                          assert rec_ is not None, "mq18: more than 32 escapes in one warp"
                          st["plans"][key] = (wst_, rec_.to(dev), torch.zeros(0, dtype=torch.int32, device=dev))
                      continue
                  if ch[0] == "mq":
                      assert not sliced and S % (2 * ch[2]) == 0 and KB % ch[4] == 0 and (ch[3] % ch[4] == 0 or ch[4] % ch[3] == 0) and KB // ch[4] >= (ch[8] if len(ch) > 8 else 1)
                      assert ch[5] % max(1, ch[3] // ch[4]) == 0, "mq: NS % (P / Q)"
                      if key not in st["plans"]:
                          skey_ = f"{name}_mq_{ch[2]}_{ch[4]}_{ch[6]}"
                          if skey_ not in st:
                              st[skey_] = mq_pack(st[name + "_units"], S * 16, KB, ch[2], ch[4], ch[6])
                          s_ = ch[8] if len(ch) > 8 else 1
                          ekey_ = f"{name}_mqr_{ch[2]}_{ch[3]}_{s_}_{ch[4]}"
                          if ekey_ not in st:
                              el_ = mq_records8(S * 16, KB * 64, st[name + "_base"], r_, c_, h_, ch[2], ch[3], s_, ch[4])
                              assert el_ is not None, "mq: more than 32 escapes in one warp"
                              st[ekey_] = (el_.to(dev), torch.zeros(0, dtype=torch.int32, device=dev))
                          st["plans"][key] = (st[skey_],) + st[ekey_]
                      continue
'''


def main():
    inp, outp, candf = sys.argv[1], sys.argv[2], sys.argv[3]
    s = open(inp).read()
    ns = {}
    exec(open(candf).read(), ns)
    MQ = ns["MQ_CANDS"]
    DROP = ns.get("DROP", {})
    ONLY = ns.get("ONLY", {})
    configs = sorted({tuple(c) for v in MQ.values() for c in v} | {tuple(c) for (_, _, c) in ns.get("TL", [])})
    # 1. CUDA source: append before the closing of CUDA_SRC
    i = s.index('CUDA_SRC = r"""')
    j = s.index('"""', i + 15)
    s = s[:j] + mq_cuda(configs) + s[j:]
    # 2. CPP declaration
    i = s.index('CPP_SRC = """')
    j = s.index('"""', i + 13)
    s = s[:j] + ("void mq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t KB, int64_t base, int64_t MT, "
                 "int64_t NRG, int64_t P, int64_t Q, int64_t NS, int64_t ILV, int64_t abl, int64_t S, torch::Tensor dbg, "
                 "torch::Tensor esc, torch::Tensor nesc);\n") + s[j:]
    # 3. ext functions
    s = s.replace('"rtz_run", "rtzy_run"]', '"rtz_run", "rtzy_run", "mq_run"]', 1)
    assert '"mq_run"]' in s, "functions list"
    # 4. host helpers before CANDS
    k = s.index("\nCANDS = {")
    TL = ns.get("TL", [])
    s = s[:k] + HOST + "\nMQ_TL = " + repr(TL) + "\n" + TLHOOK + s[k:]
    if TL:   # call the timeline hook at the end of prepare (before its final return)
        pk = s.index("\ndef prepare(")
        rk = s.index("\n    return st\n", pk)
        s = s[:rk] + "\n    _mq_timelines(st, weights)" + s[rk:]
    # 5. _run branch: before the og branch
    k = s.index('    if ch[0] == "og":')
    s = s[:k] + RUN_BRANCH + s[k:]
    # 6. prepare branch: before the wqx plan branch
    k = s.index('                  if ch[0] == "wqx":')
    s = s[:k] + PREP_BRANCH + s[k:]
    # 7. CANDS edits
    k = s.index("\nCANDS = {")
    e = s.index("\n}\n", k)
    body = s[k + len("\nCANDS = "):e + 2]
    cands = ast.literal_eval(body)
    for key, v in MQ.items():
        cands[key] = [tuple(c) for c in v] + [c for c in cands.get(key, []) if tuple(c) not in v]
    for key, v in DROP.items():
        cands[key] = [c for c in cands[key] if tuple(c) not in [tuple(d) for d in v]]
    for key, v in ONLY.items():
        cands[key] = [tuple(c) for c in v]
    lines = ["CANDS = {"] + [f"    {k!r}: {v!r}," for k, v in sorted(cands.items())] + ["}"]
    s = s[:k + 1] + "\n".join(lines) + s[e + 2:]
    # unique extension name (forces a rebuild with the new source)
    s = re.sub(r'load_inline\("muse_proj_v(\w+)"', r'load_inline("muse_proj_v\1mq"', s, count=1)
    open(outp, "w").write(s)
    print("wrote", outp, "mq configs:", len(configs))


if __name__ == "__main__":
    main()
