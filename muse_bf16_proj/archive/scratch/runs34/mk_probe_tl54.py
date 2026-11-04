# probe_tl54 = exp54 + an H200 [diag] hook printing per-CTA globaltimer timelines for EVERY router m=128 / 256
# candidate (rtz / rtzy base, TL, paced TL) and every og o m=128 / 256 candidate (incl. the CH2 twin): when does the
# first k-block land, how fast does the loop run, when does the kernel end? Tests the paced-issue theory (mk_rtzyp.py)
# directly. og stamps need -DOG_TL (runtime-gated on a non-null dbg pointer). CHECK probe only, never scored.
#   python3 scratch/runs34/mk_probe_tl54.py
import re
SRC, DST, MOD = 'scratch/runs34/exp54.py', 'scratch/runs34/probe_tl54.py', 'muse_proj_tl54'
s = open(SRC).read()
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
old = "#ifdef OG_TL\n#define TLON 1\n"
assert s.count(old) == 1, s.count(old)
s = s.replace(old, "#define OG_TL\n" + old)
HOOK = r'''

def _tl_stats(fn, buf, G, W, slots, reps=31):
    """median over reps of (median, max over CTAs) of each stamp slot, us after the earliest CTA start (slot 0)."""
    global _FL
    if _FL is None:
        _FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    rows = []
    for r in range(reps):
        buf.zero_(); _FL.sum(); fn(); torch.cuda.synchronize()
        v = buf.view(G, W)[:, :].double()
        t0 = v[:, 0][v[:, 0] > 0].min()
        rows.append([((v[:, k] - t0) / 1e3) for k in slots])
    out = []
    for i, k in enumerate(slots):
        med = sorted(float(rr[i][rr[i] > -1e6].median()) for rr in rows)[reps // 2]
        mx = sorted(float(rr[i][rr[i] > -1e6].max()) for rr in rows)[reps // 2]
        out.append((med, mx))
    return out


def _tl_diag(st, weights):
    """[diag] tl: H200 per-CTA timelines of every o m=128 / 256 og and router m=128 / 256 rtz / rtzy candidate."""
    dev = weights["o"].device
    ext = _get_ext()
    for m in (128, 256):
        for ch in CANDS.get(("o", m), []):
            try:
                if ch[0] != "og":
                    continue
                MW = ch[7] if len(ch) > 7 else 1
                if len(ch) > 6 and ch[6] & 16384:
                    print(f"[diag] tl o m={m} {ch}: CH2 twin (no og_run timeline path)", flush=True); continue
                gx, gy = 8192 // (64 * MW), (m + ch[1] - 1) // ch[1]
                G = gx * gy
                x = torch.randn(m, 1024, device=dev).to(torch.bfloat16)
                out = torch.empty(m, 8192, device=dev, dtype=torch.bfloat16)
                dbg = torch.zeros(G * 64, dtype=torch.int64, device=dev)
                fn = lambda: ext.og_run(st["o_ogpk"] if ch[5] else st["o"], x, out, ch[1], ch[2], ch[3], ch[4], ch[5], dbg,
                                        ch[6] if len(ch) > 6 else 0, MW, 1)
                fn(); torch.cuda.synchronize()
                kbs = [2, 2 + 3, 2 + 7, 2 + 11, 2 + 15]
                res = _tl_stats(fn, dbg, G, 64, [0] + kbs + [50, 60, 1])
                names = ["start", "kb0", "kb3", "kb7", "kb11", "kb15", "loopend", "epi", "end"]
                print(f"[diag] tl o m={m} {ch}: " + " ".join(f"{n} {a:.2f}/{b:.2f}" for n, (a, b) in zip(names, res)), flush=True)
            except Exception as e_:
                print(f"[diag] tl o m={m} {ch} failed: {str(e_)[:160]}", flush=True)
    for m in (128, 256):
        for ch in CANDS.get(("router", m), []):
            try:
                if ch[0] not in ("rtz", "rtzy"):
                    continue
                RW, KBC, OPT = ch[1], ch[2], ch[8]
                G = ((m + 127) // 128) * (8 // RW) * (128 // KBC) + (4 if (ch[0] == "rtzy" and OPT & 512) else 0)
                x = torch.randn(m, 8192, device=dev).to(torch.bfloat16)
                out = torch.empty(m, 256, device=dev, dtype=torch.float32)
                tl = torch.zeros(G * 16, dtype=torch.int64, device=dev)
                tk, rd = st["rtw_sync"][ch]
                f_ = ext.rtzy_run if ch[0] == "rtzy" else ext.rtz_run
                fn = lambda: f_(st["router_pkz"], x, out, tk, rd, tl, ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7], ch[8])
                fn(); torch.cuda.synchronize()
                res = _tl_stats(fn, tl, G, 16, [0, 1, 2, 8 + 3, 8 + 7, 3, 6, 4, 5])
                names = ["start", "issued", "kb0", "kb3", "kb7", "loopend", "epoch", "rdy", "end"]
                print(f"[diag] tl router m={m} {ch}: " + " ".join(f"{n} {a:.2f}/{b:.2f}" for n, (a, b) in zip(names, res)), flush=True)
            except Exception as e_:
                print(f"[diag] tl router m={m} {ch} failed: {str(e_)[:160]}", flush=True)

'''
i = s.index('\ndef prepare(')
s = s[:i] + '\n' + HOOK + s[i:]
old = '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
'''
assert s.count(old) == 1
s = s.replace(old, '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _tl_diag(st, weights)
    except Exception as _e:
        print(f"[diag] failed: {str(_e)[:120]}", flush=True)
    return st
''')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes')
