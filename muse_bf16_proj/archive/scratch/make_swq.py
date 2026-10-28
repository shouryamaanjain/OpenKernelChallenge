# wq SWQ: <base generator> + wq tuple field 11 = 2 (SWQ: escape corrections by one side warp, src/wq_body.cu DPX + 5120,
# abl_dp bit 35): the consumers decode escapes to v (offset 0) with no record copy / wait / patch; the side warp's
# per-CTA records come from plan_swq (row in CTA | k in rank range << 8, w | v << 16). WQ_LIST entries carry DPX + 5120
# (make_from_cands.py adds it from field 11 == 2). NT <= 32 only (the sums live in shared memory).
# usage (as GEN): GEN=make_swq.py python3 scratch/make_from_cands.py vNN cands.txt   (env SWQ_BASE: base generator)
import os, subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
out, cands = sys.argv[1], sys.argv[2]
base = os.environ.get('SWQ_BASE', 'make_r8ri.py')
subprocess.run(['python3', root + 'scratch/' + base, out, cands], check=True, cwd=root)
s = open(root + out).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:90], s.count(old))
    s = s.replace(old, new)


rep('''        ri = ch[11] if len(ch) > 11 else 0
        gs = ch[12] if len(ch) > 12 else 0''',
    '''        ri = ch[11] if len(ch) > 11 else 0
        swq = 1 if ri == 2 else 0   # field 11 == 2: SWQ (side-warp escapes), not inline records
        ri = 1 if ri == 1 else 0
        gs = ch[12] if len(ch) > 12 else 0''')
rep('''| (ri << 32) | (gs << 33))''', '''| (ri << 32) | (gs << 33) | (swq << 35))''')
rep('''                              st["plans"][key] = plan_wq(S, KB, ch[2], ch[3], r_, c_, h_, ch[7]).to(dev)
                              if len(ch) > 11 and ch[11]:''',
    '''                              if len(ch) > 11 and ch[11] == 2:   # SWQ: side-warp records per (row group, K rank)
                                  assert ch[1] <= 32, "wq SWQ: NT <= 32"
                                  st["plans"][key] = plan_swq(r_, c_, h_, l_, comp["base"], S * 16, KB, ch[2], ch[3]).to(dev)
                              else:
                                  st["plans"][key] = plan_wq(S, KB, ch[2], ch[3], r_, c_, h_, ch[7]).to(dev)
                              if len(ch) > 11 and ch[11] == 1:''')
rep('''def plan_wg(S, KB, NWG, SPL, rows, cols, hb):''', '''def plan_swq(rows, cols, hb, lb, base, N, KB, NWG, CL, SWR=128):
    """wq SWQ side records [N / (64 NWG) * CL][SWR][2] int32 (block = row group * CL + K rank, records in slots 0 ..):
    word0 = row in the CTA | k in the rank's K range << 8; word1 = w | v << 16 (w the true bf16, v the offset-0 decode:
    the true sign and low byte with exponent pair base). Unused slots 0xFFFFFFFF."""
    rows, cols, hb, lb = rows.long().cpu(), cols.long().cpu(), hb.long().cpu(), lb.long().cpu()
    R = 64 * NWG
    G = (N // R) * CL
    rg, kb = rows // R, cols // 64
    starts = torch.tensor([(k * KB) // CL for k in range(CL + 1)], dtype=torch.int64)
    kp = torch.bucketize(kb, starts[1:CL], right=True)
    w0 = (rows - rg * R) | ((cols - starts[kp] * 64) << 8)
    w1 = ((hb << 8) | lb) | ((((((hb >> 7) << 7) | base) << 8) | lb) << 16)
    blk = rg * CL + kp
    order = torch.argsort(blk * (1 << 40) + w0)
    w0, w1, blk = w0[order], w1[order], blk[order]
    counts = torch.bincount(blk, minlength=G)
    assert int(counts.max()) <= SWR, f"wq SWQ: too many escapes for one CTA: {int(counts.max())}"
    start = torch.zeros(G + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(w0.numel()) - start[blk]
    tab = torch.full((G, SWR, 2), 0xFFFFFFFF, dtype=torch.int64)
    tab[blk, pos, 0] = w0
    tab[blk, pos, 1] = w1
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


def plan_wg(S, KB, NWG, SPL, rows, cols, hb):''')
open(root + out, 'w').write(s)
print("swq: wq side-warp escape candidates (tuple field 11 == 2)")
