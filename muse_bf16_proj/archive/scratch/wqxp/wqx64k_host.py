# host side of src/wqx64k.cu: escape records for the K-phase warps (warp h * 4 + w of a 64-row CTA = strip w x the
# local k-blocks of parity h); reuses plan_wqx on virtual strips (lane / element depend only on rows % 16, cols % 64)
import sys, torch
sys.path.insert(0, "/work/muse_bf16_proj/scratch/agent_m128b")
from wqx_host import plan_wqx


def plan_wqx_kp(S_strips, KB, starts, rows, cols, hb):
    rows, cols = rows.cpu().long(), cols.cpu().long()
    st = torch.tensor(starts, dtype=torch.int64)
    kb = cols // 64
    ks = torch.searchsorted(st, kb, right=True) - 1
    ph = (kb - st[ks]) % 2
    strip = rows // 16
    vstrip = (strip // 4) * 8 + ph * 4 + strip % 4
    return plan_wqx(S_strips * 2, KB, starts, vstrip * 16 + rows % 16, cols, hb, NCW=8)
