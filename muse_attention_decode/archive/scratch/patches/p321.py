# v321 = base + the gatherers' prologue arrivals on the page-table-entry barriers as one counted arrival per warpgroup
# (attn8g3: thread 384, count 128, after its bar.sync 4) / per warp (attn8q: lane 0, count 32, after __syncwarp) instead
# of every thread arriving on every slot (512 + 1024 same-address shared atomics in attn8g3's prologue: the entries are
# already synchronized by the barrier; the phases are bookkeeping)
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)
rep("""DEVI void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\\n" :: "r"(bar) : "memory"); }""",
"""DEVI void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\\n" :: "r"(bar) : "memory"); }
DEVI void mbar_arrive_n(uint32_t bar, uint32_t n) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0], %1;\\n" :: "r"(bar), "r"(n) : "memory"); }""")
# attn8q (warp-level sync before the arrivals): lane 0 arrives for its warp
rep("""    for (int tl = 0; tl < QPD; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QS)));   // one phase per tile, also the prologue's""",
"""    if (lane == 0) for (int tl = 0; tl < QPD; tl++) mbar_arrive_n(idxb0 + 8 * (tl % (2 * QS)), 32);   // one phase per tile, also the prologue's""")
rep("""    for (int tl = QPD; tl < QIDX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QS)));""",
"""    if (lane == 0) for (int tl = QPD; tl < QIDX; tl++) mbar_arrive_n(idxb0 + 8 * (tl % (2 * QS)), 32);""")
# attn8g3 (warpgroup barrier before the arrivals): thread 384 arrives for the warpgroup
rep("""    for (int tl = 0; tl < G3PD; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GS3)));   // one phase per tile, also the prologue's""",
"""    if (wtid == 0) for (int tl = 0; tl < G3PD; tl++) mbar_arrive_n(idxb0 + 8 * (tl % (2 * GS3)), 128);   // one phase per tile, also the prologue's""")
rep("""    for (int tl = G3PD; tl < G3IDX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GS3)));""",
"""    if (wtid == 0) for (int tl = G3PD; tl < G3IDX; tl++) mbar_arrive_n(idxb0 + 8 * (tl % (2 * GS3)), 128);""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
