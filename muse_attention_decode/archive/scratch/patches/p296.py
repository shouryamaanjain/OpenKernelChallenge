# v296/v297 = base + attn8g3 FULL loads its whole page-table entry ring up front (GIX = 2 * G3S_FULL tiles; ~21 tiles per
# CTA fit): later entry loads otherwise queue behind the in-flight gathers (an asynchronous arrival waits for every earlier
# copy of the thread), pacing the gatherer at ~0.44 us per tile on the H200 (probe17).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index("__global__ void __launch_bounds__(512, 1) attn8g3_kernel"); z = s.index("def _module():")
k = s[a:z]
def krep(old, new, cnt=1):
    global k
    n = k.count(old)
    assert n == cnt, (n, old[:90])
    k = k.replace(old, new)
krep("""  constexpr int GS3 = FULL ? G3S_FULL : G3S;""", """  constexpr int GS3 = FULL ? G3S_FULL : G3S;
  // page-table entries GIX - G3PD tiles ahead of the gathers. Full attention: the whole entry ring up front (~21 tiles per
  // CTA fit): once 18 tiles of gathers are in flight, a page-table load queues behind them for microseconds
  constexpr int GIX = FULL ? G3PD + 18 : G3IDX;   // look-ahead 18 + warp drift (<= G3FL_F = 18) < the 2 * GS3 = 40-slot entry ring""")
krep("""    for (int tl = G3PD; tl < G3IDX; tl++) issue_idx(tl);""", """    for (int tl = G3PD; tl < GIX; tl++) issue_idx(tl);""")
krep("""    for (int tl = G3PD; tl < G3IDX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GS3)));""", """    for (int tl = G3PD; tl < GIX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GS3)));""")
krep("""      if (tl + G3IDX - G3PD < ntiles) {
        issue_idx(tl + G3IDX - G3PD);
        cp_commit();
        cp_async_arrive(idxb0 + 8 * ((tl + G3IDX - G3PD) % (2 * GS3)));""", """      if (tl + GIX - G3PD < ntiles) {
        issue_idx(tl + GIX - G3PD);
        cp_commit();
        cp_async_arrive(idxb0 + 8 * ((tl + GIX - G3PD) % (2 * GS3)));""")
s = s[:a] + k + s[z:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
