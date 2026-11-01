# p432: staggered prologue gathers in attn8g3 / attn8q: issue tile 0, spin STG_NS ns (clock64), then the other prologue
# tiles, so that every CTA's first tile is not queued behind the whole prologue burst in DRAM. STG_NS = 0: unchanged.
# usage: p432.py SRC DST MODNAME STG_NS
import sys, re
src, dst, mod, stg = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:140])
    s = s.replace(a, b)
rep("constexpr int QPD = 5;                         // gather prefetch distance (tiles)\n",
    "constexpr int QPD = 5;                         // gather prefetch distance (tiles)\n"
    f"constexpr int STG_NS = {stg};                   // prologue stagger: spin this long (ns) after the first tile's gathers\n"
    "DEVI void stg_spin() { if (STG_NS) { const long long t0 = clock64(); while (clock64() - t0 < 2LL * STG_NS) { } } }\n")
# attn8g3, both prologue paths (V1F and the entries path): spin before tile 1
old = """    for (int tl = 0; tl < G3PD; tl++) {
      if (PG && tl >= 1 && tl <= 3 && tl < ntiles && fast_tile(tl)) { cp_commit(); continue; }   // consumer warpgroup tl - 1's
      issue_gather(tl, false);"""
new = """    for (int tl = 0; tl < G3PD; tl++) {
      if (PG && tl >= 1 && tl <= 3 && tl < ntiles && fast_tile(tl)) { cp_commit(); continue; }   // consumer warpgroup tl - 1's
      if (tl == 1) stg_spin();
      issue_gather(tl, false);"""
rep(old, new, 2)
# attn8q prologue
old = """    for (int tl = 0; tl < QPD; tl++) {
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % QS));
    }"""
new = """    for (int tl = 0; tl < QPD; tl++) {
      if (tl == 1) stg_spin();
      issue_gather(tl, false);
      cp_commit();
      if (tl < ntiles && fast_tile(tl)) cp_async_arrive(full0 + 8 * (tl % QS));
    }"""
rep(old, new, 1)
open(dst, "w").write(s)
print("wrote", dst)
