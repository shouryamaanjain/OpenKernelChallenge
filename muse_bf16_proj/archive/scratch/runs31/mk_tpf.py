# TPF (rd code bits 60-61 -> MX template bits 2-3; TPF = 1 / 2 / 4 units): right after its prologue loads, lane 0 of every
# main warp issues one cp.async.bulk.prefetch.L2 (evict_last policy) for each of its last TPF units, so the stream's tail
# units sit in L2 when the loop reaches them (the run's slow CTAs finish their tail from L2 instead of waiting on DRAM).
# Same bytes, no registers, no smem; only KUC > TPF + 1 configs. MX & 1 keeps meaning the qkv MX strips.
#   python3 scratch/runs31/mk_tpf.py <src.py> <dst.py> <module> "layer:m:(cand):tpf" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
sub1('__host__ __device__ constexpr int code_mx(long long c) { return (int)((c >> 58) & 1); }',
     '__host__ __device__ constexpr int code_mx(long long c) { return (int)(((c >> 58) & 1) | (((c >> 60) & 3) << 2)); }   // MX & 1: MX, bits 2-3: TPF')
sub1('''  if constexpr (MX) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''', '''  if constexpr (MX & 1) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''')
sub1('''  if constexpr (!NOOP) order_point(m);
#ifdef RD_ER4
  if constexpr (LATE_ESC && !ERI_REC''', '''  if constexpr (!NOOP) order_point(m);
  // TPF (code bits 60-61): bulk L2 prefetch of this warp's last TPF units (evict_last), issued right after the prologue
  // loads; unit n >= 1 of the warp sits at wl - 16 lane + n sstride in both unit layouts (RT units of one step adjacent)
  constexpr int TPF = ((MX >> 2) & 3) == 3 ? 4 : ((MX >> 2) & 3);
  static_assert(TPF == 0 || (KUC > TPF + 1 && !F11 && !EH && !MINI && !MWX), "TPF: compile-time unit count > TPF + 1, 12-bit units");
  if constexpr (TPF > 0) {
    if (lane == 0 && !mw) {
      uint64_t pl_;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pl_));
#pragma unroll
      for (int j = 0; j < TPF; j++)
        asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;"
                     :: "l"(wl + (size_t)(KUC - TPF + j) * sstride), "r"((uint32_t)(RT * UB)), "l"(pl_) : "memory");
    }
  }
#ifdef RD_ER4
  if constexpr (LATE_ESC && !ERI_REC''')
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
KB = {'pooler': 128, 'qkv_gate': 128, 'o': 16, 'unpooler': 64}
xl = re.search(r'^#define RD_XLIST (.*)$', s, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {tuple(int(v) for v in e) for e in ents}
SEL = {1: 1, 2: 2, 4: 3}
newx, added = [], []
for spec in sys.argv[4:]:
    layer, m, rest = spec.split(':', 2)
    tup, tpf = rest.rsplit(':', 1)
    c = ast.literal_eval(tup); tpf = int(tpf)
    assert c[0] == 'rd' and (c[5] >> 5) & 1, ('needs a compile-time unit count (code bit 5)', c)
    kuc = KB[layer] // (c[4] * c[3])
    assert kuc > tpf + 1, ('KUC too small', c, kuc)
    t = c[:5] + ((c[5] & ~(3 << 60)) | (SEL[tpf] << 60),)
    key = (layer, int(m))
    assert c in cd[key], ('base not in bucket', key, c)
    if t not in cd[key]: cd[key] = list(cd[key]) + [t]; added.append((key, t))
    e = (c[1], c[2], c[3], c[4], kuc, t[5])
    if e not in have and e not in newx: newx.append(e)
s = s.replace(xl.group(0), xl.group(0) + ''.join(f' RDX({", ".join(str(v) for v in e)})' for e in newx), 1)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; TPF twins', len(added), '; RDX +', len(newx))
for k, t in added: print('  ', k, t)
