# Build <dst> = <src: sub_v138.py> + FE (rd code bit 25 -> OPT 256, the retired AB_NODEC ablation): warp-parallel CTA
# reduction. The old epilogue sums the WK warps' partials of a slot in ONE thread (WK LDS.128 + a (WK - 1)-deep FADD chain
# + 64-bit address math + stores, ~150 instructions of warp 0 in a cold i-cache: ~430 clk on the H100 (probe_tl4: CTA
# "partials in smem" -> end 0.22-0.26 us on every rd kernel), on the last CTA's critical path. FE: thread t of warps
# 0 .. NW - 1 = group t / WK (32 groups), member t % WK; each group reduces slots g + 32 j by one LDS.128 per member and a
# log2(WK) xor butterfly (commutative pair sums: every member ends with the same bits), member 0 stores. S = 1, WR = 1,
# no SWE / MINI / MW, WK a power of two. FP32 order only (probe rows exact: one nonzero partial).
#   python3 scratch/runs31/mk_sub_fe.py <src.py> <dst.py> <module> [--twins <json of picks>]
import re, sys, ast, json
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
FEB = 1 << 25


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


sub1('''  constexpr bool AB_NOMMA = false, AB_NODEC = OPT & 256, AB_NOX = OPT & 512;   // probe ablations (OPT 128 = BQ)''',
     '''  constexpr bool AB_NOMMA = false, AB_NODEC = false, AB_NOX = OPT & 512;   // probe ablations (OPT 128 = BQ, OPT 256 = FE)''')
sub1('''// code bits 25-27 (probes only): ablations OPT 256 no decode (raw words as A), 512 no x loads, 1024 no escape patching''',
     '''// code bit 25 (OPT 256, FE): warp-parallel CTA reduction (WK-lane groups: one LDS.128 per member + xor butterfly) instead
// of one thread summing the WK partials of a slot (S = 1, WR = 1, no SWE / MINI / MW, WK a power of two)
// code bits 26-27 (probes only): ablations OPT 512 no x loads, 1024 no escape patching''')
# FE flag next to the other options
sub1('''  constexpr bool VEE = VE && !SWE && (OPT & 16777216);''',
     '''  constexpr bool VEE = VE && !SWE && (OPT & 16777216);
  constexpr bool FE = (OPT & 256) && S == 1 && !OWNER && !SWE && !MINI && !MWX && WR == 1 && WK <= 32 && (WK & (WK - 1)) == 0 && (NI % 32) == 0;''')
# the epilogue: FE branch before the per-slot loop
old = '''  for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {
    float4 v = r4[idx];'''
assert src.count(old) == 1
new = '''  if constexpr (FE) {
    if ((int)threadIdx.x < NW * 32) {
      const int grp = (int)threadIdx.x / WK, q = (int)threadIdx.x % WK;
#pragma unroll
      for (int j = 0; j < NI / 32; j++) {
        const int idx = grp + 32 * j;
        float4 v = r4[q * NI + idx];
#pragma unroll
        for (int o = WK / 2; o > 0; o >>= 1) {
          v.x += __shfl_xor_sync(0xffffffffu, v.x, o); v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
          v.z += __shfl_xor_sync(0xffffffffu, v.z, o); v.w += __shfl_xor_sync(0xffffffffu, v.w, o);
        }
        if (q == 0) {
          const int ln = idx & 31, i = (idx >> 5) % MT, r = (idx >> 5) / MT, tok = 8 * i + 2 * (ln & 3), row = (strip + r) * 16 + (ln >> 2);
          if constexpr (ALN) { v.x *= osc; v.y *= osc; v.z *= osc; v.w *= osc; }   // 2^-k: exact
          if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
          if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }
        }
      }
    }
  } else
  for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {
    float4 v = r4[idx];'''
src = src.replace(old, new)
# code_opt: code bit 25 already maps to OPT 256 through ((c >> 24) & 15) << 7
assert '(((c >> 24) & 15) << 7)' in src

if '--twins' in sys.argv:
    picks = json.loads(sys.argv[sys.argv.index('--twins') + 1])   # {"layer|m": [[mt, st, wk, cs, code], ...]}
    xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
    ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
    have = {tuple(int(v) for v in e) for e in ents}
    by5 = {(e[0], e[1], e[2], e[3], e[5]): e for e in have}
    k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
    cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
    add, nt = [], 0
    for key, lst in picks.items():
        layer, mb = key.split('|')[0], int(key.split('|')[1])
        for mt, st_, wk, cs, code in lst:
            base = by5.get((mt, st_, wk, cs, code))
            assert base, ('no RDX for', key, mt, st_, wk, cs, code)
            tw = base[:5] + (code | FEB,)
            if tw not in have and tw not in add:
                add.append(tw)
            ch = ('rd', mt, st_, wk, cs, code | FEB)
            if ch not in cd[(layer, mb)]:
                cd[(layer, mb)] = list(cd[(layer, mb)]) + [ch]; nt += 1
    src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(f'RDX({t[0]}, {t[1]}, {t[2]}, {t[3]}, {t[4]}, {t[5]})' for t in add), 1)
    k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
    lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
    src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
    print('FE twins', nt, 'RDX +', len(add))
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes')
