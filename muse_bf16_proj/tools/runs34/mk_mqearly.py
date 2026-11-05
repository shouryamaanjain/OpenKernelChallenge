# exp55 = <src> + mq EARLY (ABL 262144): thread 0 initializes the barriers and issues the first ring of slots (+ the
# escape records) BEFORE the CTA barrier; the producer warp continues with the refills after it. Why: mq issued its
# first copy only after __syncthreads (~0.2-0.35 us after CTA entry, scratch/runs34/rtzy_pdiag_run.py-style clock64
# stamps), while og / dg / wq / wqx issue before the barrier; mq's m=32 loops stream W near the DRAM rate, so the stream
# start moves the end. Twins: pooler m=32 (4,1,8,2,8,1,256) -> 262400, o m=32 (4,1,4,2,4,1,131328) -> 393472 and
# its X3 twin 132352 -> 394496.   python3 scratch/runs34/mk_mqearly.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
a = s.index("namespace mq {"); b = s.index("}  // namespace mq", a)
body = s[a:b]
def sub1(old, new):
    global body
    assert body.count(old) == 1, (body.count(old), old[:90]); body = body.replace(old, new)
SLOT_BODY = '''    const int u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG, sg = sg0 + s;
    if (u >= CF::NSG) mbar_wait(bar_empty + slot * 8, ((u / CF::NSG) - 1) & 1);
    const uint32_t dst = sb + slot * CF::SLOT;
    if (BYTES_) mbar_expect_tx(bar_full + slot * 8, BYTES_); else mbar_arrive(bar_full + slot * 8);
    const uint8_t* src = ILV ? p.w + ((size_t)sg * p.G + blk) * CF::WDATA : p.w + ((size_t)blk * NSQ + sg) * CF::WDATA;
    if (!(ABL & 8)) bulk_g2s(dst, src, CF::WDATA, bar_full + slot * 8, pol);
    if (!(ABL & 2)) {
      if constexpr (ABL & 1024) {
        tma_3d(dst + CF::WSLOT, &xmap3, 0, 0, sg * Q, bar_full + slot * 8);
      } else {
        for (int q = 0; q < Q; q++) tma_2d(dst + CF::WSLOT + q * CF::XT, &xmap, (sg * Q + q) * 64, 0, bar_full + slot * 8);
      }
    }
    if constexpr ((ABL & (4096 | 8192)) != 0) {
      if (s == 0) __nanosleep(((ABL & 4096) ? 250 : 0) + ((ABL & 8192) ? 500 : 0));
    }
'''
old_init = '''  if (threadIdx.x == 0) {
    for (int i = 0; i < NS; i++) { mbar_init(bar_full + i * 8, 1); mbar_init(bar_empty + i * 8, CF::UPS); }
    mbar_init(bar_rcv, 1);
    mbar_init(bar_rec, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (S > 1) mbar_expect_tx(bar_rcv, (uint32_t)((S - 1) * (own1 - own0) * 8 * MT * 4));
  }
  __syncthreads();
'''
new_init = '''  constexpr bool EARLY = ABL & 262144;   // mk_mqearly.py: first ring issued by thread 0 before the CTA barrier
  constexpr uint32_t BYTES_ = ((ABL & 8) ? 0 : CF::WDATA) + ((ABL & 2) ? 0 : CF::XSLOT);
  auto issue_slot = [&](const int s, const uint64_t pol) {
''' + SLOT_BODY + '''  };
  const int s_early = EARLY ? (nsl < CF::NG * CF::NSG ? nsl : CF::NG * CF::NSG) : 0;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NS; i++) { mbar_init(bar_full + i * 8, 1); mbar_init(bar_empty + i * 8, CF::UPS); }
    mbar_init(bar_rcv, 1);
    mbar_init(bar_rec, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (S > 1) mbar_expect_tx(bar_rcv, (uint32_t)((S - 1) * (own1 - own0) * 8 * MT * 4));
    if constexpr (EARLY) {
      uint64_t pol0; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol0));
      if (CF::ESC) {
        mbar_expect_tx(bar_rec, CF::C * CF::MAXR * 4);
        bulk_g2s(sb + CF::OFF_CORR, (const uint8_t*)p.esc + (size_t)blockIdx.x * CF::C * CF::MAXR * 4, CF::C * CF::MAXR * 4, bar_rec, pol0);
      }
      for (int s = 0; s < s_early; s++) issue_slot(s, pol0);
    }
  }
  __syncthreads();
'''
sub1("      if (CF::ESC) {\n        mbar_expect_tx(bar_rec, CF::C * CF::MAXR * 4);",
     "      if (CF::ESC && !EARLY) {\n        mbar_expect_tx(bar_rec, CF::C * CF::MAXR * 4);")
sub1("      for (int s = 0; s < nsl; s++) {\n        const int u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG, sg = sg0 + s;",
     "      if constexpr (EARLY) { for (int s = s_early; s < nsl; s++) issue_slot(s, pol); }\n      else for (int s = 0; s < nsl; s++) {\n        const int u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG, sg = sg0 + s;")
sub1(old_init, new_init)
s = s[:a] + body + s[b:]
first = s.index("#define MQ_LIST(X) ")
line_end = s.index("\n", first)
s = s[:line_end] + " X(4, 1, 8, 2, 8, 1, 262400, 1) X(4, 1, 4, 2, 4, 1, 393472, 1) X(4, 1, 4, 2, 4, 1, 394496, 1)" + s[line_end:]
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
for k, c in [(('pooler', 32), ('mq', 4, 1, 8, 2, 8, 1, 262400)), (('o', 32), ('mq', 4, 1, 4, 2, 4, 1, 393472)), (('o', 32), ('mq', 4, 1, 4, 2, 4, 1, 394496))]:
    if c not in cd[k]: cd[k] = list(cd[k]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
i = s.index("\nTUNE_MARGIN = "); j = s.index("\n", i + 1)
s = s[:j] + "; exp55: + mq EARLY twins (mk_mqearly.py)" + s[j:]
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'pooler m=32:', cd[('pooler', 32)], 'o m=32:', cd[('o', 32)])
