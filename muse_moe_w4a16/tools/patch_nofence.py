"""Patch a hybrid submission's external WGS kernel with OKC_NOFENCE (off unless -DOKC_NOFENCE=1 or the third argument):
drop the fence.acq_rel.gpu before a split unit's read-back of the summed partials (wgs_flush, finisher side).

Why it is safe: the other shares' partials are red.add'ed before their count update with release semantics
(red.release.gpu, or atom.acq_rel.gpu on the last-arriver path); the finisher's thread 0 observes the complete count
with an acquire at GPU scope (ld.acquire.gpu poll or atom.acq_rel.gpu), and the warpgroup barrier (bar.sync) that
follows orders every finisher thread after that acquire, so causality order (transitive in the PTX memory model)
already makes the partial sums visible to the read-back (__ldcg, L2). The extra GPU-scope fence only costs the
warpgroup a full fence under the weight stream (~0.9 us per split unit on the H200).
usage: python tools/patch_nofence.py in.py out.py [default]"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 0
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_MS1\n#define OKC_MS1 1\n",
    "#ifndef OKC_NOFENCE\n#define OKC_NOFENCE %d  // WGS: no fence before a split unit's read-back (tools/patch_nofence.py)\n#endif\n"
    "#ifndef OKC_MS1\n#define OKC_MS1 1\n" % dflt)
rep("""  if (!last) return;
  }
  asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;""",
    """  if (!last) return;
  }
  // (NOFENCE: thread 0's GPU-scope acquire of the complete count + the warpgroup barrier above already order the
  // partials' red.adds before this read-back)
  if (!OKC_NOFENCE) asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_NOFENCE =", dflt)
