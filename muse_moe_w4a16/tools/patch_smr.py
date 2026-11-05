"""Patch a hybrid submission's external WGS kernel with OKC_SMR (off unless -DOKC_SMR=1 or the third argument): the
producer warps become a full warpgroup (warps NW .. NW + 3; the ones without a role exit) that gives registers back with
setmaxnreg.dec (OKC_SMRP per thread), and the four consumer warpgroups take them with setmaxnreg.inc (OKC_SMRC).

Why: 18 warps per CTA (5 on two SM sub-partitions) cap every thread at 96 registers, and at that cap ptxas cannot keep
more than one RS-wgmma commit group in flight (C7511 in tools/patch_wgsw2.py variants): decode and tensor work of the
N >= 16 stages run mostly serialized (H200 stage times N16 1.12 / N32 1.26 / N64 1.63 us vs 1.03 at N8 = DRAM rate).
setmaxnreg.inc only takes registers that setmaxnreg.dec gave back in the same CTA (the launch allocates 96 x 640):
512 x (OKC_SMRC - 96) <= 128 x (96 - OKC_SMRP), so 112 with OKC_SMRP <= 32 (120 hangs: the inc never completes).
usage: python tools/patch_smr.py in.py out.py [default] [consumer regs] [producer regs]"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 0
rc = int(sys.argv[4]) if len(sys.argv) > 4 else 112
rp = int(sys.argv[5]) if len(sys.argv) > 5 else 32
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_MS1\n#define OKC_MS1 1\n",
    "#ifndef OKC_SMR\n#define OKC_SMR %d  // WGS: a full producer warpgroup gives registers to the consumers (tools/patch_smr.py)\n#endif\n"
    "#ifndef OKC_SMRC\n#define OKC_SMRC %d\n#endif\n#ifndef OKC_SMRP\n#define OKC_SMRP %d\n#endif\n"
    "#ifndef OKC_MS1\n#define OKC_MS1 1\n" % (dflt, rc, rp))
rep("constexpr int NTL = NT + (OKC_WGS ? (OKC_XREL ? 96 : 64) : OKC_WS ? 32 : 0);",
    "constexpr int NTLA = NT + (OKC_WGS ? (OKC_XREL ? 96 : 64) : OKC_WS ? 32 : 0);  // threads with a role\n"
    "constexpr int NTL = (OKC_WGS && OKC_SMR) ? NT + 128 : NTLA;  // launched (SMR: the producers fill a warpgroup)")
rep('#define WS_JOIN() asm volatile("bar.sync 2, %0;\\n" ::"n"(NTL - ((OKC_WGS && OKC_XFAST) ? 32 : 0)) : "memory")',
    '#define WS_JOIN() asm volatile("bar.sync 2, %0;\\n" ::"n"(NTLA - ((OKC_WGS && OKC_XFAST) ? 32 : 0)) : "memory")')
rep("""#if OKC_WGS
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));""",
    """#if OKC_WGS
  if (tid >= NT) {
#if OKC_SMR
    // the producer warpgroup (all four warps, aligned) hands registers back; warps without a role leave
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\\n" ::"n"(OKC_SMRP));
    if (tid >= NTLA) return;
#endif
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));""")
rep("""    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif""", """    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#if OKC_SMR
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\\n" ::"n"(OKC_SMRC));  // the four consumer warpgroups
#endif
#endif""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_SMR =", dflt, "consumer", rc, "producer", rp)
