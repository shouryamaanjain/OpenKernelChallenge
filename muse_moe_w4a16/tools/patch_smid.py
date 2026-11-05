"""SMID (diagnostics, OKC_DEBUG builds only): stamp each CTA's SM id into dbg2 slot 11, so a lab can tell whether the
late phase-A CTAs are the H200's slow-SM class (fast class under an all-SM stream: SM ids 32-43, 78-87, 126, 127).
usage: python tools/patch_smid.py in.py out.py   (then scratch/xlab_smid.py adds the lab's print)"""
import sys
full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]
old = """  asm volatile("griddepcontrol.wait;\\n" ::: "memory");"""
assert src.count(old) == 1
src = src.replace(old, old + """
  if (OKC_DEBUG && tid == 0 && p.dbg) {  // SMID: this CTA's SM (dbg2 slot 11; a value, not a time)
    unsigned smid_v;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_v));
    p.dbg[gridDim.x * 8 + blockIdx.x * 32 + 11] = smid_v;
  }""")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
