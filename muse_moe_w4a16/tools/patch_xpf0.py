"""Patch the external WGS kernel with OKC_XPF0 (off unless -DOKC_XPF0=1): right after griddepcontrol.wait, every CTA
issues L2 prefetches for its 1/G share of x (M x 8 KB: 2 MB at bs 256), so phase A's gather (each CTA copies its share
of the jobs' token rows into xA, ~3 us after the start, before any weight TMA) reads x from L2 instead of DRAM.
Builds without the flag are unchanged.  usage: python tools/patch_xpf0.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\nCUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n", "#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n#ifndef OKC_XPF0\n#define OKC_XPF0 0\n#endif\n")
rep("""  asm volatile("griddepcontrol.wait;\\n" ::: "memory");
#if OKC_WS
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif""", """  asm volatile("griddepcontrol.wait;\\n" ::: "memory");
#if OKC_XPF0
  {  // x into L2 now (this CTA's 1/G share, 128-B lines): the gather after the routing reads it from L2
    const size_t xb = (size_t)p.M * HD * 2, per = ((xb + gridDim.x - 1) / gridDim.x + 127) & ~(size_t)127;
    const char* xc = reinterpret_cast<const char*>(p.x);
    for (size_t o = (size_t)blockIdx.x * per + (size_t)tid * 128; o < min(xb, (size_t)(blockIdx.x + 1) * per);
         o += (size_t)blockDim.x * 128)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(xc + o));
  }
#endif
#if OKC_WS
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif""")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
