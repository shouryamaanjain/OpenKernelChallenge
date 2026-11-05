"""D1_RTE: per-E D1K knobs chosen at run time (E = this call's distinct local experts, known on the device after the
routing): E <= D1_RTE uses (D1_PERMLO, D1_NSTAT), larger E uses (D1_PERM, D1_NSTATHI). H200 Nov 3 (sub_d1ab22): PERM=1
wins at E=2 (+1.4%) and loses a little at E>=3; NSTAT=9 wins at E>=3 (+1.5..+2.8%) and loses at E=2 (all of phase 0
static). Defaults (D1_RTE 0, PERMLO = PERM, NSTATHI = NSTAT) leave the kernel unchanged. Needs patch_d1pair (NSTAT).
usage: python tools/patch_d1rt.py in.py out.py"""
import sys
src = open(sys.argv[1]).read()


def rep(a, b, n=1):
    global src
    assert src.count(a) == n, (a, src.count(a))
    src = src.replace(a, b)


rep("""__device__ __forceinline__ void unit_dec(int q, int E, int& kind, int& k, int& mt) {""",
    """#ifndef D1_RTE
#define D1_RTE 0  // calls with E <= D1_RTE local experts take the low-E knob values (D1_PERMLO, D1_NSTAT)
#endif
#ifndef D1_PERMLO
#define D1_PERMLO D1_PERM
#endif
#ifndef D1_NSTATHI
#define D1_NSTATHI D1_NSTAT
#endif
__device__ __forceinline__ void unit_dec(int q, int E, int& kind, int& k, int& mt) {""")
rep("""  if (q < 512 * E) { kind = 1; k = q >> 9; mt = q & 511; mt = (mt & 256) | ((mt * D1_PERM) & 255); }
  else { const int j = q - 512 * E; kind = 2; k = j >> 8; mt = (j * D1_PERM) & 255; }""",
    """  const int perm = E <= D1_RTE ? D1_PERMLO : D1_PERM;
  if (q < 512 * E) { kind = 1; k = q >> 9; mt = q & 511; mt = (mt & 256) | ((mt * perm) & 255); }
  else { const int j = q - 512 * E; kind = 2; k = j >> 8; mt = (j * perm) & 255; }""")
rep("""      if (U > D1_NSTAT * G) {""", """      const int nstat = E <= D1_RTE ? D1_NSTAT : D1_NSTATHI;  // D1_RTE: static entries per CTA by E
      if (U > nstat * G) {""")
rep("""        if (t < D1_NSTAT) {""", """        if (t < nstat) {""")
rep("""          q = D1_NSTAT * G + cq0;  // the oldest claim""", """          q = nstat * G + cq0;  // the oldest claim""")
rep("""          q = D1_NSTAT * G + atomicAdd(claim, 1);""", """          q = nstat * G + atomicAdd(claim, 1);""")
# D1_ENDXHI: the end zone (last ENDX x G units claimed just in time) for E > D1_RTE (default: D1_ENDX everywhere)
rep("""          if (q >= U - D1_ENDX * G) {""", """          if (q >= U - (E <= D1_RTE ? D1_ENDX : D1_ENDXHI) * G) {  // D1_RTE: end zone by E""")
rep("""            if (q < U - D1_ENDX * G) { cq0 = atomicAdd(claim, 1); npend = 1; }""",
    """            if (q < U - (E <= D1_RTE ? D1_ENDX : D1_ENDXHI) * G) { cq0 = atomicAdd(claim, 1); npend = 1; }""")
rep("""#ifndef D1_NSTATHI
#define D1_NSTATHI D1_NSTAT
#endif""", """#ifndef D1_NSTATHI
#define D1_NSTATHI D1_NSTAT
#endif
#ifndef D1_ENDXHI
#define D1_ENDXHI D1_ENDX
#endif""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
