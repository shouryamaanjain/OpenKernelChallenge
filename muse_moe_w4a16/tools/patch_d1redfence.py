"""D1_REDFENCE: D1K's reducer warp fences its stores once, when it reaches the end marker of its last unit.

The reducer publishes inter / z / the per-m-tile sums of squares (ssp) with plain stores and the combine polls them
(sentinels) from other CTAs. Today's SFIN experiment on the W path (sub_xlab103: a sentinel-polled final with no fence
ended 6.6-20 us after the last writer, the fenced barrier version 4-10 us) says plain stores of an SM that goes on
polling can stay unseen for a long time. With D1_REDFENCE the reducer executes one __threadfence() right after its
last unit (on the end marker, once per CTA: no weight stream left), pushing its last z / ssp stores out before its
CTA's own combine starts polling. -DD1_REDFENCE. Applies to dev/d1k.py (D1K_CUDA) or a hybrid file's _D1K_CUDA.
usage: python tools/patch_d1redfence.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
key = '_D1K_CUDA = r"""' if '_D1K_CUDA = r"""' in full else 'D1K_CUDA = r"""'
_a = full.index(key) + len(key)
_b = full.index('"""', _a)
src = full[_a:_b]
old = """      if (q < 0) {
        if (lane == 0 && warp == W_RED) TR(13);"""
assert src.count(old) == 1, src.count(old)
src = src.replace(old, """      if (q < 0) {
#ifdef D1_REDFENCE
        __threadfence();  // D1_REDFENCE: this warp's last inter / z / ssp stores performed GPU-wide now
#endif
        if (lane == 0 && warp == W_RED) TR(13);""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
