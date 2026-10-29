import sys
sys.path.insert(0, "/work/muse_decode_layer/dev/mk")
import skel
skel.skel_main(name="mk_skel3", spins=(0, 80), caps=(3, 4, 0), modes=(0,), shapes=(("d1", None), ("v1", skel.PH_MB_V1)))
