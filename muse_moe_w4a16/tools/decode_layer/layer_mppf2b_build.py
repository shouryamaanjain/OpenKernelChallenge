"""Compile (CPU only, no GPU lock) the MPPF2=K A-path builds of scratch/layer_mppf2b.py. usage: MUSE_MPPF2=2 python ..."""
import os, sys, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
spec = importlib.util.spec_from_file_location("lay", "/work/muse_moe_w4a16/scratch/layer_mppf2b.py")
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
L._load()
for b in (8, 16):
    L._moe_mod(b)
print("built MPPF2=%d stat=%d" % (L._MPPF2, L._MPPF2_STAT), flush=True)
