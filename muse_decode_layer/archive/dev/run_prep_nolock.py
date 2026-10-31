"""Run a layer file's prepare() (and any probe inside it) without taking the GPU lock (smoke tests only: no timing that
matters). usage: python dev/run_prep_nolock.py file.py"""
import os, sys, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
spec = importlib.util.spec_from_file_location("sub", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.prepare(w)
