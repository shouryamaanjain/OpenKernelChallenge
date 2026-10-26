# Compare per-CTA timelines with and without the L2 flush (is the merge tail instruction-fetch bound?)
import importlib.util, sys, torch, statistics
spec = importlib.util.spec_from_file_location("probe1", "/work/muse_attention_decode/scratch/probe4_noauto.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
