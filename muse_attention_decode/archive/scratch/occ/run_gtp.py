import sys, torch
sys.path.insert(0, "scratch/occ")
from torch.utils.cpp_extension import load_inline
from occ_src import gtp_report
gtp_report(torch, load_inline, lambda *a: print(*a, flush=True), name="okc_gtp23_local8")
