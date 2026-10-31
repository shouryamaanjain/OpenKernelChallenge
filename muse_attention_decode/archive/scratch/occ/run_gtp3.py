import sys, torch
sys.path.insert(0, "scratch/occ")
from torch.utils.cpp_extension import load_inline
import occ_src
occ_src.CONFIGS = occ_src.CONFIGS3
occ_src.gtp_report(torch, load_inline, lambda *a: print(*a, flush=True), name="okc_gtp23_local9")
