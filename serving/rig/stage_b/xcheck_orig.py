"""Cross-check: the unmodified kernel-track replica (wgsrep_orig.py = muse_moe_w4a16/bench/wgsrep.py without its
internal lock) at the settings of its recorded numbers (KT/RESEARCH.md:2327-2338: static, 4 WGs, cycles per 36 KB
stage: N16 1625, N64 2377; wgmma only N64 2049). Run under the caller's flock."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(HERE, "build"))
sys.path.insert(0, HERE)
import wgsrep_orig as W

if __name__ == "__main__":
    for ntt, mode in [(8, 0), (8, 2), (2, 0)]:
        vals = [W.measure(W.mod(NTT=ntt, MODE=mode, NWG=4), reps=1) for _ in range(7)]
        vals.sort()
        print(f"orig N{8 * ntt} MODE {mode} NWG 4: cycles/stage median {vals[3]:.0f} [{vals[0]:.0f}-{vals[-1]:.0f}]", flush=True)
