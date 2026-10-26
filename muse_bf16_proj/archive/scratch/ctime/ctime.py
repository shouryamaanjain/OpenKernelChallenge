# per-file nvcc compile time with the submission's flags (no GPU needed); runs the files in parallel
import os, subprocess, time, sys, concurrent.futures as cf
from torch.utils.cpp_extension import include_paths
root = '/work/muse_bf16_proj/src/'
files = sys.argv[1].split(',') if len(sys.argv) > 1 else ['sk15', 'sk16', 'mk', 'rt14', 'wg', 'sk18', 'rt2', 'dg', 'rtw', 'cg', 'ok', 'lts', 'rd', 'wq', 'ol', 'rrc', 'r8']
flags = sys.argv[2].split() if len(sys.argv) > 2 else ["-DMK_MORE", "-DRD_MORE", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_KUC", "-DRD_SMALLM", "-DRD_ESR=16", "-DRRC_POST"]
inc = sum((["-I", p] for p in include_paths(device_type='cuda')), [])
import sysconfig
inc += ["-I", sysconfig.get_paths()["include"]]
out = '/tmp/ctime'; os.makedirs(out, exist_ok=True)
def one(f):
    t0 = time.time()
    r = subprocess.run(["nvcc", "-c", root + f + ".cu", "-o", f"{out}/{f}.o", "-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20",
                        "-DTORCH_EXTENSION_NAME=x", "-D_GLIBCXX_USE_CXX11_ABI=1", "--expt-relaxed-constexpr", "-Xcompiler", "-fPIC"] + flags + inc,
                       capture_output=True, text=True)
    return f, time.time() - t0, r.returncode, r.stderr[-300:]
with cf.ThreadPoolExecutor(16) as ex:
    for f, t, rc, err in ex.map(one, files):
        print(f"{f:6s} {t:6.1f}s rc={rc}" + ("" if rc == 0 else " " + err.replace(chr(10), ' ')[:200]), flush=True)
