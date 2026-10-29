import sys, torch
sys.path.insert(0, "/work/muse_decode_layer/dev/mk"); sys.path.insert(0, "/work/muse_decode_layer/dev/mb")
import qprobe, skel
from torch.utils.cpp_extension import load_inline
qm = load_inline("qprobe_mb2", cpp_sources=qprobe.QP_CPP, cuda_sources=qprobe.QP_SRC, functions=["qp_run", "qp_res"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
bpc = 4 << 20
buf = torch.empty(130 * bpc + (1 << 20), dtype=torch.uint8, device="cuda"); buf.fill_(1)
chase = torch.zeros(16 * 64 + 64, dtype=torch.int64, device="cuda")
for rnd in range(2):
    for slot, ns in ((36864, 1), (8192, 6), (16384, 3)):
        out = []
        for rep in range(5):
            qm.qp_run(buf, bpc - bpc % slot, ns, slot, 25, 0, chase, 16, 130); torch.cuda.synchronize(); out.append(qm.qp_res(130))
        span = sorted(o[0] for o in out)[2]
        print("QP %5d x %d: %.2f TB/s" % (slot, ns, 130 * (bpc - bpc % slot) / span / 1e6), flush=True)
    import os
    os.environ["SK_ONLY_STREAM"] = "1"
    skel.skel_main(name="mk_skel2")
