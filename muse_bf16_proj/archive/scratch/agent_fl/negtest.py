# negative control: fl with its inline escape records blanked (-1) must fail the escape-column probe rows, with them exact
# (shows the exactness check is sensitive to the escape correction). usage (container): python scratch/agent_fl/negtest.py
import hashlib, sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_fl')
import reference as ref
from flpack import fl_stream, fl_cfg, fl_layout
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
CF = {"qkv_gate": [(16, 1, 1, 4, 0, 12, 0, 2), (16, 1, 2, 2, 1, 12, 0, 2)], "pooler": [(16, 2, 2, 2, 1, 12, 1, 1)], "o": [(16, 4, 1, 4, 1, 12, 0, 1)]}
KBL = {"qkv_gate": 128, "pooler": 128, "o": 16}
fll = " ".join(f"X({c[0]}, {c[1]}, {KBL[l] * c[1] // c[0]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}, {c[6]}, {c[7]}, {c[8] if len(c) > 8 else 0}, {c[9] if len(c) > 9 else 0})" for l, cs in CF.items() for c in cs)
ext = load_inline("fl_neg" + hashlib.md5(fll.encode()).hexdigest()[:8], cpp_sources="void fl_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t base, int64_t cfg);",
                  cuda_sources="#define FL_LIST(X) " + fll + "\n" + open('/work/muse_bf16_proj/src/fl.cu').read(), functions=["fl_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
for layer, cs in CF.items():
    w = W[layer].contiguous(); N, K = w.shape
    comp = sub.compress_bf16(w)
    for c in cs:
        NW, SPC, UPS, R, XM, ESR, SO, OB = c[:8]
        st = fl_stream(comp, NW, SPC, UPS, ESR, SO, c[9] if len(c) > 9 else 0).cuda()
        WPS, NC, G = fl_layout(comp["S"], comp["KB"], NW, SPC, UPS)
        RB, SB, NS = NW * ESR * 4, UPS * NW * 1536, NC // UPS
        blank = st.clone()
        for b in range(G):   # the record block of CTA b
            off = b * (RB + SB) if SO else b * (RB + NS * SB)
            blank[off:off + RB] = 0xFF
        for label, s_ in (("records", st), ("records blanked", blank)):
            m = 8
            x = torch.zeros((m, K), device='cuda')
            for i in range(m): x[i, comp["cols"][i * 5].item()] = 2.0 ** (3 + i % 5)
            x = x.to(torch.bfloat16)
            out = torch.empty((m, N), dtype=torch.bfloat16, device='cuda')
            ext.fl_run(s_, x, out, comp["base"], fl_cfg(*c)); torch.cuda.synchronize()
            r = (x.double() @ w.double().t()).to(torch.bfloat16).double()
            print(f"{layer} fl{c} {label}: max|diff| {float((out.double() - r).abs().max()):.3e}  mismatches {int((out.double() != r).sum())}", flush=True)
