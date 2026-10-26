"""v129 = v124 + L2 streaming policy for the cuBLAS(Lt) GEMMs' weights at T > 32: an access policy window
(hitProp = missProp = cudaAccessPropertyStreaming) on the stream around each pinned-config / cuBLAS GEMM, covering the
weight tensor. H100 microbenchmark (dev/l2/l2keep2.py): data written with plain stores survives a 138 MB evict_first
TMA stream in L2 (24 MB read 4.1 us vs cold 6.4), but cuBLAS streams its weights with the normal policy, evicting
boundary1's s1 (dirty: written back during the pooler GEMM, re-read from DRAM by boundary2) and the moe kernel's dirty
scratch (written back during the unpooler GEMM; v91 notes: in-layer vs standalone pr +7.4, unp +6.7 us at T=256).
Knob: MUSE_APW (1 = on)."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v124.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v129.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v129"
src = open(SRC).read()


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:120])
    return s.replace(old, new)


FN = r'''
// L2 access policy window on the current stream (captured into the following kernel nodes): accesses to [w, w + bytes)
// stream through L2 (evict-first); on = 0 clears it.
void set_apw(torch::Tensor w, int64_t on) {
    static size_t mx = 0;
    if (!mx) { int v = 0; cudaDeviceGetAttribute(&v, cudaDevAttrMaxAccessPolicyWindowSize, w.device().index()); mx = (size_t)v; }
    cudaStreamAttrValue a;
    memset(&a, 0, sizeof(a));
    if (on && mx) {
        a.accessPolicyWindow.base_ptr = w.data_ptr();
        a.accessPolicyWindow.num_bytes = std::min((size_t)w.numel() * w.element_size(), mx);
        a.accessPolicyWindow.hitRatio = 1.0f;
        a.accessPolicyWindow.hitProp = cudaAccessPropertyStreaming;
        a.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    } else {
        a.accessPolicyWindow.base_ptr = nullptr;
        a.accessPolicyWindow.num_bytes = 0;
        a.accessPolicyWindow.hitRatio = 0.f;
        a.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
        a.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    }
    cudaStreamSetAttribute(at::cuda::getCurrentCUDAStream(), cudaStreamAttributeAccessPolicyWindow, &a);
}
'''
anchor = "void boundary1(torch::Tensor a, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gain,\n               torch::Tensor s_out, torch::Tensor h_out) {"
i = src.index(anchor)
src = src[:i] + FN.lstrip("\n") + "\n" + src[i:]
src = rep(src, '''"boundary_mc", "bnd4", "lts_run"],''', '''"boundary_mc", "bnd4", "lts_run", "set_apw"],''')
# declaration (CPP_SRC): after the bnd4 declaration
src = rep(src, """void bnd4(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc);
\"\"\"""", """void bnd4(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,
          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc);
void set_apw(torch::Tensor w, int64_t on);
\"\"\"""")
src = rep(src, '''    ch = st["lt"].get((name, x.shape[0]))
    w = st[_LT_W[name]]
    if ch is None:
        if out.dtype == torch.float32:
            torch.mm(x, w.t(), out_dtype=torch.float32, out=out)
        else:
            torch.mm(x, w.t(), out=out)
        return out
    layout, cfg = ch
    _load().lts_run(x, st[_LT_W[name] + "_T"] if layout & 1 else w, out, cfg, st["lt_ws"], layout)
    return out''', '''    ch = st["lt"].get((name, x.shape[0]))
    w = st[_LT_W[name]]
    if ch is None:
        if _APW:
            _load().set_apw(w, 1)
        if out.dtype == torch.float32:
            torch.mm(x, w.t(), out_dtype=torch.float32, out=out)
        else:
            torch.mm(x, w.t(), out=out)
        if _APW:
            _load().set_apw(w, 0)
        return out
    layout, cfg = ch
    wl = st[_LT_W[name] + "_T"] if layout & 1 else w
    if _APW:   # stream the weights through L2 evict-first: keep the layer's dirty activations resident
        _load().set_apw(wl, 1)
    _load().lts_run(x, wl, out, cfg, st["lt_ws"], layout)
    if _APW:
        _load().set_apw(wl, 0)
    return out''')
src = rep(src, "_ODELAY = 0   #", "_APW = int(os.environ.get(\"MUSE_APW\", \"1\"))   # T > 32 GEMMs: weights stream through L2 evict-first (access policy window)\n_ODELAY = 0   #")
src = re.sub(r'"muse_layer_v124(_attn|_moe|_pj)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
