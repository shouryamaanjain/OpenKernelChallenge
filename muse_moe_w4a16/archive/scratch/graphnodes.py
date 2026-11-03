"""Count the nodes of each scored shape's captured kernel_fn graph (an extra memset / copy node costs launch latency
the judge does not subtract)."""
import importlib.util, json, os, sys
import torch
sys.path.insert(0, "/work/muse_moe_w4a16")
ref = __import__("reference")
spec = importlib.util.spec_from_file_location("sub", os.path.abspath(sys.argv[1]))
m = importlib.util.module_from_spec(spec); sys.modules["sub"] = m; spec.loader.exec_module(m)
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = m.prepare(w)
torch.cuda.synchronize()
for bs in (1, 8, 16, 32, 128, 256):
    d = ref.generate_input(bs, "ep8", 4242, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            m.kernel_fn(d, st)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g):
        out = m.kernel_fn(d, st)
    torch.cuda.synchronize()
    g.replay(); torch.cuda.synchronize()
    try:
        import cuda.bindings.runtime as rt  # noqa
    except Exception:
        rt = None
    # node count via the raw cudaGraph_t: torch exposes raw_cuda_graph() in recent versions
    n = None
    try:
        import ctypes
        lib = ctypes.CDLL("libcudart.so")
        gp = ctypes.c_void_p(g.raw_cuda_graph())
        cnt = ctypes.c_size_t(0)
        rc = lib.cudaGraphGetNodes(gp, None, ctypes.byref(cnt))
        n = (rc, cnt.value)
        nodes = (ctypes.c_void_p * cnt.value)()
        lib.cudaGraphGetNodes(gp, nodes, ctypes.byref(cnt))
        types = []
        for i in range(cnt.value):
            t = ctypes.c_int(0)
            lib.cudaGraphNodeGetType(ctypes.c_void_p(nodes[i]), ctypes.byref(t))
            types.append(t.value)
        n = (rc, cnt.value, types)
    except Exception as e:
        n = repr(e)
    print("bs", bs, "graph nodes (rc, count, types: 0=kernel 1=memcpy 2=memset)", n, flush=True)
