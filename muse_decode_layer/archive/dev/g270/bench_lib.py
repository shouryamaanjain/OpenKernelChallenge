"""deep_gemm / flashinfer BF16 GEMMs vs the layer's pins (judge-style graph replays, 256 MB flush, interleaved)"""
import os, sys, statistics, fcntl, importlib.util, torch
sys.path.insert(0, "/work/muse_decode_layer")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1])
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
GEMMS = (sys.argv[2] if len(sys.argv) > 2 else "qkv,o,unp,pr").split(",")
TS = [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "128,256").split(",")]
REPS = int(os.environ.get("REPS", "16"))
dev = "cuda"
import deep_gemm, flashinfer.gemm as fg
ext = L._load()
lt_ws = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
SH = {"qkv": (L.QKV_N, 8192), "o": (8192, 1024), "unp": (8192, 4096), "pr": (4608, 8192)}
ODT = {"qkv": torch.bfloat16, "o": torch.bfloat16, "unp": torch.bfloat16, "pr": torch.float32}
lk = open("/work/.gpu.lock", "w")
for nm in GEMMS:
    N, K = SH[nm]
    w = (torch.randn((N, K), device=dev) * 0.02).to(torch.bfloat16); wT = w.t().contiguous()
    for T in TS:
        x = torch.randn((T, K), device=dev).to(torch.bfloat16)
        ref = torch.mm(x.float(), w.float().t())
        cands = []
        for L_, cfg in L._LT_CANDS.get((nm, T), [])[:2]:
            ct = torch.tensor(list(cfg) + [0], dtype=torch.int64)
            o = torch.empty((T, N), dtype=ODT[nm], device=dev)
            cands.append((f"pin{L_}", (lambda L_=L_, ct=ct, o=o: ext.lts_run(x, wT if L_ & 1 else w, o, ct, lt_ws, L_)), o))
        o = torch.empty((T, N), dtype=ODT[nm], device=dev)
        cands.append(("deep_gemm_nt", (lambda o=o: deep_gemm.bf16_gemm_nt(x, w, o)), o))
        if ODT[nm] == torch.bfloat16:
            for be in ("cudnn", "cutlass", "cute-dsl", "tgv", "cublaslt"):
                o = torch.empty((T, N), dtype=torch.bfloat16, device=dev)
                cands.append((f"fi_{be}", (lambda o=o, be=be: fg.mm_bf16(x, wT, out=o, backend=be)), o))
        else:
            for be in ("cudnn", "cutlass", "cublaslt"):
                o = torch.empty((T, N), dtype=torch.float32, device=dev)
                cands.append((f"fi_{be}", (lambda o=o, be=be: fg.mm_bf16(x, wT, out=o, out_dtype=torch.float32, backend=be)), o))
        graphs = []
        for lab, f, o in cands:
            try:
                f(); torch.cuda.synchronize()
                err = ((o.float() - ref).norm() / ref.norm()).item()
                if not err < 1e-2:
                    print(f"  {nm} T={T} {lab}: BAD err {err:.2e}", flush=True); continue
                s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_):
                    f(); f()
                torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    f()
                graphs.append((lab, gr))
            except Exception as e:
                print(f"  {nm} T={T} {lab}: FAIL {str(e)[:160]}", flush=True)
        fcntl.flock(lk, fcntl.LOCK_EX)
        ts = {lab: [] for lab, _ in graphs}
        for r in range(REPS):
            for lab, gr in (graphs if r % 2 == 0 else list(reversed(graphs))):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b.record(); ts[lab].append((a, b))
        torch.cuda.synchronize()
        fcntl.flock(lk, fcntl.LOCK_UN)
        med = {lab: statistics.median(a.elapsed_time(b) for a, b in v) * 1e3 for lab, v in ts.items()}
        best = min(v for k, v in med.items() if k.startswith("pin"))
        print(f"== {nm} T={T}: " + "  ".join(f"{k} {v:.1f}" for k, v in sorted(med.items(), key=lambda kv: kv[1])) + f"  (best pin {best:.1f})", flush=True)
