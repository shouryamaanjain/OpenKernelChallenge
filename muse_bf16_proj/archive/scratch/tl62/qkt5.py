"""per-CTA stamps of the T = 1 / 8 qkv rd kernel (globaltimer, smid): cold (flushed) and warm replays."""
import sys, importlib.util, statistics as S, collections
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import run as H
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
st = L.prepare(w)
U = L._uk_mod()
for T, q in ((1, 0), (1, 1), (1, 8), (8, 0), (8, 5), (8, 13)):
    L._QCL = q
    x = (torch.randn(T, 8192, device="cuda") * 0.5).to(torch.bfloat16)
    o = torch.zeros(T, 2304, device="cuda", dtype=torch.bfloat16)
    g = torch.cuda.CUDAGraph()
    L._uk_qkv(st, x, o); torch.cuda.synchronize()
    with torch.cuda.graph(g):
        L._uk_qkv(st, x, o)
    ncta = 1152 if q & 8 else 576 if q else 144
    for mode in ("cold", "warm"):
        ends, spans = [], collections.defaultdict(list)
        for r in range(30):
            if mode == "cold": H.flush_l2()
            else: g.replay()
            g.replay(); torch.cuda.synchronize()
            tl = U.rd_tl_get(ncta * 8).view(ncta, 8)
            t0 = int(tl[:, 0].min())
            e = (tl[:, 4] - t0).float() / 1e3; s0 = (tl[:, 0] - t0).float() / 1e3; s1 = (tl[:, 1] - t0).float() / 1e3; s3 = (tl[:, 3] - t0).float() / 1e3
            sm = tl[:, 7]
            cnt = collections.Counter(sm.tolist())
            dbl = torch.tensor([cnt[int(v)] > 1 for v in sm.tolist()])
            ends.append(float(e.max()))
            spans["start_max"].append(float(s0.max()))
            spans["unit1_med"].append(float(s1.median()))
            spans["end_med"].append(float(e.median()))
            spans["end_single_max"].append(float(e[~dbl].max()) if (~dbl).any() else 0.0)
            spans["end_multi_med"].append(float(e[dbl].median()) if dbl.any() else 0.0)
            spans["end_multi_max"].append(float(e[dbl].max()) if dbl.any() else 0.0)
            spans["nSM_multi"].append(float(sum(1 for v in cnt.values() if v > 1)))
            spans["maxper_SM"].append(float(max(cnt.values())))
        print(f"T{T} QCL{q} {mode}: end max med {S.median(ends):.2f} | " + " ".join(f"{k} {S.median(v):.2f}" for k, v in spans.items()), flush=True)
