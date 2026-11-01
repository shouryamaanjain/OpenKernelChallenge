# BQ timeline (probe_bqtl build, H100): per-CTA globaltimer stamps relative to the earliest CTA start, read flush cold.
import importlib.util, sys, torch, statistics
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
flush = torch.ones(256 << 20, dtype=torch.uint8, device="cuda"); fs = torch.zeros(1, dtype=torch.int64, device="cuda")
B1 = 137447342193; BQB = 1 << 24; U2L = (1 << 52) | (1 << 53)
for m, ch in ((1, ('rd', 1, 1, 16, 1, B1 | BQB | U2L)), (8, ('rd', 1, 1, 16, 1, B1 | BQB | U2L)), (16, ('rd', 2, 1, 16, 1, B1 | BQB | U2L))):
    plan = st["plans"][('qkv_gate', ch)]
    off = 132 * 16 * 16 + 132 * 32 + 12 * 256 + 16
    x = torch.randn(m, 8192, device='cuda').to(torch.bfloat16)
    out = torch.empty(m, 2304, device='cuda', dtype=torch.bfloat16)
    rows = []
    for rep in range(30):
        fs.copy_(flush.view(torch.int64).sum(dim=0, keepdim=True))
        plan[off:off + 132 * 16].zero_()
        M._run(st, 'qkv_gate', ch, x, out); torch.cuda.synchronize()
        t = plan[off:off + 132 * 16].view(torch.int64).view(132, 8).cpu().double()
        t0 = t[:, 0].min()
        rel = (t - t0) / 1e3
        lastc = rel[:, 4][t[:, 4] > 0]
        rows.append((float(rel[:, 1].median()), float(rel[:, 1].max()), float(rel[:, 2].median()), float(rel[:, 3].median()), float(rel[:, 3].max()),
                     float(lastc.max()) if len(lastc) else -1, float(rel[:, 5].median()), float(rel[:, 5].max())))
    med = [statistics.median(r[i] for r in rows) for i in range(8)]
    print(f"qkv m={m} BQ u2l (us from first CTA start, median of 30 cold runs): loop end med {med[0]:.2f} max {med[1]:.2f} | "
          f"combine past bar.sync med {med[2]:.2f} | past atom med {med[3]:.2f} max {med[4]:.2f} | last convert done max {med[5]:.2f} | "
          f"CTA end med {med[6]:.2f} max {med[7]:.2f}", flush=True)
