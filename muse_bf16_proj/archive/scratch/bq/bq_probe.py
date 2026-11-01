# Is the 144-CTA qkv rd kernel paying for its 12 doubled SMs? Time the qkv m=1/8 rd picks on all 2304 rows (144 CTAs)
# vs the first 2112 rows (132 CTAs, 1 per SM; 8.3% less work) and the first 2048 rows (128 CTAs), cold and warm L2.
# If 132 CTAs are much more than 8.3% faster, a balanced 132-CTA design pays.
# usage (container): python scratch/bq/bq_probe.py <sub.py>
import importlib.util, sys, torch, statistics
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
ext = M._get_ext()
w = W["qkv_gate"]
flush = torch.empty(256 << 20, dtype=torch.uint8, device='cuda')
def mkg(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def tm(g, cold, reps=300):
    ts = []
    for i in range(reps):
        if cold: flush.fill_(i & 255)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts)
empty = mkg(lambda: None)
for m, ch in [(1, ('rd', 1, 1, 16, 1, 13510798890500709)), (1, ('rd', 1, 1, 16, 1, 4503599635759717)), (8, ('rd', 1, 1, 16, 1, 13511073768407781))]:
    d9 = ch[5]
    if ('qkv_gate', ch) not in st["plans"]:
        print("no plan", ch); continue
    x = torch.randn(m, 8192, device='cuda').to(torch.bfloat16)
    res = {}
    for rows in (2304, 2112, 2048):
        S_ = rows // 16
        comp = M.compress_bf16(w[:rows].contiguous())
        KB = comp["KB"]; KU = KB // 16
        units = comp["units"].view(S_, 1, 1, 16, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S_ * 16, 1536).contiguous()
        rows_, cols_, hb_, lb_ = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
        if (d9 >> 23) & 1:
            esc = M.plan_rd_ve(S_, KB, 16, 1, rows_, cols_, hb_, lb_, 1, by_unit=bool((d9 >> 43) & 1)).cuda()
            if (d9 >> 33) & 1:
                print("VEI pick: skipped", ch); break
        else:
            esc = M.plan_rd(S_, KB, 16, 1, rows_, cols_, hb_, lb_, 1)[:, :, 0][:, :16].contiguous().cuda()
        out = torch.empty(m, rows, device='cuda', dtype=torch.bfloat16)
        fn = lambda: ext.rd_run(units, x, out, esc, KB, comp["base"], 1, 1, 16, 1, 1, d9)
        fn(); torch.cuda.synchronize()
        ok = torch.allclose(out.float(), (x.float() @ w[:rows].float().t()), rtol=2e-2, atol=2e-2)
        g = mkg(fn)
        res[rows] = (tm(g, True) - tm(empty, True), tm(g, False) - tm(empty, False), ok)
        del g
    if len(res) == 3:
        a, b, c = res[2304], res[2112], res[2048]
        print(f"m={m} {ch[5]}: cold 2304 {a[0]:.2f} | 2112 {b[0]:.2f} ({b[0] / a[0]:.3f}) | 2048 {c[0]:.2f} ({c[0] / a[0]:.3f})   "
              f"warm 2304 {a[1]:.2f} | 2112 {b[1]:.2f} ({b[1] / a[1]:.3f}) | 2048 {c[1]:.2f} ({c[1] / a[1]:.3f})  ok {a[2]} {b[2]} {c[2]}  (work ratio 0.917 / 0.889)", flush=True)
