#!/bin/bash
# ab132 (diagnostic check, no A/B): H200 standalone timings printed from prepare: our UK rd on the 4096 pooler rows (T 16)
# and wq (T 32) vs the layer's fused wgemmc pooler + router (4608 rows), cold-L2 graph replays. Decides whether a 4608-row
# rd / wq pooler (per-strip router base, fp32 router outputs) is worth building (H100: parity per row).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 - <<'PY'
s = open("sub_v336p.py").read()
old = "#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16)"
assert s.count(old) == 1
s = s.replace(old, "#define RD_XLIST RDKC(2, 2, 8, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 16)")
assert s.count('load_inline("muse_layer_v329_uk"') == 1
s = s.replace('load_inline("muse_layer_v329_uk"', 'load_inline("muse_layer_v332mb_uk"')
MB = r'''

def _mb_pooler(weights, st):
    import statistics
    dev = weights["pooler"].device
    pw = weights["pooler"].contiguous()
    comp = _uk_compress_bf16(pw)
    S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
    KU = KB // 8
    units = comp["units"][:S].view(S, 1, 1, 8, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * 8, 1536).contiguous()
    esc = _uk_plan_rd(S, KB, 8, 1, rows, cols, hb, lb, 1)[:, :, 0][:, :16].contiguous().to(dev)
    cn = _uk_compress_nat(pw)
    wqu = _uk_wq_stream(_uk_wg_units(cn["units"], 1), KB, 1)
    wqe = _uk_plan_wq(S, KB, 1, 1, comp["rows"], comp["cols"], comp["hb"], 4).to(dev)
    uk, ext = _uk_mod(), _load()
    nz = torch.empty(0, device=dev, dtype=torch.float32)
    flush = torch.ones(64 << 20, device=dev)
    for T in (16, 32):
        x = torch.randn(T, 8192, device=dev).to(torch.bfloat16)
        out = torch.empty(T, 4096, device=dev, dtype=torch.bfloat16)
        p = torch.zeros(T, 4096, device=dev); lg = torch.zeros(T, 512, device=dev)
        fs = {"wgemmc4608": lambda: ext.wgemmc(*st["pr_c"], x, p, lg, 4608, 4096, 256, nz, _PREW | (_pc_field(T) << 8), st["nozi"])}
        if T <= 16:
            fs["rd4096"] = lambda: uk.rd_run(units, x, out, esc, KB, comp["base"], 2, 2, 8, 1, 1, 49)
        else:
            fs["wq4096"] = lambda: uk.wq_run(wqu, x, out, wqe, KB, comp["base"], 32, 1, 1, 16, 8, st["uk_dbg"], (1 << 16) | (4 << 20) | (1 << 24))
        ref = x.float() @ pw.float().t()
        res = {}
        for name, f in fs.items():
            s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s_):
                f(); f()
            torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
            if name != "wgemmc4608":
                err = float((out.float() - ref).norm() / ref.norm())
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                f()
            ts = []
            for r in range(40):
                flush.mul_(1.0001)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) * 1000)
            res[name] = statistics.median(ts)
        print(f"MB T={T}: " + " | ".join(f"{k} {v:.2f} us" for k, v in res.items()) + f" | err {err:.2e}", flush=True)
'''
old2 = "\n\ndef prepare(weights):\n"
assert s.count(old2) == 1
s = s.replace(old2, MB + old2)
old3 = '    print(f"prepare done in {_tp.time() - _tp0:.1f} s", flush=True)\n    return st\n'
assert s.count(old3) == 1, s.count(old3)
s = s.replace(old3, '    print(f"prepare done in {_tp.time() - _tp0:.1f} s", flush=True)\n    try:\n        _mb_pooler(weights, st)\n    except Exception as _e:\n        print("MB failed", repr(_e)[:300], flush=True)\n    return st\n')
open("sub_ab132.py", "w").write(s)
print("sub_ab132.py", len(s.encode()), "bytes")
PY
