# probe31: H200 verify16/32 full (attn8q, K > 1 epilogue) critical path + cluster caps. Module = sub_v416t8qc (stamps:
# 0 start, 1-4 first QK per WG, 5-8 loop end per WG, 9-12 push done per WG, 13 rx landed, 15 merged (pass 0), 16 red pass 0,
# 14 merge loop done, 17 arrived, 18 last cluster entered, 19 last cluster done, 63 globaltimer at start).
src = open("/home/ubuntu/okc-work/muse_attention_decode/scratch/tail/sub_v416t8qc.py").read()
src = src.replace('load_inline("muse_attn_v416t8qc"', 'load_inline("muse_attn_probe31"')
gen = open("/home/ubuntu/okc-work/muse_attention_decode/sub_ab98.py").read()
i = gen.index("    def gen(batch, ctx, layer, q_len, spread=\"fixed\", seed=1):")
j = gen.index("    flush = torch.ones(96 << 20", i)
gen_src = gen[i:j]
harness = r'''

def _probe31():
    import math, statistics
    dev = torch.device("cuda")
    FP8 = torch.float8_e4m3fn
''' + gen_src + r'''
    print("PR31 caps", _caps(), flush=True)
    flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)
    GHZ = 1.98
    for (batch, nm) in ((16, "verify16 full"), (32, "verify32 full")):
        data = gen(batch, 80000, "full", 8, spread="agentic", seed=11)
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s): kernel_fn(data); kernel_fn(data)
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr): kernel_fn(data)
        res = {}
        crit = []
        for r in range(24):
            flush.sum(); PH.zero_(); torch.cuda.synchronize(); gr.replay(); torch.cuda.synchronize()
            P = PH.view(-1, 64).cpu().double()
            idx = (P[:, 63] > 0).nonzero().flatten(); P = P[idx]
            gt0 = P[:, 63] - P[:, 63].min()
            T = lambda k: torch.where(P[:, k] > 0, (P[:, k] - P[:, 0]) / (GHZ * 1000) + gt0 / 1000, torch.full_like(gt0, float("nan")))
            le = torch.stack([T(5 + w) for w in range(4)], 1).nan_to_num(-1).max(1).values
            fq = torch.stack([T(1 + w) for w in range(4)], 1)
            pu = torch.stack([T(9 + w) for w in range(4)], 1).nan_to_num(-1).max(1).values
            allT = torch.stack([T(k) for k in range(1, 30)], 1).nan_to_num(-1)
            endc = allT.max(1).values
            def add(k, v): res.setdefault(k, []).append(v)
            add("first QK p50", fq.nanmedian().item())
            add("loop end p10", le.quantile(0.1).item()); add("loop end p50", le.median().item()); add("loop end max", le.max().item())
            add("end", endc.max().item()); add("tail (end - last loop end)", endc.max().item() - le.max().item())
            add("push (per CTA)", (pu - le).median().item())
            add("rx->merged pass0", (T(15) - T(13)).nanmedian().item())
            add("pass0 red", (T(16) - T(15)).nanmedian().item())
            add("pass0->loop done", (T(14) - T(16)).nanmedian().item())
            add("loop done->arrived", (T(17) - T(14)).nanmedian().item())
            add("last cluster finalize", (T(19) - T(18)).nanmedian().item())
            c = int(endc.argmax())
            crit.append({k: round(T(k)[c].item() - le[c].item(), 3) for k in range(9, 30) if P[c, k] > 0})
        print(f"PR31 {nm}: medians over reps (us, GHZ {GHZ}): " + "; ".join(f"{k} {statistics.median(v):.3f}" for k, v in res.items()), flush=True)
        for row in crit[:4]:
            print(f"PR31 {nm} final CTA stamps rel. to its own loop end: {row}", flush=True)


try:
    _probe31()
except Exception as _e:
    print("PR31 failed", repr(_e)[:500], flush=True)
'''
open("/home/ubuntu/okc-work/muse_attention_decode/sub_probe31.py", "w").write(src + harness)
print("ok")
