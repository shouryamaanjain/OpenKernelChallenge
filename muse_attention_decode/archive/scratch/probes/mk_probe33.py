# probe33: H200 locality of coarse bucket orders for decode16/32 full: each CTA chunk's page-table entries stably sorted
# offline (test only) by page >> shift for NB buckets, the kernel run with SORT_L1 off (position order). Also the
# in-kernel modes (sorted / hidden) on random tables for reference. Module = sub_v430b.
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v430b.py").read()
src = src.replace('load_inline("muse_attn_v430b"', 'load_inline("muse_attn_probe33"')
gen = open("/home/ubuntu/okc-work/muse_attention_decode/sub_ab98.py").read()
i = gen.index("    def gen(batch, ctx, layer, q_len, spread=\"fixed\", seed=1):")
j = gen.index("    flush = torch.ones(96 << 20", i)
gen_src = gen[i:j]
harness = r'''

def _probe33():
    import math, statistics
    global SORT_L1
    dev = torch.device("cuda")
    FP8 = torch.float8_e4m3fn
''' + gen_src + r'''
    flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)
    def graph(fn):
        st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st): fn(); fn()
        torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr): fn()
        return gr
    xb = torch.zeros(1, device=dev); gb = graph(lambda: xb.add_(1))
    for batch, nparts in ((32, 8), (16, 16)):
        d0 = gen(batch, 80000, "full", 1, spread="agentic", seed=31)
        pt0 = d0["page_table"]; seq = d0["seq_lens"].tolist(); mp = pt0.shape[1]; chunk = -(-mp // nparts)
        tp = d0["k_cache"].shape[0]
        variants = [("in-kernel default", d0, True), ("random (no sort)", d0, False)]
        for nb in (4, 8, 16, 256):
            sh = 0
            while (tp >> sh) >= nb: sh += 1
            pt = pt0.clone()
            for b in range(pt.shape[0]):
                for q in range(nparts):
                    a0, a1 = q * chunk, min((q + 1) * chunk, seq[b])
                    if a1 > a0:
                        seg = pt[b, a0:a1]
                        key = (seg >> sh).long() * (1 << 22) + torch.arange(seg.numel(), device=dev)
                        pt[b, a0:a1] = seg[torch.argsort(key)]
            e = dict(d0); e["page_table"] = pt
            variants.append((f"{nb} buckets (no sort)", e, False))
        graphs = []
        for nm, d, srt in variants:
            SORT_L1 = srt
            graphs.append((nm, graph(lambda d=d: kernel_fn(d))))
        SORT_L1 = True
        ts = {nm: [] for nm, _ in graphs}; tb = []
        for r in range(30):
            for nm, gr in graphs + [("base", gb)]:
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b.record(); torch.cuda.synchronize()
                (tb if nm == "base" else ts[nm]).append(a.elapsed_time(b) * 1e3)
        base = statistics.median(tb)
        print(f"PR33 decode{batch} full: " + "  ".join(f"{nm} {statistics.median(v) - base:.2f}" for nm, v in ts.items()), flush=True)


try:
    _probe33()
except Exception as _e:
    print("PR33 failed", repr(_e)[:500], flush=True)
'''
open("/home/ubuntu/okc-work/muse_attention_decode/sub_probe33.py", "w").write(src + harness)
print("ok")
