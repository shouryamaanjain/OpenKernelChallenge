# probe32: H200 potential of (a) per-request chunks (RC), (b) a free per-CTA page-table sort, (c) perfect balance (equal lengths)
# for verify16/32 full on attn8q. Module = sub_v430b (Q_RC flag, default off).
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v430b.py").read()
src = src.replace('load_inline("muse_attn_v430b"', 'load_inline("muse_attn_probe32"')
gen = open("/home/ubuntu/okc-work/muse_attention_decode/sub_ab98.py").read()
i = gen.index("    def gen(batch, ctx, layer, q_len, spread=\"fixed\", seed=1):")
j = gen.index("    flush = torch.ones(96 << 20", i)
gen_src = gen[i:j]
harness = r'''

def _probe32():
    import math, statistics
    global Q_RC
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
    def sorted_pt(d, nparts, rc):
        pt = d["page_table"].clone(); seq = d["seq_lens"].tolist(); mp = pt.shape[1]
        for b in range(pt.shape[0]):
            ch = -(-mp // nparts) if not rc else ((seq[b] + 8 + nparts - 1) // nparts + 63) // 64 * 64
            for q in range(nparts):
                a0, a1 = q * ch, min((q + 1) * ch, seq[b])
                if a1 > a0: pt[b, a0:a1] = torch.sort(pt[b, a0:a1]).values
        e = dict(d); e["page_table"] = pt
        return e
    for batch, nparts in ((16, 8), (32, 4)):
        d0 = gen(batch, 80000, "full", 8, spread="agentic", seed=21)
        mean = int(d0["seq_lens"].float().mean().item())
        deq = gen(batch, mean, "full", 8, spread="fixed", seed=22)
        variants = [("agentic", d0, False), ("agentic RC", d0, True), ("sorted", sorted_pt(d0, nparts, False), False),
                    ("sorted RC", sorted_pt(d0, nparts, True), True), ("equal", deq, False)]
        graphs = []
        for nm, d, rc in variants:
            Q_RC = rc
            graphs.append((nm, graph(lambda d=d: kernel_fn(d))))
        Q_RC = False
        ts = {nm: [] for nm, _ in graphs}; tb = []
        for r in range(40):
            for nm, gr in graphs + [("base", gb)]:
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b.record(); torch.cuda.synchronize()
                (tb if nm == "base" else ts[nm]).append(a.elapsed_time(b) * 1e3)
        base = statistics.median(tb)
        print(f"PR32 verify{batch} full (mean len {mean}): " + "  ".join(f"{nm} {statistics.median(v) - base:.2f}" for nm, v in ts.items()), flush=True)


try:
    _probe32()
except Exception as _e:
    print("PR32 failed", repr(_e)[:500], flush=True)
'''
open("/home/ubuntu/okc-work/muse_attention_decode/sub_probe32.py", "w").write(src + harness)
print("ok")
