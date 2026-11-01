# probe35: H200 balance potential for decode/verify 16/32 full: agentic vs equal lengths (same mean), v459 module; verify also with
# Q_BAL (balanced kernel) on the agentic data.
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v459.py").read()
src = src.replace('load_inline("muse_attn_v459"', 'load_inline("muse_attn_probe35"')
gen = open("/home/ubuntu/okc-work/muse_attention_decode/sub_ab98.py").read()
i = gen.index("    def gen(batch, ctx, layer, q_len, spread=\"fixed\", seed=1):")
j = gen.index("    flush = torch.ones(96 << 20", i)
gen_src = gen[i:j]
harness = r'''

def _probe35():
    import math, statistics, time
    global Q_BAL
    T0 = time.time()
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
    for q_len in (1, 8):
        for batch in (16, 32):
            for seed in (21, 23):
                d0 = gen(batch, 80000, "full", q_len, spread="agentic", seed=seed)
                mean = int(d0["seq_lens"].float().mean().item())
                deq = gen(batch, mean, "full", q_len, spread="fixed", seed=seed + 1)
                Q_BAL = False
                gs = [graph(lambda: kernel_fn(d0)), graph(lambda: kernel_fn(deq))]
                names = ["agentic", "equal"]
                if q_len == 8:
                    Q_BAL = True
                    gs.append(graph(lambda: kernel_fn(d0))); names.append("agentic BALQ")
                    Q_BAL = False
                ts = [[] for _ in gs]; tb = []
                reps = 25
                for rep in range(reps):
                    order = list(range(len(gs))) if rep % 2 == 0 else list(reversed(range(len(gs))))
                    for k in order + [-1]:
                        gr = gs[k] if k >= 0 else gb
                        flush.sum()
                        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                        a.record(); gr.replay(); b.record(); torch.cuda.synchronize()
                        (ts[k] if k >= 0 else tb).append(a.elapsed_time(b) * 1e3)
                base = statistics.median(tb)
                print(f"PR35 {'verify' if q_len == 8 else 'decode'}{batch} full seed {seed} (mean {mean}): " + "  ".join(f"{n} {statistics.median(t) - base:.2f}" for n, t in zip(names, ts)), flush=True)
                del gs
                torch.cuda.empty_cache()
    print(f"PR35 done t={time.time() - T0:.1f}s", flush=True)


try:
    _probe35()
except Exception as _e:
    print("PR35 failed", repr(_e)[:500], flush=True)
'''
open("/home/ubuntu/okc-work/muse_attention_decode/sub_probe35.py", "w").write(src + harness)
print("wrote sub_probe35.py", len(src + harness))
