# probe34: H200 timeline of BALQ (balanced verify16/32 full, attn8bq of v459) vs the fixed split (attn8q), per CTA:
# loop ends (one- vs two-segment CTAs), the switch, the tail; graph-replay totals per variant. Stamps: gpart + 400000 floats.
import re
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v459.py").read()
src = src.replace('load_inline("muse_attn_v459"', 'load_inline("muse_attn_probe34"')
k0 = src.index("attn8bq_kernel(Params p, int chunk) {")
def rep(old, new):
    global src
    i = src.index(old, k0); src = src[:i] + new + src[i + len(old):]
rep("  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;\n  const bool is_gather = warp_id >= 16;",
    "  const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;\n  const bool is_gather = warp_id >= 16;\n"
    "  unsigned long long* STP = reinterpret_cast<unsigned long long*>(p.gpart + 400000) + (blockIdx.y * 2 + cluster_rank()) * 32;\n"
    "  auto gt_ = []() { unsigned long long v; asm volatile(\"mov.u64 %0, %globaltimer;\" : \"=l\"(v)); return v; };\n"
    "  if (tid == 0) { STP[0] = gt_(); unsigned sm; asm volatile(\"mov.u32 %0, %smid;\" : \"=r\"(sm)); STP[9] = sm; }")
rep("  if (!work) return;   // both CTAs", "  if (tid == 0) STP[8] = (unsigned long long)((hi0 - lo0 + 63) / 64) | ((unsigned long long)((hi1 - lo1 + 63) / 64) << 20) | ((unsigned long long)work << 50);\n  if (!work) return;   // both CTAs")
# per segment end (processing order si: 0 = primary, 1 = pre-segment): WG0 at [2 + si], each WG's first-segment end at [16 + w]
rep("      if (sg == 1) {   // ---- 4c. the primary's partial rows", "      if (tid == 0) STP[2 + si] = gt_();\n      if ((tid & 127) == 0 && si == 0) STP[16 + w] = gt_();\n      if (sg == 1) {   // ---- 4c. the primary's partial rows")
# second segment's first tile ready, per WG
rep("        if (itf < ge) mbar_wait_cta(full0 + 8 * sl, (itf / QS) & 1);\n        fence_async_smem();\n        issue_qk(sl);",
    "        if (itf < ge) mbar_wait_cta(full0 + 8 * sl, (itf / QS) & 1);\n        if ((tid & 127) == 0 && si == 1) STP[20 + w] = gt_();\n        fence_async_smem();\n        issue_qk(sl);")
rep("  if (tid == 0) s_flag[0] = arrive_last(p.counter + rq1 * 2 + rank, KP);", "  if (tid == 0) { s_flag[0] = arrive_last(p.counter + rq1 * 2 + rank, KP); STP[4] = gt_(); }")
src = re.sub(r"^Q_BAL = False ", "Q_BAL = True  ", src, flags=re.M)
gen = open("/home/ubuntu/okc-work/muse_attention_decode/sub_ab98.py").read()
i = gen.index("    def gen(batch, ctx, layer, q_len, spread=\"fixed\", seed=1):")
j = gen.index("    flush = torch.ones(96 << 20", i)
gen_src = gen[i:j]
harness = r'''

def _probe34():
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
    def q(v, f):
        v = sorted(v); return v[min(len(v) - 1, int(f * len(v)))]
    for batch in (16, 32):
        d = gen(batch, 80000, "full", 8, spread="agentic", seed=21)
        # graph totals: fixed vs BALQ, interleaved
        Q_BAL = False; gf = graph(lambda: kernel_fn(d))
        Q_BAL = True; gq = graph(lambda: kernel_fn(d))
        tf, tq, tb = [], [], []
        for rep in range(30):
            for k, gr in ((0, gf), (1, gq), (2, gb)):
                flush.sum()
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b.record(); torch.cuda.synchronize()
                (tf, tq, tb)[k].append(a.elapsed_time(b) * 1e3)
        base = statistics.median(tb)
        print(f"PR34 verify{batch} full: fixed {statistics.median(tf) - base:.2f}  BALQ {statistics.median(tq) - base:.2f} us (graph, base-subtracted)", flush=True)
        gp = [v for k2, v in _bufs.items() if isinstance(k2, tuple) and k2[0] == batch and k2[1] == 8][0][0]
        S = gp[400000:400000 + 132 * 64].view(torch.int64).view(-1, 32)
        res = {"one": [], "two": [], "sw_wait": [], "sw_span": [], "arrive": [], "tail": []}
        for rep in range(12):
            S.zero_(); flush.sum(); torch.cuda.synchronize()
            gq.replay(); torch.cuda.synchronize()
            T = S.cpu().tolist()
            starts = [t[0] for t in T if (t[8] >> 50) & 1]
            if not starts: continue
            t0 = min(starts)
            le_all = []
            for t in T:
                if not ((t[8] >> 50) & 1): continue
                nt0, nt1 = t[8] & 0xfffff, (t[8] >> 20) & 0xfffff
                two = nt0 > 0 and nt1 > 0
                le = (max(t[2], t[3]) - t0) / 1000
                le_all.append(le)
                res["two" if two else "one"].append(le)
                if two:
                    e = [t[16 + w] for w in range(4)]; r = [t[20 + w] for w in range(4)]
                    if min(e) > 0 and min(r) > 0:
                        res["sw_wait"].append(statistics.mean(r[w] - e[w] for w in range(4)) / 1000)
                        res["sw_span"].append((max(r) - min(e)) / 1000)
                if t[4] > 0: res["arrive"].append((t[4] - t0) / 1000)
            if le_all and res["arrive"]: res["tail"].append(max(res["arrive"][-len(le_all):]) - max(le_all))
        for k2, v in res.items():
            if v: print(f"PR34   {k2:8s} " + " ".join(f"{q(v, f):8.2f}" for f in (0, 0.1, 0.5, 0.9, 1.0)) + f"  n={len(v)}", flush=True)
    print(f"PR34 done t={time.time() - T0:.1f}s", flush=True)


try:
    _probe34()
except Exception as _e:
    print("PR34 failed", repr(_e)[:500], flush=True)
'''
open("/home/ubuntu/okc-work/muse_attention_decode/sub_probe34.py", "w").write(src + harness)
print("wrote sub_probe34.py", len(src + harness))
