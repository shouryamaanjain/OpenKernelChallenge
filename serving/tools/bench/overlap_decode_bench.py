"""Decode CUDA-graph steps on one stream while eager prefill layers run on another (rig-only, single GPU).

    flock /home/ubuntu/okc-work/.gpu.lock docker exec okc-serve timeout -s KILL 600 \
        env PYTHONPATH=/work/serving/snap-PL9p/python python /work/serving/rig/bench/overlap_decode_bench.py \
        [--requests 1,4,16,32] [--periods 0,17,34] [--pre-ctas 100 --dec-ctas 32] [--dec-prio -3] [--pre-carveout 32]

PREFILL (main thread, stream A, eager): one "layer" of a 16,384-row part on one TP8/EP8 rank =
  the expert op on 16,384 tokens with recorded prompt routing for one rank (~16.4K local routes, uneven),
  qkv_gate GEMM [16384, 8192] x [8192, 2304] (cuBLAS), FA3 causal attention with a 2,048-token window
  (16 q heads, 2 kv heads, dim 64, one 16,384-token sequence), o_proj GEMM [16384, 1024] x [1024, 8192].
DECODE (second Python thread, stream B): ONE CUDA graph of --layers layers, each = the expert op on
  m = 8 x requests tokens (recorded decode routing, 8 consecutive tokens per request, the rank with the most
  distinct local experts in each layer) + GEMMs m x 8192 -> 2304 and m x 1024 -> 8192. No attention, routing,
  norms, pre/post projections or collectives: a lower bound on a real step's GPU occupancy.

The expert op's scratch is per device and its calls must be serialized, so each workload gets its own scratch.
Its kernel is persistent (one CTA per SM) and spins on grid-wide counters, so a launch makes progress only once
ALL its CTAs are resident: --pre-ctas / --dec-ctas set each grid for the concurrent runs ("split"; default =
SM count), --pre-carveout makes the prefill GEMMs (cuBLAS SM carveout) and attention (FA3 sm_margin) leave SMs
free, --dec-prio sets the decode stream priority. Baselines are always the FULL-grid workloads (132 CTAs, no
carveout) run alone, and the serialized control runs the full-grid workloads on one stream: that is what
overlap must beat. Every wait has a --watchdog timeout that exits the process (a GPU deadlock).
Timing: torch.cuda.Event pairs on each stream, placed on one time axis with a reference event.
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

NL, G, H, R = 32, 256, 4096, 8
T = 16384
A = "/work/serving/rig/real/analysis/"
DEV = torch.device("cuda", 0)
WATCHDOG = [60.0]
COMPS = (("experts", 0, 1), ("qkv", 1, 2), ("attn", 2, 3), ("o_proj", 3, 4))


def ev():
    return torch.cuda.Event(enable_timing=True)


def wait_ev(e, what):
    """Poll an event; exit the whole process if it does not complete in time (a GPU deadlock)."""
    t0 = time.perf_counter()
    while not e.query():
        if time.perf_counter() - t0 > WATCHDOG[0]:
            print(f"WATCHDOG: {what} not done after {WATCHDOG[0]:.0f} s -> GPU deadlock or hang; exiting", flush=True)
            os._exit(3)
        time.sleep(5e-5)


def pct(v, q):
    v = sorted(v)
    if not v:
        return float("nan")
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def build_bank(E, seed):
    from sglang.test import test_marlin_utils as TMU

    raw = []
    orig = TMU.make_nvfp4_weight_and_ref

    def recording(n, k, dtype, *a, **kw):
        p, s, g, ref = orig(n, k, dtype, *a, **kw)
        raw.append((p.clone(), s.clone(), g.clone()))
        return p, s, g, ref

    TMU.make_nvfp4_weight_and_ref = recording
    try:
        layer, post, pre = B.build_layer(NL, G, H, H, torch.bfloat16, seed)
    finally:
        TMU.make_nvfp4_weight_and_ref = orig
    w13p, w2p = E.pack_muse_spark_nvfp4_experts(
        w13=torch.stack([r[0] for r in raw[:NL]]), w13_scale=torch.stack([r[1] for r in raw[:NL]]),
        w2=torch.stack([r[0] for r in raw[NL:]]), w2_scale=torch.stack([r[1] for r in raw[NL:]]))
    s13 = (torch.stack([r[2] for r in raw[:NL]]).float() * 128.0).contiguous()
    s2 = (torch.stack([r[2] for r in raw[NL:]]).float() * 128.0).contiguous()
    postw = post._get_effective_weight().float().contiguous()
    del raw, layer
    torch.cuda.empty_cache()
    return dict(w13=w13p, w2=w2p, w13_scale=s13, w2_scale=s2, post_norm_weight=postw), pre


def make_scratch(E, num_blocks):
    rows = 2 * (E._SCRATCH_ROWS + 1)

    def sent():
        return torch.full((rows, E.HIDDEN_SIZE), E._SENTINEL, dtype=torch.int16, device=DEV).view(torch.bfloat16)

    return E.MuseSparkNvfp4ExpertsScratch(
        inter=sent(), zbuf=sent(),
        token_tiles=torch.zeros(E._TILE_SCRATCH_BYTES, dtype=torch.uint8, device=DEV),
        inter_tiles=torch.zeros(E._TILE_SCRATCH_BYTES, dtype=torch.uint8, device=DEV),
        prev_routes=torch.full((2 * E._SCRATCH_ROWS,), E.NUM_LOCAL_EXPERTS, dtype=torch.uint8, device=DEV),
        ctrl=torch.zeros(E._CTRL_INTS, dtype=torch.int32, device=DEV),
        no_replicas=torch.zeros(E.REPLICA_TABLE_INTS, dtype=torch.int32, device=DEV),
        num_blocks=num_blocks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", default="1,4,16,32")
    ap.add_argument("--periods", default="0,17,34", help="decode issue period in ms, 0 = back to back")
    ap.add_argument("--layers", type=int, default=62, help="decode layers in the graph")
    ap.add_argument("--pre-layers", type=int, default=200, help="prefill layers per concurrent run")
    ap.add_argument("--pre-windows", type=int, default=6, help="distinct prefill routing windows, cycled")
    ap.add_argument("--solo-layers", type=int, default=48)
    ap.add_argument("--solo-steps", type=int, default=20)
    ap.add_argument("--pre-ctas", type=int, default=0, help="prefill expert grid in the concurrent runs, 0 = SMs")
    ap.add_argument("--dec-ctas", type=int, default=0, help="decode expert grid in the concurrent runs, 0 = SMs")
    ap.add_argument("--dec-prio", type=int, default=0, help="decode stream priority (negative = higher)")
    ap.add_argument("--pre-carveout", type=int, default=0,
                    help="SMs the prefill GEMMs (cuBLAS SM carveout) and attention (FA3 sm_margin) leave free")
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--no-attn", action="store_true")
    ap.add_argument("--no-serial", action="store_true")
    ap.add_argument("--only-checks", action="store_true")
    ap.add_argument("--watchdog", type=float, default=60.0)
    ap.add_argument("--lock", action="store_true", help="take /work/.gpu.lock inside (not with an outer flock)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    WATCHDOG[0] = args.watchdog
    if args.lock:
        B.hold_gpu_lock()
    sys.setswitchinterval(2e-4)
    torch.cuda.set_device(DEV)
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
    import sgl_kernel.flash_attn as FA

    sms = torch.cuda.get_device_properties(DEV).multi_processor_count
    pre_ctas = args.pre_ctas or sms
    dec_ctas = args.dec_ctas or sms
    split_pre = pre_ctas != sms or args.pre_carveout > 0
    split_dec = dec_ctas != sms
    out = dict(args=vars(args), sms=sms, torch=torch.__version__, gpu=torch.cuda.get_device_name(DEV))
    print(f"{out['gpu']}, {sms} SMs, torch {torch.__version__}; concurrent config: prefill expert grid {pre_ctas}, "
          f"prefill GEMM/attn carveout {args.pre_carveout}, decode expert grid {dec_ctas}, decode stream priority "
          f"{args.dec_prio} (range {torch.cuda.Stream.priority_range()})", flush=True)

    rng = np.random.default_rng(args.seed)
    with torch.inference_mode():
        bankP, pre = build_bank(E, args.seed)
        bankD = [{k: v.clone() for k, v in bankP.items()} for _ in range(2)]
        SCR = {"pre_full": make_scratch(E, sms), "dec_full": make_scratch(E, sms)}
        SCR["pre"] = make_scratch(E, pre_ctas) if pre_ctas != sms else SCR["pre_full"]
        SCR["dec"] = make_scratch(E, dec_ctas) if dec_ctas != sms else SCR["dec_full"]
        ROLE = {"r": "pre_full"}
        E.muse_spark_nvfp4_experts_scratch = lambda device: SCR[ROLE["r"]]

        # ---------------- prefill inputs ----------------
        prompt = np.load(A + "routes_prompt_night1.npy", mmap_mode="r")
        pre_cfg = []
        for _ in range(args.pre_windows):
            s = int(rng.integers(0, prompt.shape[0] - T))
            li = int(rng.integers(1, 61))
            win = np.asarray(prompt[s : s + T, li, :]).astype(np.int64)
            rk = int(rng.integers(R))
            g = (win - NL * rk) % G
            cnt = np.bincount(g[g < NL], minlength=NL)
            ids = torch.from_numpy(g).to(device=DEV, dtype=torch.int32).contiguous()
            w = torch.rand((T, 8), device=DEV) + 0.1
            w = (w / w.sum(-1, keepdim=True)).float().contiguous()
            pre_cfg.append((ids, w))
            print(f"prefill window: layer {li:2d} rank {rk}: {int(cnt.sum())} local routes, per expert min "
                  f"{cnt.min()} median {int(np.median(cnt))} max {cnt.max()}", flush=True)
        xp = pre(torch.randn((T, H), device=DEV, dtype=torch.bfloat16)).contiguous()
        outp = torch.empty_like(xp)
        bf = dict(device=DEV, dtype=torch.bfloat16)
        aq, Wq, yq = torch.randn(T, 8192, **bf), torch.randn(2304, 8192, **bf) * 0.02, torch.empty(T, 2304, **bf)
        ao, Wo, yo = torch.randn(T, 1024, **bf), torch.randn(8192, 1024, **bf) * 0.03, torch.empty(T, 8192, **bf)
        q = torch.randn(T, 16, 64, **bf)
        k = torch.randn(T, 2, 64, **bf)
        v = torch.randn(T, 2, 64, **bf)
        cu = torch.tensor([0, T], dtype=torch.int32, device=DEV)

        def prefill_layer(i, evs=None, split=False):
            """One layer; split=True: the concurrent config (grid pre_ctas, carveout), else the full grid."""
            ids, w = pre_cfg[i % len(pre_cfg)]
            ROLE["r"] = "pre" if split else "pre_full"
            E.muse_spark_nvfp4_experts(hidden_states=xp, topk_ids=ids, topk_weights=w, local_start=0, out=outp,
                                       **bankP)
            if evs:
                evs[1].record()
            cv = args.pre_carveout if split else 0
            if cv:  # global cuBLAS setting: only the prefill thread calls cuBLAS eagerly
                torch._C._set_sm_carveout_experimental(cv)
            torch.matmul(aq, Wq.t(), out=yq)
            if evs:
                evs[2].record()
            if not args.no_attn:
                FA.flash_attn_varlen_func(q, k, v, cu, cu, max_seqlen_q=T, max_seqlen_k=T, causal=True,
                                          window_size=(args.window - 1, 0), sm_margin=cv)
            if evs:
                evs[3].record()
            torch.matmul(ao, Wo.t(), out=yo)
            if cv:
                torch._C._set_sm_carveout_experimental(None)

        sA = torch.cuda.Stream()
        sB = torch.cuda.Stream(priority=args.dec_prio)
        sX = torch.cuda.Stream()

        # ---------------- warm-up, grid correctness ----------------
        with torch.cuda.stream(sA):
            for i in range(3):
                prefill_layer(i, split=True)
                prefill_layer(i)
        torch.cuda.synchronize()
        if pre_ctas != sms:
            prefill_layer(2)
            torch.cuda.synchronize()
            o1 = outp.clone()
            prefill_layer(2, split=True)
            torch.cuda.synchronize()
            d = (o1.float() - outp.float()).abs().max().item()
            print(f"check: prefill experts with {pre_ctas} CTAs vs {sms}: max |diff| {d:.3g} "
                  f"({'bit-identical' if torch.equal(o1, outp) else 'differs'})", flush=True)
            del o1

        def host_issue_ms(fn, n=8):
            vals = []
            for _ in range(n):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn()
                vals.append((time.perf_counter() - t0) * 1e3)
            torch.cuda.synchronize()
            return statistics.median(vals)

        with torch.cuda.stream(sA):
            out["prefill_host_issue_ms"] = host_issue_ms(lambda: prefill_layer(0))

        def run_prefill_solo(n, split):
            recs = []
            with torch.cuda.stream(sA):
                for i in range(n):
                    evs = [ev() for _ in range(5)]
                    evs[0].record()
                    prefill_layer(i, evs, split)
                    evs[4].record()
                    recs.append(evs)
                    if i >= 2:
                        wait_ev(recs[i - 2][4], "solo prefill")
            wait_ev(recs[-1][4], "solo prefill")
            lay = [e[0].elapsed_time(e[4]) for e in recs]
            comp = {nm: statistics.median(e[a].elapsed_time(e[b]) for e in recs) for nm, a, b in COMPS}
            return dict(median=statistics.median(lay), p90=pct(lay, 0.9),
                        span=recs[0][0].elapsed_time(recs[-1][4]) / n, comp=comp)

        def show_pre(tag, s):
            print(f"PREFILL solo {tag}: layer median {s['median']:.3f} ms p90 {s['p90']:.3f} ms, back-to-back "
                  f"{s['span']:.3f} ms/layer; " + ", ".join(f"{k} {v:.3f}" for k, v in s["comp"].items()), flush=True)

        out["prefill_solo_full_start"] = solo_pre_full0 = run_prefill_solo(args.solo_layers, False)
        show_pre(f"FULL grid ({sms} CTAs) at start", solo_pre_full0)
        if split_pre:
            out["prefill_solo_split_start"] = s = run_prefill_solo(args.solo_layers, True)
            show_pre(f"SPLIT ({pre_ctas} CTAs, carveout {args.pre_carveout}) at start", s)
        print(f"host: issuing one prefill layer takes {out['prefill_host_issue_ms']:.3f} ms", flush=True)

        # ---------------- per decode batch ----------------
        dec = np.load(A + "routes_night1.npy", mmap_mode="r")
        pool = torch.cuda.graph_pool_handle()
        out["decode"] = {}
        for nreq in (int(t) for t in args.requests.split(",")):
            m = 8 * nreq
            res = dict(m=m)
            xd = pre(torch.randn((m, H), device=DEV, dtype=torch.bfloat16)).contiguous()
            outd = torch.empty_like(xd)
            dids, dws, nd, nrt = [], [], [], []
            for layer in range(args.layers):
                li = 1 + layer % 60
                starts = rng.integers(0, dec.shape[0] - 8, size=nreq)
                rows = np.sort((starts[:, None] + np.arange(8)[None, :]).reshape(-1))
                win = np.asarray(dec[rows, li, :]).astype(np.int64)
                distinct = np.bincount(np.unique(win) // NL, minlength=R)
                routes = np.bincount(win.reshape(-1) // NL, minlength=R)
                rk = int(np.argmax(distinct * 100000 + routes))
                nd.append(int(distinct[rk]))
                nrt.append(int(routes[rk]))
                dids.append(torch.from_numpy((win - NL * rk) % G).to(device=DEV, dtype=torch.int32).contiguous())
                w = torch.rand((m, 8), device=DEV) + 0.1
                dws.append((w / w.sum(-1, keepdim=True)).float().contiguous())
            res["distinct_experts_mean"] = float(np.mean(nd))
            res["routes_mean"] = float(np.mean(nrt))
            aqd, yqd = torch.randn(m, 8192, **bf), torch.empty(m, 2304, **bf)
            aod, yod = torch.randn(m, 1024, **bf), torch.empty(m, 8192, **bf)
            Wqd = [torch.randn(2304, 8192, **bf) * 0.02 for _ in range(2)]
            Wod = [torch.randn(8192, 1024, **bf) * 0.03 for _ in range(2)]

            def decode_step():
                for layer in range(args.layers):
                    E.muse_spark_nvfp4_experts(hidden_states=xd, topk_ids=dids[layer], topk_weights=dws[layer],
                                               local_start=0, out=outd, **bankD[layer % 2])
                    torch.matmul(aqd, Wqd[layer % 2].t(), out=yqd)
                    torch.matmul(aod, Wod[layer % 2].t(), out=yod)

            def capture(role):
                ROLE["r"] = role
                decode_step()
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr, pool=pool):
                    decode_step()
                torch.cuda.synchronize()
                return gr

            g_full = capture("dec_full")
            o_full = outd.clone()
            if split_dec:
                g = capture("dec")
                print(f"check m={m}: decode experts with {dec_ctas} CTAs vs {sms}: "
                      f"{'bit-identical' if torch.equal(o_full, outd) else 'DIFFERS'}", flush=True)
            else:
                g = g_full
            ROLE["r"] = "pre_full"

            # replay-stream checks (first batch size only)
            if "replay_stream" not in out:
                # (1) a light graph (decode GEMMs only) replayed under stream B while stream A runs a ~0.4 s
                # one-block sleep: done long before the sleep ends -> not queued on A
                light = torch.cuda.CUDAGraph()
                torch.matmul(aqd, Wqd[0].t(), out=yqd)
                torch.cuda.synchronize()
                with torch.cuda.graph(light, pool=pool):
                    for _ in range(20):
                        torch.matmul(aqd, Wqd[0].t(), out=yqd)
                torch.cuda.synchronize()
                with torch.cuda.stream(sA):
                    torch.cuda._sleep(int(8e8))
                    eA = ev()
                    eA.record()
                with torch.cuda.stream(sB):
                    e0, e1 = ev(), ev()
                    e0.record()
                    light.replay()
                    e1.record()
                t0 = time.perf_counter()
                wait_ev(e1, "replay check 1")
                t_b = time.perf_counter() - t0
                a_busy = not eA.query()
                wait_ev(eA, "sleep")
                t_a = time.perf_counter() - t0
                light_ms = e0.elapsed_time(e1)
                del light
                # (1b) the full-grid decode graph under stream B while stream A runs the same one-block sleep
                with torch.cuda.stream(sA):
                    torch.cuda._sleep(int(8e8))
                    eA2 = ev()
                    eA2.record()
                with torch.cuda.stream(sB):
                    f0, f1 = ev(), ev()
                    f0.record()
                    g_full.replay()
                    f1.record()
                wait_ev(f1, "replay check 1b")
                wait_ev(eA2, "sleep")
                stall = dict(step_span_ms=f0.elapsed_time(f1), sleep_end_to_step_end_ms=eA2.elapsed_time(f1))
                # (2) sleep then replay on the SAME stream X under torch.cuda.stream(X): ordered behind the sleep?
                with torch.cuda.stream(sX):
                    torch.cuda._sleep(int(4e8))
                    eS, eX = ev(), ev()
                    eS.record()
                    g_full.replay()
                    eX.record()
                wait_ev(eX, "replay check 2")
                # (3) the JIT expert op under stream A after a sleep on A: ordered behind it (current stream)?
                with torch.cuda.stream(sA):
                    torch.cuda._sleep(int(4e8))
                    eS2, eX2 = ev(), ev()
                    eS2.record()
                    E.muse_spark_nvfp4_experts(hidden_states=xp, topk_ids=pre_cfg[0][0], topk_weights=pre_cfg[0][1],
                                               local_start=0, out=outp, **bankP)
                    eX2.record()
                wait_ev(eX2, "op check")
                rs = dict(light_replay_on_B_done_s=t_b, sleep_on_A_done_s=t_a, A_still_busy_when_B_done=a_busy,
                          light_graph_ms=light_ms, replay_after_sleep_same_stream_ms=eS.elapsed_time(eX),
                          op_after_sleep_same_stream_ms=eS2.elapsed_time(eX2), decode_graph_beside_sleep=stall)
                rs["replay_uses_current_stream"] = bool(a_busy and rs["replay_after_sleep_same_stream_ms"] > 1.0)
                out["replay_stream"] = rs
                print(f"replay-stream check: (1) light GEMM graph replayed under stream B ({light_ms:.2f} ms) done "
                      f"after {t_b * 1e3:.1f} ms while stream A's 1-block sleep ran until {t_a * 1e3:.1f} ms (A busy "
                      f"then: {a_busy}); (2) decode graph replayed under stream X right after X's sleep ends "
                      f"{rs['replay_after_sleep_same_stream_ms']:.2f} ms after the sleep; (3) expert op on A after "
                      f"A's sleep ends {rs['op_after_sleep_same_stream_ms']:.2f} ms after it -> replay on current "
                      f"stream: {rs['replay_uses_current_stream']}", flush=True)
                print(f"full-grid decode graph on B beside a ONE-BLOCK sleep on A: step spans "
                      f"{stall['step_span_ms']:.1f} ms, ends {stall['sleep_end_to_step_end_ms']:.2f} ms after the "
                      f"sleep ends", flush=True)
                with torch.cuda.stream(sB):
                    out["replay_host_issue_ms"] = host_issue_ms(g_full.replay)
                print(f"host: graph.replay() call {out['replay_host_issue_ms']:.3f} ms", flush=True)
            if args.only_checks:
                del g, g_full
                continue

            def run_decode_solo(gr, n):
                recs = []
                with torch.cuda.stream(sB):
                    for i in range(n):
                        e0, e1 = ev(), ev()
                        e0.record()
                        gr.replay()
                        e1.record()
                        recs.append((e0, e1))
                        if i >= 1:
                            wait_ev(recs[i - 1][1], "solo decode")
                wait_ev(recs[-1][1], "solo decode")
                d = [a.elapsed_time(b) for a, b in recs[2:]]
                return dict(median=statistics.median(d), p90=pct(d, 0.9))

            sd_full0 = run_decode_solo(g_full, args.solo_steps)
            sd_split0 = run_decode_solo(g, args.solo_steps) if split_dec else sd_full0
            sp_full0 = run_prefill_solo(args.solo_layers // 2, False)
            print(f"\nDECODE m={m:3d} ({nreq} req): {res['distinct_experts_mean']:.1f} distinct local experts/layer "
                  f"(busiest rank), {res['routes_mean']:.0f} routes; solo step FULL grid median "
                  f"{sd_full0['median']:.3f} ms p90 {sd_full0['p90']:.3f} ({sd_full0['median'] / args.layers * 1e3:.0f} "
                  f"us/layer)" + (f"; SPLIT ({dec_ctas} CTAs) median {sd_split0['median']:.3f} ms" if split_dec else ""),
                  flush=True)

            # concurrent runs, each followed by its serialized control
            res["runs"] = {}
            for period in (float(t) for t in args.periods.split(",") if t.strip()):
                recs_pre, recs_dec = [], []
                stop = threading.Event()
                go = threading.Barrier(2)

                def dec_worker():
                    torch.cuda.set_device(DEV)
                    with torch.inference_mode(), torch.cuda.stream(sB):
                        go.wait()
                        last_issue = None
                        while not stop.is_set():
                            if period > 0 and last_issue is not None:
                                wait_ev(recs_dec[-1][1], "decode step")
                                rem = last_issue + period / 1e3 - time.perf_counter()
                                if rem > 0:
                                    time.sleep(rem)
                            e0, e1 = ev(), ev()
                            last_issue = time.perf_counter()
                            e0.record()
                            g.replay()
                            e1.record()
                            recs_dec.append((e0, e1))
                            if period == 0 and len(recs_dec) >= 2:
                                wait_ev(recs_dec[-2][1], "decode step")
                        if recs_dec:
                            wait_ev(recs_dec[-1][1], "decode step")

                torch.cuda.synchronize()
                ref = ev()
                ref.record()
                th = threading.Thread(target=dec_worker, daemon=True)
                th.start()
                with torch.cuda.stream(sA):
                    go.wait()
                    for i in range(args.pre_layers):
                        evs = [ev() for _ in range(5)]
                        evs[0].record()
                        prefill_layer(i, evs, split=True)
                        evs[4].record()
                        recs_pre.append(evs)
                        if i >= 2:
                            wait_ev(recs_pre[i - 2][4], "prefill layer")
                    wait_ev(recs_pre[-1][4], "prefill layer")
                stop.set()
                th.join(timeout=args.watchdog)
                if th.is_alive():
                    print("WATCHDOG: decode thread did not stop", flush=True)
                    os._exit(3)
                torch.cuda.synchronize()
                P = [[ref.elapsed_time(e) for e in evs] for evs in recs_pre]
                D = [(ref.elapsed_time(a), ref.elapsed_time(b)) for a, b in recs_dec]
                W0, W1 = P[0][0], P[-1][4]
                win = W1 - W0
                d_in = [b - a for a, b in D if a >= W0 and b <= W1]
                n_dec_eff = sum(max(0.0, min(b, W1) - max(a, W0)) / (b - a) for a, b in D if b > a)
                D0, D1 = D[0][0], D[-1][1]
                p_in = [p for p in P if p[0] >= D0 and p[4] <= D1]
                lay = [p[4] - p[0] for p in p_in]
                comp = {nm: statistics.median(p[b] - p[a] for p in p_in) if p_in else float("nan")
                        for nm, a, b in COMPS}
                span = win / args.pre_layers
                dec_rate = n_dec_eff / win * 1e3
                run = dict(period_ms=period, window_ms=win, prefill_layers=args.pre_layers, decode_steps_eff=n_dec_eff,
                           decode_conc_median=statistics.median(d_in) if d_in else float("nan"),
                           decode_conc_p90=pct(d_in, 0.9), decode_conc_n=len(d_in),
                           prefill_conc_median=statistics.median(lay) if lay else float("nan"),
                           prefill_conc_p90=pct(lay, 0.9), prefill_conc_span=span, prefill_comp=comp,
                           decode_rate=dec_rate)
                # serialized control: the same work, FULL grids, on ONE stream, decode steps interleaved evenly
                if not args.no_serial:
                    n_dec = int(round(n_dec_eff))
                    r = n_dec / args.pre_layers
                    torch.cuda.synchronize()
                    with torch.cuda.stream(sA):
                        s0, s1 = ev(), ev()
                        s0.record()
                        acc, done, ends = 0.0, 0, []
                        for i in range(args.pre_layers):
                            prefill_layer(i)
                            acc += r
                            while acc >= 1.0 - 1e-9 and done < n_dec:
                                g_full.replay()
                                done += 1
                                acc -= 1.0
                            e = ev()
                            e.record()
                            ends.append(e)
                            if i >= 2:
                                wait_ev(ends[i - 2], "serial")
                        while done < n_dec:
                            g_full.replay()
                            done += 1
                        s1.record()
                    wait_ev(s1, "serial")
                    t_ser = s0.elapsed_time(s1)
                    run.update(serial_ms=t_ser, serial_decode_steps=n_dec)
                res["runs"][str(int(period))] = run

            # solos again (drift check); baselines = mean of before and after
            sd_full1 = run_decode_solo(g_full, args.solo_steps)
            sd_split1 = run_decode_solo(g, args.solo_steps) if split_dec else sd_full1
            sp_full1 = run_prefill_solo(args.solo_layers // 2, False)
            sp_split = run_prefill_solo(args.solo_layers // 2, True) if split_pre else sp_full1
            t_dec_full = (sd_full0["median"] + sd_full1["median"]) / 2
            t_dec_split = (sd_split0["median"] + sd_split1["median"]) / 2
            t_pre_full = (sp_full0["span"] + sp_full1["span"]) / 2
            res["solo"] = dict(decode_full_before=sd_full0, decode_full_after=sd_full1, decode_split_before=sd_split0,
                               decode_split_after=sd_split1, prefill_full_before=sp_full0, prefill_full_after=sp_full1,
                               prefill_split=sp_split, t_dec_full=t_dec_full, t_dec_split=t_dec_split,
                               t_pre_full=t_pre_full)
            print(f"  solo baselines: decode FULL {sd_full0['median']:.3f} -> {sd_full1['median']:.3f} ms"
                  + (f", SPLIT {sd_split0['median']:.3f} -> {sd_split1['median']:.3f} ms" if split_dec else "")
                  + f"; prefill FULL {sp_full0['span']:.3f} -> {sp_full1['span']:.3f} ms/layer"
                  + (f", SPLIT {sp_split['span']:.3f}" if split_pre else "") + " (before -> after the runs)",
                  flush=True)
            for key, run in res["runs"].items():
                pre_frac = t_pre_full / run["prefill_conc_span"]
                dec_frac = run["decode_rate"] * t_dec_full / 1e3
                run.update(prefill_frac=pre_frac, decode_frac=dec_frac, combined=pre_frac + dec_frac,
                           decode_x_full=run["decode_conc_median"] / t_dec_full,
                           decode_x_split=run["decode_conc_median"] / t_dec_split,
                           prefill_x_full=run["prefill_conc_span"] / t_pre_full)
                line = (f"  period {run['period_ms']:4.0f} ms: decode step conc median {run['decode_conc_median']:7.3f} "
                        f"ms p90 {run['decode_conc_p90']:7.3f} (x{run['decode_x_full']:.2f} full solo"
                        + (f", x{run['decode_x_split']:.2f} split solo" if split_dec else "")
                        + f", n={run['decode_conc_n']}) | prefill conc median {run['prefill_conc_median']:.3f}, span "
                        f"{run['prefill_conc_span']:.3f} ms/layer (x{run['prefill_x_full']:.3f} full solo) "
                        f"[{', '.join(f'{k} {v:.2f}' for k, v in run['prefill_comp'].items())}] | prefill "
                        f"{pre_frac * 100:.1f}% + {run['decode_rate']:.1f} steps/s ({dec_frac * 100:.1f}% of full "
                        f"decode) = {run['combined']:.3f}")
                if "serial_ms" in run:
                    pred = run["prefill_layers"] * t_pre_full + run["serial_decode_steps"] * t_dec_full
                    t_ser_eq = run["serial_ms"] + (run["decode_steps_eff"] - run["serial_decode_steps"]) * t_dec_full
                    run.update(serial_pred_ms=pred, speedup_vs_serial=t_ser_eq / run["window_ms"])
                    line += (f" | serial (full grids, 1 stream) {run['serial_ms']:.1f} ms (sum of solos {pred:.1f}) "
                             f"vs concurrent {run['window_ms']:.1f} -> x{run['speedup_vs_serial']:.3f}")
                print(line, flush=True)
            out["decode"][str(m)] = res
            del g, g_full
            torch.cuda.empty_cache()
    out["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    print(f"\nmax memory allocated {out['max_mem_gb']:.2f} GB", flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
