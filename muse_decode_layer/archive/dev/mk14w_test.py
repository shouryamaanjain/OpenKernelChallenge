# Test harness for the T <= 32 megakernel: run one case, compare intermediates and outputs.
import os, sys, json, math, time
import torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
from torch.utils.cpp_extension import load_inline
from run import load_module, gen, capture, flush_l2
import mk14w_src as mk_src

ref = load_module("/work/muse_decode_layer/reference.py", "reference")
v8 = load_module("/work/muse_decode_layer/sub_v8.py", "v8")
nvfp4 = sys.modules.get("nvfp4") or load_module("/work/muse_decode_layer/nvfp4.py", "nvfp4")

ext = load_inline("mk14w_dev1", cpp_sources=mk_src.MK14W_CPP, cuda_sources=mk_src.MK14W_SRC, functions=["mk_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"], verbose=False)

w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")


def prepare(weights):
    router = weights["router"].float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    dev = weights["qkv_gate"].device
    st = {
        "qkv_p": v8._pack(weights["qkv_gate"].contiguous()),
        "o_p": v8._pack(weights["o"].contiguous()),
        "pr_p": v8._pack(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),
        "unpooler_p": v8._pack(weights["unpooler"].contiguous()),
        "router_bias": weights["router_bias"].float().contiguous(),
        "inv_freq": (1.0 / (500000.0 ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous(),
        "g_preffn": (1.0 + weights["pre_ffn_norm"].float()).contiguous(),
        "g_preexp": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        "g_postffn": (1.0 + weights["post_ffn_norm"].float()).contiguous(),
        "g_next": (1.0 + weights["next_pre_attn_norm"].float()).contiguous(),
        "post_w32": (1.0 + weights["post_expert_norm"].float()).contiguous(),
    }
    st["a1"], st["b1"] = v8._residual_coefficients(weights["attn_residual_gate"])
    st["a2"], st["b2"] = v8._residual_coefficients(weights["ffn_residual_gate"])
    st["w13p"] = v8.pack_experts(weights["w13"], weights["w13_sf"], True)
    st["w2p"] = v8.pack_experts(weights["w2"], weights["w2_sf"], False)
    st["gs13"] = (weights["w13_gs"].float() * 128.0).contiguous()
    st["gs2"] = (weights["w2_gs"].float() * 128.0).contiguous()
    return st


st = prepare(w)
torch.cuda.synchronize()
NSM = torch.cuda.get_device_properties(0).multi_processor_count


DBG = None
HYBRID = False
v8ext = None
TWICE = False
STOP = 0

def mk_call(data, st, keep):
    cfg = data["config"]
    B, L, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
    dev = data["stream"].device
    nf = 1024 if T <= 8 else 8192
    NT = 1 if T <= 8 else 2 if T <= 16 else 4
    TR = min(T, NT * 8)
    nb = 1 if T <= 2 else 2 if T <= 8 else 4 if T <= 16 else 8
    KB = 8192 // nb
    nbu = 1 if T <= 8 else 2 if T <= 16 else 4
    KBu = 4096 // nbu
    ps = cfg["page_size"]
    lgps = int(math.log2(ps))
    window = cfg["window"]
    max_kv = data["page_table"].shape[1] * ps
    span = min(max_kv, window + L) if window else max_kv
    G = max(16, min(NSM, (B * ((span + 31) // 32)) // 16))
    ws0 = torch.zeros(64 + T * 2304 + 256, device=dev, dtype=torch.int32)
    zbuf = torch.empty(1344 + T * (4096 + 256 + nf), device=dev, dtype=torch.float32)
    part_o = torch.empty(B * G * 16 * 64, device=dev, dtype=torch.float32)
    part_ml = torch.empty(B * G * 16 * 2, device=dev, dtype=torch.float32)
    og = torch.empty(T, 1024, device=dev, dtype=torch.bfloat16)
    a = torch.empty(T, 8192, device=dev, dtype=torch.float32)
    h = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
    pg = torch.empty(T, 4096, device=dev, dtype=torch.bfloat16)
    inter = torch.empty(256, 4096, device=dev, dtype=torch.bfloat16)
    y = torch.empty(256, 4096, device=dev, dtype=torch.float32)
    moe = torch.empty(T, 4096, device=dev, dtype=torch.bfloat16)
    hid = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16)
    s2 = torch.empty(T, 8192, device=dev, dtype=torch.float32)
    ids = torch.empty(T, 8, device=dev, dtype=torch.int32)
    tens = [data["attn_input"], data["stream"], data["positions"], data["cache_loc"], data["k_cache"].view(torch.uint8),
            data["v_cache"].view(torch.uint8), data["page_table"], data["seq_lens"], data["k_scale"], data["v_scale"],
            data["local_start"], st["qkv_p"], st["o_p"], st["pr_p"], st["unpooler_p"], st["w13p"], st["w2p"], st["gs13"], st["gs2"],
            st["inv_freq"], st["a1"], st["b1"], st["g_preffn"], st["g_preexp"], st["router_bias"], st["post_w32"], st["a2"], st["b2"],
            st["g_postffn"], st["g_next"], ws0, zbuf, part_o, part_ml, og, a, h, pg, inter, y, moe, hid, s2, ids]
    if DBG is not None:
        tens.append(DBG)
    iv = [T, B, L, NSM, nf, G, KB, nb, KBu, nbu, data["page_table"].shape[1], ps, lgps, window, 1 if cfg["rope_theta"] else 0, STOP]
    sl2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
    if not HYBRID:
        ext.mk_run(tens, iv, sl2, NT)
    else:
        global v8ext
        if v8ext is None:
            v8ext = v8._load()
        ext.mk_run(tens, iv + [1], sl2, NT)
        qkv_t = ws0[64:64 + T * 2304].view(torch.float32).view(T, 2304)
        q8 = torch.empty((T, 16, 64), device=dev, dtype=torch.float8_e4m3fn)
        v8ext.qk_prep(qkv_t, data["positions"], data["cache_loc"], st["inv_freq"], data["k_scale"], data["v_scale"],
                      q8, data["k_cache"], data["v_cache"], 1 if cfg["rope_theta"] else 0)
        G8 = max(16, min(264, (B * ((span + 31) // 32)) // 16))
        po = torch.empty((B * G8 * 16 * 64,), device=dev, dtype=torch.float32)
        pml = torch.empty((B * G8 * 16 * 2,), device=dev, dtype=torch.float32)
        v8ext.attn_decode(q8, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], data["k_scale"],
                          data["v_scale"], po, pml, ps, window, G8, sl2)
        v8ext.attn_combine(po, pml, qkv_t, data["seq_lens"], og, L, G8, window)
        ext.mk_run(tens, iv + [2], sl2, NT)
    if keep is not None:
        keep.update(dict(ws0=ws0, zbuf=zbuf, og=og, a=a, h=h, pg=pg, inter=inter, y=y, moe=moe, nf=nf))
    return hid, s2, ids


def rel(x, y):
    x = x.float(); y = y.float()
    return ((x - y).norm() / (y.norm() + 1e-30)).item()


def unperm(xp):
    T = xp.shape[0]
    v = xp.view(T, 64, 4, 4, 4)  # [quad][qq][j][ii]
    return v.permute(0, 1, 3, 2, 4).reshape(T, 4096)


def check_case(c, verbose=True):
    data = gen(ref, c, w, seed=c["seed"])
    cfg = data["config"]
    T = cfg["tokens"]
    kc0 = data["k_cache"].clone(); vc0 = data["v_cache"].clone()
    keep = {}
    hid, s2, ids = mk_call(data, st, keep)
    torch.cuda.synchronize()
    nf = keep["nf"]
    # intermediates
    qkv_k = keep["ws0"][64:].view(torch.float32)[:T * 2304].view(T, 2304)
    qkv_r = data["attn_input"].float() @ w["qkv_gate"].float().T
    out = {}
    out["qkv"] = rel(qkv_k, qkv_r)
    data2 = dict(data); data2["k_cache"] = kc0; data2["v_cache"] = vc0
    o_r, k_new, v_new = ref._attention(data2, data["attn_input"].float(), w, torch.float8_e4m3fn)
    out["og"] = rel(keep["og"], o_r)
    a_r = keep["og"].float() @ w["o"].float().T
    out["a"] = rel(keep["a"], a_r)
    a1, b1 = st["a1"], st["b1"]
    s1 = a1 * data["stream"].float() + b1 * ref._rms(keep["a"], 1e-8)
    h_r = ref._rms(s1) * st["g_preffn"]
    out["h"] = rel(keep["h"], h_r)
    zb = keep["zbuf"]
    p_k = zb[1344:1344 + T * 4096].view(T, 4096)
    lg_k = zb[1344 + T * 4096:1344 + T * 4352].view(T, 256)
    f_k = zb[1344 + T * 4352:1344 + T * 4352 + T * nf].view(T, nf)
    hb = keep["h"].float()
    out["p"] = rel(p_k, hb @ w["pooler"].float().T)
    out["logits"] = rel(lg_k, hb @ w["router"].float().T)
    pmom_k = zb[1056:1056 + T]
    out["pmom"] = rel(pmom_k, (p_k ** 2).sum(-1))
    pg_r = (p_k * st["g_preexp"]).to(torch.bfloat16)
    out["pg"] = rel(unperm(keep["pg"]), pg_r)
    # routing / experts with the kernel's own ids
    ls = int(data["local_start"])
    local = (ids.long() - ls) % 256
    scores = torch.sigmoid(lg_k * 0.1767766952966369)
    picked = scores.gather(1, ids.long())
    wts = picked / (picked.sum(-1, keepdim=True) + 1e-15)
    pn = ref._rms(p_k) * st["g_preexp"]
    moe_r = torch.zeros(T, 4096, device="cuda")
    # compact row order: by expert, then route index
    rows = []
    for e in range(32):
        for r in range(T * 8):
            if int(local.view(-1)[r]) == e:
                rows.append(r)
    inter_err, y_err = 0.0, 0.0
    inter_k = unperm(keep["inter"][:len(rows)]) if rows else None
    yk = keep["y"][:len(rows)]
    ir_all, yr_all = [], []
    for i, r in enumerate(rows):
        t, sl = divmod(r, 8)
        e = int(local[t, sl])
        W13 = nvfp4.dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e])
        W2 = nvfp4.dequantize(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e])
        hh = pn[t] @ W13.T
        ir = torch.nn.functional.silu(hh[:4096]) * hh[4096:]
        ir_all.append(ir)
        yr = inter_k[i].float() @ W2.T
        yr_all.append(yr)
        z = yk[i] * st["post_w32"]
        z = z * torch.rsqrt(z.pow(2).mean() + 1e-8)
        moe_r[t] += z * wts[t, sl]
    if rows:
        out["inter"] = rel(inter_k, torch.stack(ir_all))
        out["y"] = rel(yk, torch.stack(yr_all))
    out["moe"] = rel(keep["moe"], moe_r)
    f_r = keep["moe"].float() @ w["unpooler"][:nf].float().T
    out["f"] = rel(f_k, f_r)
    # final check through the judge's checker
    raw = ref.collect(data, (hid, s2, ids))
    ok, msg = ref.check_implementation(data, raw, w)
    if verbose:
        print(c.get("load"), c["layer"], "T", T, {k: f"{v:.2e}" for k, v in out.items()})
        print("   check:", ok, msg)
    return ok


def bench_case(c, reps=30):
    data = gen(ref, c, w, seed=c["seed"])
    g, _ = capture(lambda dd: mk_call(dd, st, None), data)
    ts = []
    for _ in range(reps):
        flush_l2(); torch.cuda.synchronize()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


def timeline_case(c, flush=True):
    global DBG
    data = gen(ref, c, w, seed=c["seed"])
    DBG = torch.zeros(NSM * 32 * 2 + 2 * 16 * 40, dtype=torch.int64, device="cuda")
    g, _ = capture((lambda dd: (mk_call(dd, st, None), mk_call(dd, st, None))[1]) if TWICE else (lambda dd: mk_call(dd, st, None)), data)
    res = []
    for _ in range(5):
        DBG.zero_()
        if flush:
            flush_l2()
        torch.cuda.synchronize()
        g.replay(); torch.cuda.synchronize()
        res.append(DBG.clone().cpu())
    DBG = None
    dd_ = res[2].double()
    d = dd_[:NSM * 64].view(NSM, 32, 2)
    wd = dd_[NSM * 32:NSM * 32 + 256].view(2, 16, 8)

    t0 = d[:, 15, 0].min()
    names = ["qkv", "attn", "o", "h", "pool", "w13", "w2", "moe", "unpool"]
    print(c.get("load"), c["layer"])
    print(f"   start: CTA min {0:.1f} max {(d[:,15,0].max()-t0)/1e3:.1f}")
    prev_leave = d[:, 15, 0]
    for k, nm in enumerate(names):
        arr = (d[:, k, 0] - t0) / 1e3; lv = (d[:, k, 1] - t0) / 1e3
        print(f"   {nm:7s} arrive min {arr.min():7.1f} med {arr.median():7.1f} max {arr.max():7.1f} | leave {lv.max():7.1f}")
    for slot, nm in ((10, "attn q-ready/loop-end"), (9, "o x-ready/loop-end"), (13, "pool x-ready/loop-end"), (11, "w13 routed/loop-end"), (12, "w2 -/loop-end")):
        a_ = d[:, slot, 0]; b_ = d[:, slot, 1]
        msk = (a_ > 0) | (b_ > 0)
        if msk.sum() == 0: continue
        a_ = (a_[msk] - t0) / 1e3; b_ = (b_[msk] - t0) / 1e3
        print(f"   {nm:24s} first: min {a_.min():7.1f} med {a_.median():7.1f} max {a_.max():7.1f} | second: min {b_.min():7.1f} med {b_.median():7.1f} max {b_.max():7.1f}  (n={int(msk.sum())})")
    for slot, nm in ((9, "plans-done/top-up-done"), (10, "phaseA x-ready/-"), (12, "logit-signal/-"), (13, "logits-ready/routes-ready"), (11, "rw staged/topk-done"), (16, "qkv x/loop-done(w0)"), (17, "pool x/loop-done(w0)"), (18, "unpool x/loop-done(w0)"), (19, "router-range-done(w0)/-"), (20, "o start/x-ready"), (21, "o loop-done(w0)/all-done"), (22, "out start/-")):
        a_ = d[:, slot, 0]; b_ = d[:, slot, 1]
        a_ = (a_ - t0) / 1e3; b_ = (b_ - t0) / 1e3
        print(f"   {nm:24s} first: min {a_.min():7.1f} med {a_.median():7.1f} max {a_.max():7.1f} | second: min {b_.min():7.1f} med {b_.median():7.1f} max {b_.max():7.1f}")
    wd = dd_[NSM * 64:].view(2, 16, 40)
    for ci in range(2):
        print("   CTA", [0, 77][ci], "w13 per-warp: start | end | slot-wait-begin times...")
        for wi in range(16):
            row = wd[ci, wi].tolist()
            vals = [f"{(v - t0) / 1e3:6.1f}" for v in row if v > 0]
            print("     w%2d " % wi + " ".join(vals))
    i1 = (d[:, 25, 0] - t0) / 1e3; i2 = (d[:, 24, 0] - t0) / 1e3
    print(f"   ITER1 end (max) {i1.max():.1f} | ITER2 start (max) {i2.max():.1f}")
    en = (d[:, 14, 0] - t0) / 1e3
    print(f"   end     min {en.min():7.1f} max {en.max():7.1f}")


if __name__ == "__main__" and "ncu" not in sys.argv[0]:
    cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
    which = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [0]
    mode = sys.argv[2] if len(sys.argv) > 2 else "check"
    for i in which:
        c = cases[i]
        if mode in ("check", "both"):
            check_case(c)
        if mode == "tl":
            timeline_case(c)
        if mode == "tl2":
            TWICE = True
            timeline_case(c)
            TWICE = False
        if mode == "stop1":
            STOP = 1
            timeline_case(c)
            print("bench stop1", bench_case(c))
            STOP = 0
        if mode == "tlw":
            timeline_case(c, flush=False)
        if mode in ("bench", "both"):
            print(c.get("load"), c["layer"], f"replay {bench_case(c):.1f} us")
