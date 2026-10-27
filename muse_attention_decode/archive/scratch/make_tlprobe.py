TLTXT = '\n# ======================================================== H200 timeline probe at import (clock64 stamps)\ndef _tlp():\n    import time, math, statistics, json as _json\n    T0 = time.time()\n    dev = torch.device("cuda")\n    FP8 = torch.float8_e4m3fn\n    def prn(*a):\n        print(*a, flush=True)\n    def gen(batch, ctx, layer, q_len, spread="fixed", seed=1):\n        g = torch.Generator(device=dev).manual_seed(seed)\n        longest = ctx if spread == "fixed" else math.ceil(ctx * 1.075)\n        if spread == "fixed":\n            seq = torch.full((batch,), ctx, dtype=torch.int64, device=dev)\n        else:\n            u = torch.rand((batch,), generator=g, device=dev)\n            seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)\n        pages_per = seq + q_len\n        max_pages = longest + q_len\n        total = batch * max_pages\n        perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)\n        pt = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)\n        offs = torch.cumsum(pages_per, 0) - pages_per\n        pp, oo = pages_per.tolist(), offs.tolist()\n        for b in range(batch):\n            pt[b, :pp[b]] = perm[oo[b]:oo[b] + pp[b]]\n        kc = torch.randn((total, 1, 2, 64), generator=g, device=dev).to(FP8)\n        vc = torch.randn((total, 1, 2, 64), generator=g, device=dev).to(FP8)\n        qkv = torch.randn((batch, q_len, 2560), generator=g, device=dev).to(torch.bfloat16)\n        positions = (seq[:, None] + torch.arange(q_len, device=dev)).reshape(-1)\n        cache_loc = torch.gather(pt.long(), 1, positions.view(batch, q_len)).reshape(-1)\n        w = 2048 if layer == "sliding" else 0\n        return {"qkv": qkv, "positions": positions, "cache_loc": cache_loc, "cache_seqlens": (seq + q_len).to(torch.int32),\n                "cu_seqlens_q": torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=dev),\n                "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,\n                "k_scale": torch.tensor(1.0, dtype=torch.float32, device=dev), "v_scale": torch.tensor(1.0, dtype=torch.float32, device=dev),\n                "page_table": pt, "seq_lens": seq.to(torch.int32),\n                "config": {"batch": batch, "q_len": q_len, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64, "page_size": 1,\n                           "window": w, "rope_theta": 500000.0 if w else 0.0, "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0}}\n\n\n    flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)\n    def graph(fn):\n        st = torch.cuda.Stream()\n        st.wait_stream(torch.cuda.current_stream())\n        with torch.cuda.stream(st):\n            fn(); fn()\n        torch.cuda.current_stream().wait_stream(st)\n        torch.cuda.synchronize()\n        gr = torch.cuda.CUDAGraph()\n        with torch.cuda.graph(gr):\n            fn()\n        return gr\n    G = globals()\n    specs = [SPECS]\n    prn("TLP", torch.cuda.get_device_name())\n    for tag, names, shapes in specs:\n        kf = G["kernel_fn_" + tag]\n        for (B, layer, L, spread) in shapes:\n            try:\n                d = gen(B, 80000, layer, L, spread)\n                kf(d); torch.cuda.synchronize()\n                ph = G["PH_" + tag]\n                gr = graph(lambda: kf(d))\n                runs = []\n                for rep in range(15):\n                    flush.sum(); ph.zero_(); torch.cuda.synchronize()\n                    gr.replay(); torch.cuda.synchronize()\n                    P = ph.view(-1, 64).cpu().double()\n                    P = P[P[:, 0] > 0]\n                    row = []\n                    for c in range(1, 62):\n                        v = P[:, c]; ok = v > 0\n                        if ok.sum() == 0:\n                            row.append(None); continue\n                        cyc = (v[ok] - P[ok, 62])   # cycles since each CTA\'s start\n                        st = (P[ok, 0] - P[:, 0].min()) / 1e3   # CTA start offset (us, globaltimer)\n                        row.append((cyc.median().item(), cyc.max().item(), cyc.min().item(), st.median().item(), int(ok.sum())))\n                    runs.append(row)\n                prn(f"TLP {tag} B={B} {layer} L={L}: cycles since CTA start (min / p50 / max over CTAs), median of 15 cold replays")\n                order = sorted(range(61), key=lambda c: statistics.median([r[c][0] for r in runs if r[c] is not None]) if any(r[c] is not None for r in runs) else 1e18)\n                for c in order:\n                    vals = [r[c] for r in runs if r[c] is not None]\n                    if not vals:\n                        continue\n                    nm = names.get(str(c + 1), str(c + 1))\n                    prn(f"   {c+1:2d} {nm:24s} min {statistics.median(v[2] for v in vals):7.0f}  p50 {statistics.median(v[0] for v in vals):7.0f}  max {statistics.median(v[1] for v in vals):7.0f}  (n={vals[0][4]})")\n                del d, gr\n                torch.cuda.empty_cache()\n            except Exception as e:\n                prn("TLP ERR", tag, B, layer, L, repr(e)[:300])\n    # SM clock calibration: clock64 vs globaltimer over a spin\n    prn(f"TLP done t={time.time() - T0:.1f}s")\n\ntry:\n    _tlp()\nexcept Exception as _e:\n    print("TLP failed", repr(_e)[:500], flush=True)\n'
# Build one check-run file that holds several submission variants (top-level names suffixed _A, _B, ...) and, at
# import, times them interleaved on every scored shape (judge-style cold-L2 graph replays), printing a per-shape table.
# kernel_fn = the first variant (the judge then runs its own tests/timing on it).
# Usage: python3 make_ab.py out.py variant1.py variant2.py [...]
import ast, re, sys

out = sys.argv[1]
files, cfgs = [], []
for a in sys.argv[2:]:
    if a.startswith("tl="):
        continue
    if a.startswith("cfg="):
        tag, kv = a[4:].split(":", 1)
        cfgs.append((tag, [x.split("=") for x in kv.split(",")]))
    else:
        files.append(a)
tags = "ABCDEFGH"
header = None
parts = []
for tag, path in zip(tags, files):
    src = open(path).read()
    tree = ast.parse(src)
    names = set()
    first_def = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                for e in ([t] if isinstance(t, ast.Name) else list(getattr(t, "elts", []))):
                    if isinstance(e, ast.Name):
                        names.add(e.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    # shared header: everything before the CUDA source
    cut = src.index("CUDA_SRC = r\"\"\"")
    if header is None:
        header = src[:cut]
    body = src[cut:]
    for n in sorted(names, key=len, reverse=True):
        body = re.sub(r"(?<![\w.])" + re.escape(n) + r"\b", n + "_" + tag, body)
    parts.append(f"\n# ======================================================== variant {tag}: {path}\n" + body)


import json as _json2
specs_cli = []
for a in sys.argv[2:]:
    if a.startswith("tl="):
        tag, nm, shp = a[3:].split(":", 2)
        specs_cli.append((tag, _json2.load(open(nm)), shp))
SPECS = ", ".join(f"({tag!r}, {names!r}, {shp})" for tag, names, shp in specs_cli)
text = header + "".join(parts) + "\n\ndef kernel_fn(data: Inputs) -> torch.Tensor:\n    return kernel_fn_A(data)\n" + TLTXT.replace("[SPECS]", "[" + SPECS + "]")
open(out, "w").write(text)
print("wrote", out, len(text), "bytes")
