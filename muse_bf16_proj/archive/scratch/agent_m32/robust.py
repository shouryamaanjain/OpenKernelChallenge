# Robustness of a built submission on other weight seeds (agent_m32, Oct 29).
# For each seed: run the submission's prepare() with graph capture and timing stubbed out (only preparation + the
# tuner's FP64 correctness gate run), record every skipped / failed / rejected candidate per shape, then check every
# surviving candidate on one-hot probe rows aimed at the escape columns (scratch/pp/candcheck.py's test: bitwise vs
# the bf16-rounded FP64 reference, router: per-row rel error < 1e-3).
# usage (container, under the GPU lock): python robust.py <sub.py> <seed,seed,...> [out.json]
#   env ONLY=layer[,layer]  restricts the shapes; NOCHK=1 skips the probe-row checks
import importlib.util, io, json, os, re, sys, time, contextlib
import torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline as _li

sub_path, seeds = sys.argv[1], [int(s) for s in sys.argv[2].split(',')]
outp = sys.argv[3] if len(sys.argv) > 3 else None
spec = importlib.util.spec_from_file_location('subm', sub_path)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
tag = os.path.basename(sub_path).replace('.py', '').replace('.', '_')
# private extension cache (the shared name "muse_proj_v56" is rebuilt by every session that loads another version)
M.load_inline = lambda name, **kw: _li("m32rob_" + tag, **kw)
M._graph = lambda fn: fn
M._time = lambda graphs, reps=0: [1e-3 * (i + 1) for i in range(len(graphs))]
only = os.environ.get('ONLY')
if only:
    M.CANDS = {k: v for k, v in M.CANDS.items() if k[0] in only.split(',')}
dev = 'cuda'
pat_skip = re.compile(r"\[tune\] (\S+) (?:m=(\d+) )?(\(.*?\)) (skipped|failed|rejected)(.*)")
pat_ok = re.compile(r"\[tune\] (\S+) m=(\d+): (.*?)(?: \| 2nd:.*)?$")
results = {}
for seed in seeds:
    t0 = time.time()
    W = ref.generate_weights(seed)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        st = M.prepare(W)
    log = buf.getvalue()
    bad = []
    for line in log.splitlines():
        mm = pat_skip.match(line)
        if mm or 'no working candidate' in line:
            bad.append(line.strip()[:200])
    surv = {}
    for (layer, m), cands in M.CANDS.items():
        surv[f"{layer}:{m}"] = []
    for line in log.splitlines():
        mm = pat_ok.match(line)
        if mm and '->' in line:
            layer, m = mm.group(1), int(mm.group(2))
            body = line.split(': ', 1)[1].split(' -> ')[0].split(' | 2nd')[0]
            surv[f"{layer}:{m}"] = [c.rsplit(' ', 1)[0] for c in body.split(' | ')]
    chk = {}
    if not os.environ.get('NOCHK'):
        for (layer, m), cands in M.CANDS.items():
            w = W[layer]
            n = 1024 if (layer == "unpooler" and m <= 8) else w.shape[0]
            w = w[:n]
            K = w.shape[1]
            a = w.float().abs() if layer != "router" else w.abs()
            cols = (torch.argsort(a.flatten())[:4 * m] % K).tolist()
            g = torch.Generator(device=dev).manual_seed(7)
            x = torch.zeros((m, K), device=dev, dtype=torch.float32)
            for i in range(m):
                c = cols[i] if i % 2 == 0 else int(torch.randint(K, (1,), generator=g, device=dev))
                x[i, c] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
            x = x.to(torch.bfloat16)
            r = x.double() @ w.double().t()
            odt = torch.float32 if layer == "router" else torch.bfloat16
            for ch in cands:
                if repr(ch) not in surv[f"{layer}:{m}"]:
                    continue
                out = torch.empty((m, n), dtype=odt, device=dev)
                try:
                    M._run(st, layer, ch, x, out); torch.cuda.synchronize()
                except Exception as e:
                    chk[f"{layer}:{m}:{ch!r}"] = f"RUN FAILED {str(e)[:80]}"; continue
                if layer == "router":
                    d = float(((out.double() - r).norm(dim=-1) / r.norm(dim=-1).clamp(min=1e-30)).max())
                    if not d < 1e-3: chk[f"{layer}:{m}:{ch!r}"] = f"MISMATCH {d:.2e}"
                else:
                    d = float((out.double() - r.to(torch.bfloat16).double()).abs().max())
                    if d != 0.0: chk[f"{layer}:{m}:{ch!r}"] = f"MISMATCH {d:.3e}"
    results[seed] = dict(bad=bad, surv=surv, chk=chk, choice={f"{k[0]}:{k[1]}": repr(v) for k, v in st["choice"].items()})
    print(f"== seed {seed}: {len(bad)} skipped/failed/rejected lines, {len(chk)} probe-row problems, {time.time() - t0:.0f}s", flush=True)
    for b in bad: print("   ", b, flush=True)
    for k, v in chk.items(): print("    CHK", k, v, flush=True)
    del st
    torch.cuda.empty_cache()
if outp:
    json.dump(results, open(outp, 'w'), indent=1)
print("done")
