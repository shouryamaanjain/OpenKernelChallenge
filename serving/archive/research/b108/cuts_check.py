"""The real pipeline_cuts / pipeline_outboxes at tonight's flags, for every pass size."""
import sys, types, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness
src = harness.extract_lsp_source()
par = types.SimpleNamespace(layernorm_sp_pipeline_part_tokens=16384, tp_group=types.SimpleNamespace(world_size=8))
import typing, contextlib
ns = dict(get_parallel=lambda: par, torch=types.SimpleNamespace(Tensor=object, cuda=types.SimpleNamespace(Stream=object), dtype=object), contextlib=contextlib, functools=__import__("functools"), Optional=typing.Optional,
          time=None, Pipeline=None, PullTransport=None, eager_on_graph=lambda capture_stub: (lambda f: f))
exec(compile(src, "lsp", "exec"), ns)
MAXR = 49152
parts_max, part_rows = ns["pipeline_outboxes"](MAXR)
H = 8192
cap = 2 * part_rows * H
print("outboxes: parts", parts_max, "part_rows", part_rows, "capacity B", cap)
hist, worst = {}, 0
bad = []
for n in range(1, MAXR + 1):
    cuts = ns["pipeline_cuts"](n)
    bounds = list(zip([0, *cuts], [*cuts, n]))
    k = len(bounds)
    hist[k] = hist.get(k, 0) + 1
    if k == 1:
        continue
    for i, (a, b) in enumerate(bounds):
        rows = b - a
        padded = -(-rows // 8) * 8
        # largest exchange of a part: [padded, H] bf16 partial (o_proj / experts)
        if padded * H * 2 > cap:
            bad.append((n, i, rows))
        if i < k - 1 and rows % 8:
            bad.append((n, i, "non-last part not a multiple of tp"))
        worst = max(worst, padded)
        # taps: 5 x H bf16 per shard row
        if (padded // 8) * 5 * H * 2 > cap:
            bad.append((n, i, "taps"))
print("pass sizes 1..49152 by part count:", hist)
print("largest padded part rows:", worst, " violations:", bad[:5], len(bad))
for n in (49152, 40960, 36864, 36863, 32768, 20480, 20479, 16384):
    print(n, ns["pipeline_cuts"](n))
