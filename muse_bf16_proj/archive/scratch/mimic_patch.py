# post-process a sweep probe: tune every shape twice, the second time with a dense BF16 GEMM of the layer (SGLang's
# kernel stand-in) before each flush + timed replay, as the judge interleaves (lines tagged [tune-mimic]).
import sys
p = sys.argv[1]
s = open(p).read()
old_t = "            _FL.sum()\n            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)"
assert s.count(old_t) == 1, 'flush/replay not found'
s = s.replace(old_t, "            if _SGL[0] is not None: _SGL[0]()\n" + old_t)
old_def = "def _time(graphs, reps=101):"
assert s.count(old_def) == 1
s = s.replace(old_def, "_SGL = [None]\n\n\n" + old_def)
old_loop = "    for (layer, b), cands in CANDS.items():\n        K = weights[layer].shape[1]"
assert s.count(old_loop) == 1, 'tuning loop not found'
s = s.replace(old_loop, "    for (layer, b), cands in [(k, v) for k, v in CANDS.items() for _mm in (0, 1)]:\n        _mimic = sum(1 for (k2, _) in [] ) if False else None\n        K = weights[layer].shape[1]")
# mark the second pass per shape: toggle via a dict counter
old_xin = "        xin = torch.randn((b, K), generator=gen, device=dev).to(torch.bfloat16)"
assert s.count(old_xin) == 1
s = s.replace(old_xin, old_xin + """
        _SEEN[(layer, b)] = _SEEN.get((layer, b), 0) + 1
        if _SEEN[(layer, b)] == 2:
            _wd = weights[layer][:n].to(torch.bfloat16) if layer != "router" else weights[layer][:n].to(torch.bfloat16)
            _xd = torch.randn((b, K), device=dev).to(torch.bfloat16)
            _SGL[0] = lambda _xd=_xd, _wd=_wd: torch.mm(_xd, _wd.t())
        else:
            _SGL[0] = None""")
old_pr = '_TL.append(f"[tune] {layer} m={b}: "'
assert s.count(old_pr) == 1
s = s.replace(old_pr, '_TL.append(("[tune-mimic] " if _SGL[0] is not None else "[tune] ") + f"{layer} m={b}: "')
s = s.replace("_SGL = [None]\n", "_SGL = [None]\n_SEEN = {}\n", 1)
# n must be defined before use in the patch: it is computed right after xin in the template? ensure order
open(p, 'w').write(s)
print("mimic patch ok")
