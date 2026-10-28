"""H200 probe: cost of cold CODE in the whole layer. Two copies of the prepared state (same values, different addresses)
and two copies of each case's inputs: B after a 256 MB flush (code + data cold) vs B right after a run of A (code warm,
B's data still cold). Prints 'CC shape: cold X warm-code Y diff Z us' (medians). T <= 32 shapes only (no cuBLAS state).
usage: python make_coldcode_probe.py layer.py out.py"""
import sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
tl = open("/home/ubuntu/okc-work/muse_decode_layer/dev/make_tl.py").read()
probe = tl[tl.index("PROBE = r'''") + len("PROBE = r'''"):tl.index("'''\ni = s.index")]
k0 = probe.index("            # local_start as the judge sets it")
k1 = probe.index("            del g, kc, vc, data")
body = r'''            if T > 32:
                continue
            def _clone(v):
                if torch.is_tensor(v):
                    return v.clone()
                if isinstance(v, tuple):
                    return tuple(_clone(x) for x in v)
                if isinstance(v, list):
                    return [_clone(x) for x in v]
                if isinstance(v, dict):
                    return {kk: _clone(x) for kk, x in v.items()}
                return v
            _ids = kernel_fn(data, st)[2]
            torch.cuda.synchronize()
            _pairs = torch.bincount((_ids.long() // 32).flatten(), minlength=8)
            data["local_start"].fill_(32 * int(_pairs.argmax().item()))
            dataB = _clone(data)
            torch.cuda.synchronize()
            gs = []
            for d_, s_st in ((data, st), (dataB, stB)):
                s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_):
                    for _ in range(2):
                        kernel_fn(d_, s_st)
                torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
                g_ = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_):
                    kernel_fn(d_, s_st)
                torch.cuda.synchronize()
                gs.append(g_)
            gA, gB = gs
            for _ in range(3):
                flush.sum(); gA.replay(); gB.replay()
            torch.cuda.synchronize()
            cold, warm = [], []
            for r in range(24):
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                if r % 2 == 0:
                    flush.sum(); e0.record(); gB.replay(); e1.record()
                    torch.cuda.synchronize(); cold.append(e0.elapsed_time(e1) * 1e3)
                else:
                    flush.sum(); gA.replay(); e0.record(); gB.replay(); e1.record()
                    torch.cuda.synchronize(); warm.append(e0.elapsed_time(e1) * 1e3)
            mc, mw = statistics.median(cold), statistics.median(warm)
            print(f"CC {lname:3s} {layer:7s}: cold {mc:7.1f} warm-code {mw:7.1f} diff {mc - mw:6.2f} us", flush=True)
            del gA, gB, dataB
'''
probe = probe[:k0] + body + probe[k1:].replace("            del g, kc, vc, data", "            del kc, vc, data", 1)
probe = probe.replace("def _tl_probe(st):", "def _cc_probe(st):").replace('print(f"TL done', 'print(f"CC done')
# the second state: cloned once at the probe start
probe = probe.replace("    t_start = time.time()\n", "    t_start = time.time()\n    stB = None\n", 1)
probe = probe.replace("    shapes = [", "    def _clone0(v):\n        if torch.is_tensor(v):\n            return v.clone()\n        if isinstance(v, tuple):\n            return tuple(_clone0(x) for x in v)\n        if isinstance(v, list):\n            return [_clone0(x) for x in v]\n        if isinstance(v, dict):\n            return {kk: _clone0(x) for kk, x in v.items()}\n        return v\n    stB = _clone0(st)\n    shapes = [", 1)
i = s.index("\n\ndef _unpermute_quads(")
s = s[:i] + probe + s[i:]
old = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old) == 1
s = s.replace(old, "    _lt_tune(st, dev)\n    try:\n        _cc_probe(st)\n    except Exception as _e:\n        import traceback\n        print('CC failed:', repr(_e), traceback.format_exc()[-2000:], flush=True)\n    return st\n")
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
