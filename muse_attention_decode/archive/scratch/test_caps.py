# v382 fallback paths: pretend the GPU has less GPC room, check the affected shapes for correctness and print the splits used
import importlib.util, sys, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
c1, c2 = m._caps()
c1 = dict(c1); c2 = dict(c2)
c1[4] = 28; c1[16] = 5; c1[12] = 5; c1[3] = 30
c2[16] = 12; c2[8] = 15; c2[7] = 30; c2[12] = 13
m._CAPS = (c1, c2)
for c in m.MAX_CLUSTERS: m.MAX_CLUSTERS[c] = min(m.MAX_CLUSTERS[c], c2[c])
for c in m.MAX_CLUSTERS_L1: m.MAX_CLUSTERS_L1[c] = min(m.MAX_CLUSTERS_L1[c], c2[c])
for c in m.MAX_CLUSTERS_H[2]: m.MAX_CLUSTERS_H[2][c] = min(m.MAX_CLUSTERS_H[2][c], c2[c])
for c in m.MAX_CLUSTERS_H[1]: m.MAX_CLUSTERS_H[1][c] = min(m.MAX_CLUSTERS_H[1][c], c1[c])
orig_run = m._module().run
cases = [dict(batch=1, ctx=80000, heads="tp8", layer="full", page=1, dist="coherent", seed=602),
         dict(batch=1, ctx=80000, heads="tp8", layer="full", page=1, q_len=8, dist="coherent", seed=608),
         dict(batch=16, ctx=80000, heads="tp8", layer="sliding", page=1, spread="agentic", dist="soft", seed=603),
         dict(batch=32, ctx=80000, heads="tp8", layer="sliding", page=1, spread="agentic", dist="soft", seed=605),
         dict(batch=16, ctx=80000, heads="tp8", layer="sliding", page=1, q_len=8, spread="agentic", dist="soft", seed=609),
         dict(batch=1, ctx=80000, heads="tp8", layer="sliding", page=1, dist="soft", seed=601),
         dict(batch=1, ctx=80000, heads="tp8", layer="sliding", page=1, q_len=8, dist="soft", seed=607)]
class Spy:
    def __init__(self, mod): self.mod = mod
    def __getattr__(self, n):
        f = getattr(self.mod, n)
        if n != "run": return f
        def g(*a):
            print("   run: B L =", a[12], a[13], "K C =", a[19], a[20], "chunk", a[21], flush=True)
            return f(*a)
        return g
m._mod = Spy(m._module())
for case in cases:
    data = ref.generate_input(**case, device="cuda")
    out = m.kernel_fn(data); torch.cuda.synchronize()
    ok, msg = ref.check_implementation(data, ref.collect(data, out))
    print(case["batch"], case["layer"], case.get("q_len", 1), "PASS" if ok else "FAIL", msg[:50], flush=True)
