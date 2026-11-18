"""Turn order of Pipeline (no GPU): each part's body calls hand_over() at each of its exchanges; print the order of
(part, stage) for 2 and 4 parts and check: parts never run at once, part j's stage k comes after part j - 1's stage k,
every stage runs once."""
import importlib.util, sys, types, threading
torch = types.ModuleType("torch"); torch.cuda = types.SimpleNamespace(Stream=object, current_device=lambda: 0, current_stream=lambda: None,
    device=lambda d: __import__("contextlib").nullcontext(), stream=lambda s: __import__("contextlib").nullcontext())
torch.is_grad_enabled = lambda: False; torch.is_inference_mode_enabled = lambda: False
torch.inference_mode = lambda m=True: __import__("contextlib").nullcontext(); torch.set_grad_enabled = lambda g: __import__("contextlib").nullcontext()
torch.Tensor = object; torch.dtype = object
sys.modules["torch"] = torch
np = types.ModuleType("numpy"); sys.modules.setdefault("numpy", np)
spec = importlib.util.spec_from_file_location("plp", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
for parts, stages in ((2, 6), (3, 7), (4, 8), (8, 12)):
    order, active = [], []
    pl = m.Pipeline(exchange_streams=[None] * parts, save_state=lambda: None, restore_state=lambda s: None)
    def body(j):
        for k in range(stages):
            if k % 5 == 0:
                pl.keep_order(k // 5)
            active.append(j); assert len(active) == 1, "two parts at once"
            order.append((j, k)); active.pop()
            pl.hand_over()
        return j
    res = pl.run([(lambda j=j: body(j)) for j in range(parts)])
    assert res == list(range(parts)) and sorted(order) == [(j, k) for j in range(parts) for k in range(stages)]
    pos = {x: i for i, x in enumerate(order)}
    assert all(pos[(j, k)] > pos[(j - 1, k)] for j in range(1, parts) for k in range(stages)), "a part overtook the one before it"
    print(parts, "parts:", " ".join("ABCDEFGH"[j] + str(k + 1) for j, k in order[:26]), "...")
