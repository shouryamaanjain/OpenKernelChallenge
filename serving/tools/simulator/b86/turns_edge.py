"""Edge cases of Pipeline's turn-taking without a GPU (real class, stub torch): a part that raises at stage K, parts
with different numbers of exchanges, keep_order at every stage, one part, many parts. Each case runs under a 20 s
watchdog: a hang is reported, not waited for.   python3 turns_edge.py <layernorm_sp_pipeline.py>"""
import contextlib, importlib.util, sys, threading, types
torch = types.ModuleType("torch")
null = lambda *a, **k: contextlib.nullcontext()
torch.cuda = types.SimpleNamespace(Stream=object, current_device=lambda: 0, current_stream=lambda: None, device=null, stream=null)
torch.is_grad_enabled = lambda: False; torch.is_inference_mode_enabled = lambda: False
torch.inference_mode = null; torch.set_grad_enabled = null; torch.Tensor = object; torch.dtype = object
sys.modules["torch"] = torch
spec = importlib.util.spec_from_file_location("plp", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def case(name, stages, raise_at=None, order_every=1):
    """stages[j] = exchanges of part j; raise_at = (part, stage) or None."""
    parts = len(stages); order, active, out = [], [], {}
    pl = m.Pipeline(exchange_streams=[None] * parts, save_state=lambda: None, restore_state=lambda s: None)

    def body(j):
        for k in range(stages[j]):
            if hasattr(pl, "keep_order") and k % order_every == 0:
                pl.keep_order(k // order_every)
            active.append(j); assert len(active) == 1, "two parts at once"
            order.append((j, k)); active.pop()
            if raise_at == (j, k):
                raise RuntimeError("injected")
            pl.hand_over()
        return j

    def go():
        try:
            out["res"] = pl.run([(lambda j=j: body(j)) for j in range(parts)])
        except BaseException as e:
            out["err"] = repr(e)

    t = threading.Thread(target=go, daemon=True); t.start(); t.join(20)
    if t.is_alive():
        print(f"HANG  {name}: order so far {order[-12:]}"); return False
    pos = {x: i for i, x in enumerate(order)}
    overtook = [(j, k) for (j, k) in order if j and (j - 1, k) in pos and pos[(j, k)] < pos[(j - 1, k)]]
    if raise_at is None:
        ok = out.get("res") == list(range(parts)) and sorted(order) == [(j, k) for j in range(parts) for k in range(stages[j])] and not overtook
    else:
        ok = "injected" in out.get("err", "") and not overtook
    print(f"{'ok   ' if ok else 'FAIL '} {name}: {out.get('err') or ''} {len(order)} stages run; first: "
          + " ".join("ABCDEFGH"[j] + str(k + 1) for j, k in order[:14]) + (f"; overtook {overtook[:3]}" if overtook else ""))
    return ok


ok = True
for n in (1, 2, 3, 4, 5, 8):
    ok &= case(f"{n} parts, 10 exchanges each", [10] * n)
    ok &= case(f"{n} parts, keep_order every 5", [12] * n, order_every=5)
ok &= case("4 parts, last part longer", [10, 10, 10, 14])
ok &= case("4 parts, first part shorter", [6, 10, 10, 10])
ok &= case("4 parts, part 0 has 2 exchanges (ends before all are admitted)", [2, 9, 9, 9])
ok &= case("5 parts, part 0 has 1 exchange", [1, 7, 7, 7, 7])
ok &= case("3 parts with 1 exchange each", [1, 1, 1])
for ra in ((0, 0), (0, 1), (0, 5), (1, 0), (1, 3), (2, 0), (3, 0), (3, 4)):
    ok &= case(f"4 parts, part {ra[0]} raises at its stage {ra[1] + 1}", [10] * 4, raise_at=ra)
ok &= case("2 parts, part 1 raises at stage 3", [10] * 2, raise_at=(1, 2))
ok &= case("8 parts, part 7 raises at stage 1", [10] * 8, raise_at=(7, 0))
print("ALL OK" if ok else "SOME FAILED")
