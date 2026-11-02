"""In-layer MoE routings for MoE-kernel labs (for the muse_moe_w4a16 session).

layer_routing(tokens, seed=0, layer="sliding") -> dict with
    topk_ids     int32 [M, 8]   global expert ids (0..255), as the layer's reference routes them
    topk_weights float32 [M, 8] the reference's normalized top-k weights
    local_start  int            the busiest 32-expert range (how the judge sets it)
    p            bfloat16 [M, 4096] the MoE input (pooler -> RMSNorm -> (1 + pre_expert_norm)), i.e. hidden_states
for M = tokens in {1, 8, 16, 32, 128, 256} mapped to the scored layer cases (decode 1/16/32: batch M, q_len 1; verify
1/16/32: batch M/8, q_len 8), ctx 80000, page 1, dist soft, agentic spread for batch > 1, the judge-like router seed
used by the layer session's tools (MUSE_RS env overrides). Results are cached under share/cache/.
Runs the layer's reference front end (fp32 attention over the full context): ~seconds per call on an H100.
"""
import os, sys, functools, importlib.util
import torch

_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # muse_decode_layer
_RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
_CASES = {1: (1, 1), 16: (16, 1), 32: (32, 1), 8: (1, 8), 128: (16, 8), 256: (32, 8)}


@functools.cache
def _ref():
    sys.path.insert(0, _DIR)
    spec = importlib.util.spec_from_file_location("layer_reference", os.path.join(_DIR, "reference.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@functools.cache
def _weights():
    r = _ref()
    return r.generate_weights(r.WEIGHTS_SEED, device="cuda", router_seed=_RS)


def layer_routing(tokens, seed=0, layer="sliding"):
    assert tokens in _CASES, f"tokens must be one of {sorted(_CASES)}"
    os.makedirs(os.path.join(_DIR, "share", "cache"), exist_ok=True)
    fn = os.path.join(_DIR, "share", "cache", f"route_M{tokens}_{layer}_s{seed}_rs{_RS}.pt")
    if os.path.exists(fn):
        return torch.load(fn, map_location="cuda")
    r, w = _ref(), _weights()
    batch, q_len = _CASES[tokens]
    kw = dict(batch=batch, ctx=80000, layer=layer, page=1, dist="soft")
    if q_len > 1:
        kw["q_len"] = q_len
    if batch > 1:
        kw["spread"] = "agentic"
    with torch.no_grad():
        d = r.generate_input(**kw, seed=10_000 + seed)
        front = r.ref_front(d, w)
        ids = front["biased"].topk(r.TOP_K, dim=-1).indices
        picked = front["scores"].gather(1, ids)
        tw = picked / (picked.sum(-1, keepdim=True) + r.ROUTE_EPS) * r.ROUTE_SCALE
        ls = 32 * int(torch.bincount((ids // 32).flatten(), minlength=8).argmax())
        p = front["h"] @ w["pooler"].float().T
        p = r._rms(p) * (1.0 + w["pre_expert_norm"].float())
    out = {"topk_ids": ids.to(torch.int32).contiguous(), "topk_weights": tw.float().contiguous(), "local_start": ls,
           "p": p.to(torch.bfloat16).contiguous()}
    torch.save(out, fn)
    return out


if __name__ == "__main__":   # smoke test: python share/layer_routes.py
    for M in (32, 256):
        o = layer_routing(M, seed=0)
        ids = o["topk_ids"].long() - o["local_start"]
        loc = ids[(ids >= 0) & (ids < 32)]
        cnt = torch.bincount(loc, minlength=32)
        print(M, "local_start", o["local_start"], "distinct", int((cnt > 0).sum()), "routes", int(cnt.sum()),
              "top", sorted(cnt.tolist(), reverse=True)[:5], "p", tuple(o["p"].shape))
