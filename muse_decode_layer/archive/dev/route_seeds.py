"""Busiest local expert / pass counts at T=128/256 over random router seeds (layer routing)."""
import json, sys, torch, random
sys.path.insert(0, "/work/muse_decode_layer")
import reference as ref
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
rng = random.Random(1)
for ci in (8, 10):
    c = cases[ci]
    stats = []
    for trial in range(16):
        rs = rng.randrange(1 << 62)
        w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=rs)
        ls = ref.case_fields(c, w)["local_start"]
        d = ref.generate_input(**{**c, "local_start": ls})
        f = ref.ref_front(d, w)
        ids = f["biased"].topk(8, dim=-1).indices
        loc = (ids - ls) % 256
        m = loc < 32
        cnt = torch.bincount(loc[m].flatten(), minlength=32)
        srt = sorted(cnt[cnt > 0].tolist(), reverse=True)
        passes = sum((x + 63) // 64 for x in srt if x >= 9)
        stats.append((srt[0], len(srt), int(m.sum()), passes))
    print(f"case {ci} T={c['batch'] * c.get('q_len', 1)}: (max, distinct, routes, W passes):", stats)
