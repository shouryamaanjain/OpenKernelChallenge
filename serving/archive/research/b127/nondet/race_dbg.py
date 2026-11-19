"""nondet race DETECTOR (needs the v26dbg overlay: _apply_lookup(dbg=...) stores the key each thread read).
race amplifier: graph replays of the tree's default lookup (K calls per graph, every output kept and compared).
_apply_lookup is relaunched with num_warps=NW (monkeypatch of the module global the wrapper calls) to widen the
load-all / store-one race on best[row]; optional side-stream memory load runs concurrently.
  python3 race.py R K NW[,NW..] BS[,BS..] HIST[,HIST..] load|noload"""
import sys, time
import numpy as np
import torch
from sglang.kernels.ops.speculative import dflash

R, K = int(sys.argv[1]), int(sys.argv[2])
NWS = [int(x) for x in sys.argv[3].split(",")]
BS = [int(x) for x in sys.argv[4].split(",")]
HISTS = sys.argv[5].split(",")
LOAD = sys.argv[6] == "load"
SLOTS = 7
width = dflash.W
orig = dflash._apply_lookup


class Launch:
    def __init__(self, nw):
        self.nw = nw

    def __getitem__(self, grid):
        f = orig[grid]
        return lambda *a, **k: f(*a, num_warps=self.nw, **k)


side = torch.cuda.Stream()
big = torch.empty(32 << 20, dtype=torch.float32, device="cuda") if LOAD else None   # 128 MB
big2 = torch.empty_like(big) if LOAD else None
grand_calls = grand_bad = 0
for bs in BS:
    for hist in HISTS:
        rng = np.random.default_rng(593 + bs)
        pool = torch.empty((bs + 1, width), dtype=torch.int32, device="cuda")
        rows = torch.arange(1, bs + 1, device="cuda")
        positions = rows.new_full((bs, SLOTS + 1), width - 1)
        best = pool.new_full((bs + 1,), -1)
        out = rows.new_empty((bs, SLOTS))
        greedy = rows.new_ones(bs, dtype=torch.uint8)
        a = np.arange(bs) % SLOTS
        hs = rng.normal(0, 0.25, (bs, SLOTS, 16, 16)).astype(np.float32)
        hs[..., 0] += 12
        hs[np.arange(0, bs, 2), a[::2]] = 0
        if bs >= 3:
            hs[np.arange(1, bs, 4), a[1::4], 0] -= 9
        scores = torch.from_numpy(hs).cuda()
        if hist == "periodic":
            rings = np.tile(np.arange(width, dtype=np.int32) % 4, (bs + 1, 1))
            expected_copy = rings[1:, :SLOTS]
        else:
            rings = rng.integers(100, 32000, size=(bs + 1, width), dtype=np.int32)
            rings[:, 300:316] = np.arange(16)
            rings[:, -16:] = rings[:, 300:316]
            expected_copy = rings[1:, 316: 316 + SLOTS]
        pool.copy_(torch.from_numpy(rings))
        walk = np.where(np.arange(SLOTS) < a[:, None], expected_copy, rng.integers(40000, 50000, size=(bs, SLOTS)))
        staged = torch.from_numpy(walk).cuda()
        outs = rows.new_empty((K, bs, SLOTS))
        dbg = pool.new_zeros((bs, 128))
        dbgs = pool.new_zeros((K, bs, 128))

        def call():
            out.copy_(staged)
            dflash.substitute_lookup(pool, rows, positions[:, 0], best, out, greedy, scores, dbg=dbg)

        dflash._apply_lookup = orig
        refs = []
        for _ in range(3):
            call(); refs.append(out.cpu().numpy().copy())
        ref = refs[0]
        assert all(np.array_equal(r, ref) for r in refs)
        nsub = int((ref != walk).any(1).sum())
        for nw in NWS:
            dflash._apply_lookup = Launch(nw)
            call(); torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for i in range(K):
                    call()
                    outs[i].copy_(out)
                    dbgs[i].copy_(dbg)
            bad_calls = bad_rows = 0
            raced_ctas = raced_threads = raced_and_wrong = 0
            t0 = time.time()
            for r in range(R):
                if LOAD:
                    with torch.cuda.stream(side):
                        for _ in range(12):
                            big2.copy_(big)
                g.replay()
                torch.cuda.current_stream().synchronize()
                o = outs.cpu().numpy()
                diff = (o != ref[None]).any(2)
                bad_calls += int(diff.any(1).sum()); bad_rows += int(diff.sum())
                d = dbgs.cpu().numpy()
                lag = (d != d[:, :, :1]) & (d < 0) & (d[:, :, :1] >= 0)   # thread read -1, thread 0 read the key
                cta = lag.any(2)
                raced_ctas += int(cta.sum()); raced_threads += int(lag.sum()); raced_and_wrong += int((cta & diff).sum())
                if LOAD and r % 8 == 7:
                    side.synchronize()
            torch.cuda.synchronize()
            dt = time.time() - t0
            grand_calls += R * K; grand_bad += bad_calls
            print(f"bs {bs:2d} {hist:8s} nw {nw:2d} load {int(LOAD)}: rows substituted {nsub}; calls {R*K}, wrong calls {bad_calls}, wrong rows {bad_rows} | CTAs where a warp read -1: {raced_ctas} (threads {raced_threads}), of which wrong {raced_and_wrong}  ({dt:.1f}s)", flush=True)
            del g
        dflash._apply_lookup = orig
print(f"TOTAL calls {grand_calls}, wrong calls {grand_bad}")
