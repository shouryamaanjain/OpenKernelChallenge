"""Synchronous vs pipelined ("asynchronous") sequence-parallel prefill on recorded routing, CPU only.

    docker exec -e CUDA_VISIBLE_DEVICES= -w /tmp okc-serve nice -n 19 python3 /work/serving/rig/analysis/async_sp_sim.py

A prefill pass of K micro-batches (K = 2: the two 16,384-row halves of a 32,768-row chunk). Per layer a micro-batch
goes through four compute stages on every rank, each fed by an exchange with all the peers:
    x1 normalized hidden gather -> c1 qkv GEMM + attention          (rank-balanced)
    x2 attention output rows    -> c2 o_proj + norm + router + pre-expert projection, on the shard
    x3 expert input gather      -> c3 experts of this rank          (rank-IMBALANCED: recorded routes)
    x4 expert output reduce     -> c4 post-expert projection + residual, on the shard
Models:
  sync    one micro-batch after another; a stage starts on every rank when the slowest rank is through the stage
          before and the collective (bytes / bw_sync + fixed) is done.           sum over layers of max over ranks
  static  one compute stream per rank running the micro-batches' stages in one fixed interleaved order (micro-batch
          j behind micro-batch j-1 by `lag` stages); exchanges are pulls (copy engines, no SMs) that start when every
          peer is through the producing stage and overlap whatever the compute stream runs.
  ps      one compute stream per micro-batch; a rank's runnable micro-batches share the GPU (each at eff / n).
  bound   busiest rank's total compute (nothing can beat it).
Times are ms for 16,384 rows on the judge (rig/RESEARCH_LOG.md time map); the expert stage is linear in a rank's routes.
"""
import argparse
import importlib.util

import numpy as np

spec = importlib.util.spec_from_file_location("sim", "/work/serving/research/b33/eplb_cost_sim.py")
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
E, R, PER = sim.E, sim.R, sim.PER
MIB = 1.048576e6


def lend(c, pairs):
    """The lending rule of lend_rule_sim.py ("fit"), returning the ranks' loads. c [E] routes of one layer."""
    c = c.reshape(R, PER)
    load = c.sum(1)
    order = np.argsort(-load, kind="stable")
    new = load.astype(np.int64).copy()
    for i in range(pairs):
        d, b = int(order[i]), int(order[R - 1 - i])
        gap2 = int(load[d] - load[b])
        if gap2 <= 0:
            continue
        ks = np.minimum(8, (8 * gap2 + c[d]) // np.maximum(2 * c[d], 1))
        err = np.abs(gap2 * 8 - 2 * c[d] * ks)
        err[c[d] == 0] = np.iinfo(np.int64).max
        e = int(err.argmin())
        move = int(c[d, e]) * int(ks[e]) // 8
        new[d] -= move
        new[b] += move
    return new


def micro_batches(files, rows, per_pass, pairs):
    """Passes of `per_pass` consecutive micro-batches of `rows` rows of one prompt: [passes, per_pass, L, R] loads
    relative to the mean rank."""
    out = []
    for name in files:
        routes = np.load(f"/work/serving/rig/real/analysis/{name}.npy", mmap_mode="r")
        bounds = np.load(f"/work/serving/rig/real/analysis/{name}.bounds.npy")
        for p in range(len(bounds) - 1):
            s0, e0 = int(bounds[p]), int(bounds[p + 1])
            for s in range(s0, e0 - rows * per_pass + 1, rows * per_pass):
                one = []
                for j in range(per_pass):
                    blk = np.asarray(routes[s + j * rows:s + (j + 1) * rows]).astype(np.int64)
                    rel = np.zeros((blk.shape[1], R))
                    for li in range(blk.shape[1]):
                        c = np.bincount(blk[:, li, :].reshape(-1), minlength=E)[:E]
                        load = lend(c, pairs) if pairs else c.reshape(R, PER).sum(1)
                        rel[li] = load / load.mean()
                    one.append(rel)
                out.append(np.stack(one))
    return np.stack(out)


class Model:
    def __init__(self, a, scale):
        self.c = np.array([a.c1, a.c2 + a.u_compute, a.c3, a.c4]) * scale  # compute per stage
        self.x = np.array([a.x1, a.x2, a.x3, a.x4]) * MIB * scale  # bytes into a rank before each stage
        self.a = a

    def work(self, rel):
        """[L, 4, R] compute ms of one micro-batch"""
        w = np.empty((rel.shape[0], 4, R))
        w[:] = self.c[None, :, None]
        w[:, 2, :] = self.c[2] * rel
        return w

    def sync(self, rel):
        w = self.work(rel)
        comm = (self.x / (self.a.bw_sync * 1e9) * 1e3 + self.a.fixed_sync).sum()
        return float(w.max(2).sum() + rel.shape[0] * (comm + self.a.u_sync))

    def pull_ms(self, stage):
        return self.x[stage] / (self.a.bw_pull * 1e9) * 1e3 + self.a.fence

    def static(self, rels, lag):
        """rels [K, L, R]. One compute stream per rank, fixed order. Returns the makespan."""
        K, L = rels.shape[0], rels.shape[1]
        works = [self.work(rels[j]).reshape(L * 4, R) for j in range(K)]
        order = sorted(((i + j * lag, j, i) for j in range(K) for i in range(L * 4)))
        free = np.zeros(R)
        done = [np.zeros((L * 4, R)) for _ in range(K)]
        for _, j, i in order:
            if i == 0:
                ready = np.zeros(R)
            else:
                prev = done[j][i - 1]
                # A rank's own rows are there when it is through; the peers' rows after the slowest peer and the pull.
                top = np.sort(prev)[::-1]
                slowest_peer = np.where(prev == top[0], top[1] if (prev == top[0]).sum() == 1 else top[0], top[0])
                ready = np.maximum(prev, slowest_peer + self.pull_ms(i % 4))
            start = np.maximum(free, ready)
            done[j][i] = start + works[j][i]
            free = done[j][i]
        return float(max(d[-1].max() for d in done))

    def ps(self, rels, eff, lag_ms):
        """One compute stream per micro-batch; runnable ones on a rank share it. Micro-batch j may start at j * lag_ms."""
        K, L = rels.shape[0], rels.shape[1]
        n = L * 4
        works = np.stack([self.work(rels[j]).reshape(n, R) for j in range(K)])  # [K, n, R]
        idx = np.zeros((K, R), dtype=np.int64)  # stage a (micro-batch, rank) is at
        rem = works[:, 0, :].copy()
        state = np.zeros((K, R), dtype=np.int64)  # 0 running, 1 waiting for the peers, 2 pulling, 3 finished, 4 not started
        until = np.zeros((K, R))
        fin = np.full((K, n, R), np.inf)
        for j in range(1, K):
            state[j] = 2
            until[j] = j * lag_ms
        t = 0.0
        while (state != 3).any():
            running = state == 0
            cnt = running.sum(0)
            rate = np.where(cnt > 1, eff / np.maximum(cnt, 1), 1.0)[None, :] * running
            with np.errstate(divide="ignore", invalid="ignore"):
                dt_run = np.where(running, rem / np.where(rate > 0, rate, 1), np.inf)
            dt_pull = np.where(state == 2, until - t, np.inf)
            dt = min(dt_run.min(), dt_pull.min())
            assert np.isfinite(dt), "deadlock"
            t += dt
            rem = rem - rate * dt
            ended = running & (rem <= 1e-9)
            for j, r in zip(*np.nonzero(ended)):
                fin[j, idx[j, r], r] = t
                idx[j, r] += 1
                state[j, r] = 3 if idx[j, r] == n else 1
            arrived = (state == 2) & (until <= t + 1e-9)
            for j, r in zip(*np.nonzero(arrived)):
                state[j, r] = 0
                rem[j, r] = works[j, idx[j, r], r]
            for j, r in zip(*np.nonzero(state == 1)):
                i = idx[j, r]
                peers = np.delete(fin[j, i - 1], r)
                if np.isfinite(peers).all():
                    state[j, r] = 2
                    until[j, r] = max(t, peers.max() + self.pull_ms(i % 4))
        return t

    def bound(self, rels):
        return float(sum(self.work(rels[j]).sum((0, 1)) for j in range(rels.shape[0])).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="routes_long_place1,routes_long_gen1")
    ap.add_argument("--c1", type=float, default=2.05, help="qkv GEMM 0.80 + attention 1.25")
    ap.add_argument("--c2", type=float, default=0.63, help="o_proj 0.33 + shard side 0.30")
    ap.add_argument("--c3", type=float, default=2.94, help="experts, the mean rank")
    ap.add_argument("--c4", type=float, default=0.30)
    ap.add_argument("--x1", type=float, default=224.0, help="MiB into a rank")
    ap.add_argument("--x2", type=float, default=28.0)
    ap.add_argument("--x3", type=float, default=112.0)
    ap.add_argument("--x4", type=float, default=112.0)
    ap.add_argument("--bw-sync", type=float, default=350.0, help="GB/s, NCCL")
    ap.add_argument("--fixed-sync", type=float, default=0.15, help="ms per collective")
    ap.add_argument("--bw-pull", type=float, default=300.0)
    ap.add_argument("--fence", type=float, default=0.03, help="ms from the last peer's stage end to the pull's start")
    ap.add_argument("--u-compute", type=float, default=0.0, help="unexplained time that is compute")
    ap.add_argument("--u-sync", type=float, default=0.85, help="unexplained time that only the synchronous form pays")
    ap.add_argument("--lend-pairs", type=int, default=2)
    ap.add_argument("--passes", type=int, default=0, help="first N passes only")
    ap.add_argument("--shapes", default="16384x2,8192x4,8192x2,16384x4", help="ROWSxPARTS of a pass, comma-separated")
    ap.add_argument("--quick", action="store_true", help="lending on only, static model with lags 0-2 only")
    a = ap.parse_args()
    files = a.files.split(",")
    shapes = [tuple(int(v) for v in shape.split("x")) for shape in a.shapes.split(",")]
    for pairs in ([a.lend_pairs] if a.quick else sorted({0, a.lend_pairs})):
        for rows, K in shapes:
            rels = micro_batches(files, rows, K, pairs)
            if a.passes:
                rels = rels[:a.passes]
            m = Model(a, rows / 16384)
            L = rels.shape[2]
            per = 16384 / rows / K / L  # to ms per layer per 16,384 rows
            sync = np.array([sum(m.sync(p[j]) for j in range(K)) for p in rels]) * per
            bound = np.array([m.bound(p) for p in rels]) * per
            busiest = float(np.mean(rels.max(3)))
            print(f"\nlending pairs {pairs}, {K} micro-batches of {rows} rows, {len(rels)} passes; busiest rank / mean "
                  f"{busiest:.3f}; per layer per 16,384 rows: sync {sync.mean():.2f} ms, compute bound {bound.mean():.2f} ms")
            for lag in ((0, 1, 2) if a.quick else (0, 1, 2, 4, 8, 16)):
                st = np.array([m.static(p, lag) for p in rels]) * per
                print(f"  static, lag {lag:2d} stages: {st.mean():.2f} ms  (x{sync.mean() / st.mean():.3f} of sync)")
            for eff in (() if a.quick else (1.0, 0.9)):
                for lag_ms in (0.0, 3.0):
                    ps = np.array([m.ps(p, eff, lag_ms * rows / 16384) for p in rels]) * per
                    print(f"  ps, efficiency {eff:.1f}, start lag {lag_ms:.0f} ms: {ps.mean():.2f} ms  "
                          f"(x{sync.mean() / ps.mean():.3f} of sync)")


if __name__ == "__main__":
    main()
