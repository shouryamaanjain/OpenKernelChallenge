#!/usr/bin/env python3
"""Replay torch's CUDA allocation history of a rig rank (shim RIG_ALLOC_TRACE) in ONE process with the whole card free:
what does the caching allocator hold after a long run of prefill passes of mixed sizes, and which policy bounds it?

Run inside okc-serve (needs torch + the GPU, no other server on the card for the replays):

  alloc_replay.py DIR --analyze                  chunks, sizes, what outlives its pass, streams
  alloc_replay.py DIR --recorded                 replay the recording as it happened (fidelity check against the
                                                 reserved bytes the rank logged)
  alloc_replay.py DIR --ladder [--policy P ...]  replay a judge-like ladder built from the recorded passes
      policies: none | trim:<GiB of idle cache allowed at a pass start> | always (empty the cache at every pass start)
                | cap:<GiB the process may reserve above the level at the first pass>
                | soft:<GiB a pass may reserve above what is live at its start> (PL5n / PL9n: checked at the pass
                  start and after every block of 16 MiB or more, standing in for the SP exchanges; a trim that
                  leaves the pass over its bound raises the bound to what stays plus an eighth of the budget)
"""
import argparse
import collections
import glob
import os
import pickle
import random
import time

G = 2.0**30
M = 2.0**20
TAPS_KB = 0.0
AFTER_LOAD_CONF = ""
ONE_STREAM = False


def load(directory, rank):
    paths = sorted(glob.glob(os.path.join(directory, "alloc-*.pkl")))
    chunks = []
    with open(paths[rank], "rb") as f:
        while True:
            try:
                chunks.append(pickle.load(f))
            except EOFError:
                break
    return paths[rank], chunks


def units(chunks):
    """(rows, events) per large pass: the pass's own events and those of the gap after it."""
    out = []
    for i, (kind, rows, _allocated, _reserved, events) in enumerate(chunks):
        if kind != "pass":
            continue
        tail = chunks[i + 1][4] if i + 1 < len(chunks) and chunks[i + 1][0] == "gap" else []
        out.append((rows, list(events), list(tail)))
    return out


def analyze(chunks):
    print(f"{len(chunks)} chunks")
    born = {}
    lifetimes = collections.Counter()
    survivors = []
    streams = collections.Counter()
    pools = collections.Counter()
    passes = 0
    for index, (kind, rows, allocated, reserved, events) in enumerate(chunks):
        live = peak = 0
        allocs = big = 0
        for action, addr, size, stream, pool in events:
            if action == "alloc":
                born[addr] = (index, size, passes)
                live += size
                peak = max(peak, live)
                allocs += 1
                big += size >= M
                streams[stream] += size
                pools[pool] += size
            elif action == "free_requested":
                origin = born.pop(addr, None)
                live -= size
                if origin is not None and origin[1] >= M and index > 0:
                    lifetimes[min(passes - origin[2], 5)] += 1
                    if passes - origin[2] >= 1 and origin[0] > 0:
                        survivors.append((origin[0], index, origin[1], passes - origin[2]))
        if kind == "pass":
            passes += 1
        if kind == "pass" or index < 2:
            print(
                f"  chunk {index:3d} {kind:4s} rows {rows:6d}: {len(events):6d} events, {allocs:5d} allocs ({big} of 1 MiB+), "
                f"live at peak +{peak / G:.2f} GiB ({peak / max(rows, 1) / 1024:.0f} KB per row), at end {live / G:+.2f}; "
                f"rank: allocated {allocated / G:.2f}, reserved {reserved / G:.2f} GiB"
            )
    print("streams (bytes allocated under each):", {k: f"{v / G:.1f} GiB" for k, v in streams.items()})
    print("pools:", {k: f"{v / G:.1f} GiB" for k, v in pools.items()})
    print("lifetime of 1 MiB+ blocks allocated after the load, in large passes crossed:", dict(sorted(lifetimes.items())))
    by_size = collections.Counter()
    for origin, end, size, crossed in survivors:
        by_size[(round(size / M, 1), crossed, chunks[origin][0])] += 1
    print("1 MiB+ blocks that outlive a large pass (MiB, passes crossed, allocated in) x count:")
    for key, count in sorted(by_size.items(), key=lambda kv: -kv[0][0])[:30]:
        print(f"    {key[0]:9.1f} MiB  crossed {key[1]}  in {key[2]}  x{count}")
    still = [(size, origin) for addr, (origin, size, _p) in born.items() if origin > 0 and size >= M]
    print(f"1 MiB+ blocks allocated after the load and never freed: {len(still)}, {sum(s for s, _ in still) / G:.2f} GiB; largest:",
          [(round(s / M, 1), o) for s, o in sorted(still, reverse=True)[:12]])


class Replayer:
    def __init__(self, policy):
        import torch

        self.torch = torch
        self.live = {}
        self.streams = {}
        self.policy = policy
        self.base = None
        self.trims = 0
        self.trim_seconds = 0.0
        self.bound = 0
        self.budget = 0
        self.taps_hits = 0

    def soft_check(self):
        torch = self.torch
        if self.bound < torch.cuda.memory_reserved():
            start = time.perf_counter()
            torch.cuda.empty_cache()
            self.trim_seconds += time.perf_counter() - start
            self.trims += 1
            self.bound = max(self.bound, torch.cuda.memory_reserved() + self.budget // 8)

    def stream(self, key):
        if key == 0 or key is None or ONE_STREAM:
            return self.torch.cuda.default_stream()
        if key not in self.streams:
            self.streams[key] = self.torch.cuda.Stream()
        return self.streams[key]

    def run(self, events, tag, scale=1.0, rows=0):
        torch = self.torch
        for action, addr, size, stream, _pool in events:
            if action == "alloc":
                # --taps-kb: the gathered taps of the pass (one block of rows x 80 KB, five 8,192-wide bf16
                # states) stand for a gathered block of that many KB a row (16 = the projected draft context).
                if TAPS_KB and rows and abs(size - rows * 81920) <= 0.01 * rows * 81920:
                    size = int(size * TAPS_KB / 80.0)
                    self.taps_hits += 1
                if scale != 1.0 and size >= 262144:
                    size = max(512, int(size * scale))
                if stream:
                    with torch.cuda.stream(self.stream(stream)):
                        block = torch.empty(size, dtype=torch.uint8, device="cuda")
                else:
                    block = torch.empty(size, dtype=torch.uint8, device="cuda")
                self.live[(tag, addr)] = block
                if self.bound and size >= 16 * M:
                    self.soft_check()
            elif action == "free_requested":
                self.live.pop((tag, addr), None)

    def start_pass(self):
        torch = self.torch
        if self.base is None:
            self.base = torch.cuda.memory_reserved()
            if self.policy.startswith("cap:"):
                total = torch.cuda.get_device_properties(0).total_memory
                torch.cuda.set_per_process_memory_fraction((self.base + float(self.policy[4:]) * G) / total)
        if self.policy.startswith("soft:"):
            self.budget = int(float(self.policy[5:]) * G)
            self.bound = torch.cuda.memory_allocated() + self.budget
            self.soft_check()
        idle = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        if self.policy == "always" or (self.policy.startswith("trim:") and idle > float(self.policy[5:]) * G):
            start = time.perf_counter()
            torch.cuda.empty_cache()
            self.trim_seconds += time.perf_counter() - start
            self.trims += 1

    def state(self):
        torch = self.torch
        return torch.cuda.memory_reserved() / G, torch.cuda.memory_allocated() / G, torch.cuda.max_memory_reserved() / G


def replay_recorded(chunks, policy, skip_load):
    replayer = Replayer(policy)
    print(f"policy {policy}; replaying {len(chunks)} chunks as recorded{' without the load' if skip_load else ''}")
    for index, (kind, rows, allocated, reserved, events) in enumerate(chunks):
        if index == 0 and skip_load:
            continue
        if kind == "pass":
            replayer.start_pass()
        replayer.run(events, "r")
        if kind == "pass":
            r, a, peak = replayer.state()
            print(f"  pass {rows:6d} rows: replay reserved {r:.2f} GiB allocated {a:.2f} (peak reserved {peak:.2f}) | rank logged reserved {reserved / G:.2f} allocated {allocated / G:.2f}")
    print(f"trims {replayer.trims}")


def ladder(chunks, policy, seed, reps, users_list, size_scale, pass_rows=32768):
    """A judge-like ladder: for each load, `reps` repetitions of a first wave (users x 74,160 tokens in 32,768-row
    passes plus the remainder) and 12 rounds of later-turn batches of a random number of users' ~973 new tokens."""
    rng = random.Random(seed)
    templates = units(chunks)
    # A recording at 1 / size_scale of the judge's pass sizes stands for them with every block scaled up.
    full = [u for u in templates if u[0] * size_scale >= pass_rows]
    whole = sorted((u for u in templates if u[0] * size_scale < pass_rows), key=lambda u: u[0])
    assert full and whole, "need a full pass and smaller ones in the recording"
    print("templates (recorded rows):", sorted({u[0] for u in templates}))
    replayer = Replayer(policy)
    # The load first: the rank's static blocks and what its cache held when serving began.
    replayer.run(chunks[0][4], "load")
    serial = 0
    worst = 0.0

    def one(rows):
        nonlocal serial, worst
        serial += 1
        if rows >= pass_rows:
            template = rng.choice(full)
        else:
            template = min(whole, key=lambda u: abs(u[0] * size_scale - rows))
        scale = rows / template[0]
        replayer.start_pass()
        replayer.run(template[1], serial, scale, rows=template[0])
        peak_now = replayer.torch.cuda.memory_reserved() / G
        # The gap (decode steps, small passes) does not scale with the pass.
        replayer.run(template[2], serial, 1.0)
        # Whatever the recording freed in a later pass goes when this pass's gap ends.
        for key in [k for k in replayer.live if k[0] == serial]:
            del replayer.live[key]
        worst = max(worst, peak_now)
        return peak_now

    print(f"policy {policy}: load replayed: reserved {replayer.state()[0]:.2f} GiB, allocated {replayer.state()[1]:.2f}")
    if AFTER_LOAD_CONF:
        replayer.torch.cuda.memory._set_allocator_settings(AFTER_LOAD_CONF)
        print(f"allocator settings after the load: {AFTER_LOAD_CONF}")
    for users in users_list:
        for rep in range(reps):
            sizes = []
            total = users * 74160
            sizes += [pass_rows] * (total // pass_rows)
            if total % pass_rows >= 4096:
                sizes.append(total % pass_rows)
            for _round in range(12):
                left = users
                while left > 0:
                    k = rng.randint(1, left)
                    left -= k
                    if k * 973 >= 4096:
                        sizes.append(min(pass_rows, k * 973 + rng.randint(-200, 200)))
            for rows in sizes:
                one(rows)
            r, a, peak = replayer.state()
            base = replayer.base / G
            print(f"  {users:2d} users rep {rep + 1}: {len(sizes):3d} large passes; reserved {r:.2f} GiB (+{r - base:.2f} over the first pass's start), allocated {a:.2f}, "
                  f"peak reserved +{peak - base:.2f}; trims {replayer.trims} ({1e3 * replayer.trim_seconds / max(replayer.trims, 1):.1f} ms each)")
    if TAPS_KB:
        print(f"taps blocks replayed at {TAPS_KB:g} KB a row: {replayer.taps_hits}")
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--recorded", action="store_true")
    ap.add_argument("--skip-load", action="store_true")
    ap.add_argument("--ladder", action="store_true")
    ap.add_argument("--policy", action="append")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--users", default="1,4,16,32")
    ap.add_argument("--scale", type=float, default=1.0, help="judge rows per recorded row (2 for a half-size recording)")
    ap.add_argument("--taps-kb", type=float, default=0.0, help="replay the pass's gathered taps block (80 KB a row) at this many KB a row")
    ap.add_argument("--pass-rows", type=int, default=32768, help="rows of a full prefill pass on the judge (49152 for layout D)")
    ap.add_argument("--after-load-conf", default="", help="torch allocator settings applied after the load replay")
    ap.add_argument("--one-stream", action="store_true", help="bound: every block from the default stream's pool")
    args = ap.parse_args()
    global TAPS_KB, AFTER_LOAD_CONF, ONE_STREAM
    TAPS_KB = args.taps_kb
    AFTER_LOAD_CONF = args.after_load_conf
    ONE_STREAM = args.one_stream
    path, chunks = load(args.dir, args.rank)
    print(path)
    if args.analyze:
        analyze(chunks)
    policies = args.policy or ["none"]
    if args.recorded:
        replay_recorded(chunks, policies[0], args.skip_load)
    if args.ladder:
        # One policy per process: the allocator's state and the memory cap are process-wide.
        ladder(chunks, policies[0], args.seed, args.reps, [int(u) for u in args.users.split(",")], args.scale, args.pass_rows)


if __name__ == "__main__":
    main()
