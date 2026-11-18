#!/usr/bin/env python3
"""Stress harness for the pipelined SP pass protocol of tonight's tree (wt-pl9q9).

Real code under test (loaded from the worktree, unmodified):
  * layernorm_sp_pipeline.py: Pipeline, PullTransport (whole module, imported as is)
  * layernorm_sp.py: the functions named in LSP_FUNCS / LSP_VARS, extracted with ast and
    exec'd byte for byte into a per-rank namespace (only constants in LSP_OVERRIDES change)
  * muse_spark_expert_lending.py: whole module (plan_loans, count_routes, read_counts,
    run_experts, _pull, _borrowed_outputs, scratch_for)
Mocked: torch (simtorch.py: streams, events, IPC events, tensors), NCCL collectives
(GPU-side rendezvous), the expert / lending kernels (tag writers + checkers), the model's
per-layer call sequence (mirrors muse_spark.py MoE layers: qkv gather, o_proj reduce-scatter,
routes gather, expert-input gather, expert reduce-scatter; end of part: hidden + taps gathers).

One rank = one process. Run: python3 harness.py --world 8 --layers 12 --passes 500 ...
"""

from __future__ import annotations

import argparse
import ast
import faulthandler
import functools
import importlib.util
import json
import multiprocessing as mp
import os
import random
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
WT = "/home/ubuntu/okc-work/serving/wt-pl9q9/python/sglang"
PIPE_PATH = WT + "/srt/layers/layernorm_sp_pipeline.py"
LSP_PATH = WT + "/srt/layers/layernorm_sp.py"
LEND_PATH = WT + "/srt/layers/muse_spark/muse_spark_expert_lending.py"

# Real functions / module variables taken from layernorm_sp.py.
LSP_FUNCS = [
    "set_sp_num_tokens", "sp_num_tokens", "_exchange", "_timed_exchange", "_part_tokens",
    "pipeline_cuts", "pipeline_outboxes", "prepare_pull_transport", "_pulls", "partial_out",
    "keep_part_order", "_all_gather_into", "_reduce_scatter_into", "_zero_output",
    "sp_exit_gather", "sp_gather_into", "_part_streams", "run_pipelined", "_cuda_bytes",
    "bound_pass_memory", "trim_cache", "sp_reduce_scatter", "sp_gather_shards", "_min_over_ranks",
    "_ipc_manager",
]
LSP_CLASSES = ["_SPForwardState"]
LSP_VARS = [
    "_sp_state", "_MAX_PARTS", "_MIN_PART_TOKENS", "_pipeline", "_pull_transport", "_PULL_MIN_RATE",
    "_eager_all_gather_into", "_eager_reduce_scatter_into", "_PASS_BYTES_PER_ROW", "_pass_budget",
    "_reserved_bound", "_unreleasable",
]
# Scaled run: every row count / 64 (part 16,384 -> 256, min part 4,096 -> 64, pass 49,152 -> 768).
SCALE = 64
LSP_OVERRIDES = {
    "_MIN_PART_TOKENS": 4096 // SCALE,
    # The startup probe must not veto the transport on a CPU mock.
    "_PULL_MIN_RATE": 1.0,
}
PART_TOKENS = 16384 // SCALE
MAX_ROWS = 49152 // SCALE
LENDING_MIN = 5120 // SCALE  # muse_spark._SP_LENDING_MIN_TOKENS, scaled
H = 16  # hidden width (bf16) of the mock
TOPK = 8
NUM_EXPERTS = 256
TAPS = 5

KIND = dict(qkv=1, o=2, routes=3, ein=4, moe=5, hidden=6, taps=7)


# ----------------------------------------------------------------------------- loading
def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fake_module(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


def extract_lsp_source():
    src = open(LSP_PATH).read()
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    chunks, found = [], set()
    for node in tree.body:
        name = None
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in LSP_FUNCS + LSP_CLASSES:
            name = node.name
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            if names and names[0] in LSP_VARS:
                name = names[0]
        if name is None:
            continue
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        chunks.append((first, "".join(lines[first - 1: node.end_lineno])))
        found.add(name)
    missing = set(LSP_FUNCS + LSP_CLASSES + LSP_VARS) - found
    assert not missing, missing
    chunks.sort()
    return "\n\n".join(c for _, c in chunks)


class Ctx(threading.local):
    tag = None
    borrowed = None


CTX = Ctx()


def install(st, parallel, rank, world):
    """Mock the imports the three real files need."""
    import contextlib

    sys.modules["torch"] = st

    class Struct:
        def __init_subclass__(cls, **kw):
            super().__init_subclass__()
            anns = {}
            for c in reversed(cls.__mro__):
                anns.update(c.__dict__.get("__annotations__", {}))
            cls.__struct_fields__ = tuple(anns)

        def __init__(self, *args, **kw):
            fields = self.__struct_fields__
            for f, v in zip(fields, args):
                object.__setattr__(self, f, v)
            for f in fields[len(args):]:
                if f in kw:
                    v = kw[f]
                elif f in type(self).__dict__ or any(f in c.__dict__ for c in type(self).__mro__):
                    v = getattr(type(self), f)
                else:
                    raise TypeError(f"missing {f}")
                object.__setattr__(self, f, v)

        def __repr__(self):
            return f"{type(self).__name__}(" + ", ".join(f"{f}={getattr(self, f)!r}" for f in self.__struct_fields__) + ")"

    _fake_module("msgspec", Struct=Struct)

    class _Ptr:
        def __init__(self, path, offset):
            self.path, self.offset = path, offset

    def is_vmm_pointer(p):
        return False

    def tensor_from_pointer(*, pointer, nbytes, shape, dtype, device_id):
        raw = np.memmap(pointer.path, dtype=np.uint8, mode="r+")
        a = raw[pointer.offset: pointer.offset + nbytes].view(dtype.np).reshape(shape)
        return st.Tensor(a, "cuda")

    class IPCManager:
        def batch_get_handles(self, ptrs):
            out = []
            for p in ptrs:
                for base, (path, n) in st._shared_regions.items():
                    if base <= p < base + n:
                        out.append((path, p - base))
                        break
                else:
                    raise RuntimeError("pointer not in a shareable allocation")
            return out

        def batch_open_handles(self, handles):
            return [_Ptr("".join(h), off) for h, off in handles]

    for name in ["sglang", "sglang.srt", "sglang.srt.utils", "sglang.srt.layers", "sglang.srt.layers.muse_spark",
                 "sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.communication"]:
        _fake_module(name)
    _fake_module("sglang.srt.utils.cuda_vmm_utils", is_vmm_pointer=is_vmm_pointer,
                 tensor_from_pointer=tensor_from_pointer)
    _fake_module("sglang.kernels.ops.communication.all_reduce", IPCManager=IPCManager)
    _fake_module("sglang.srt.runtime_context", get_parallel=lambda: parallel)
    lending_ops, experts_kernel = make_kernel_mocks(st, rank, world)
    _fake_module("sglang.kernels.ops.moe", muse_spark_expert_lending=lending_ops,
                 muse_spark_nvfp4_experts=experts_kernel)


# ----------------------------------------------------------------------------- data patterns
def _mix(x):
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def tag_of(pass_id, part, layer, kind):
    return (pass_id, part, layer, KIND[kind])


def pattern(rank, tag, nrows, width, np_dtype, row0=0):
    base = _mix((rank + 1) * 1000003 + tag[0] * 7919 + tag[1] * 104729 + tag[2] * 1299709 + tag[3] * 15485863)
    cols = np.array([_mix(base + c) for c in range(width)], dtype=np.uint64)
    rows = np.arange(row0, row0 + nrows, dtype=np.uint64)[:, None] * np.uint64(31)
    v = cols[None, :] + rows
    if np.dtype(np_dtype) == np.uint16:
        return (v & np.uint64(0xFFFF)).astype(np.uint16)
    if np.dtype(np_dtype) == np.int32:
        return (v & np.uint64(0x7FFFFFFF)).astype(np.int32)
    raise TypeError(np_dtype)


def make_kernel_mocks(st, rank, world):
    lending_ops = types.SimpleNamespace(SPLIT_UNITS=8, MAX_LENT_EXPERTS=4, MAX_BORROWED_EXPERTS=2)

    def route_histogram(topk_ids, *, num_experts):
        out = st.Tensor(np.zeros((num_experts, 8), np.int32), "cuda")
        src = topk_ids.a

        def fn():
            # The counts are a function of the gathered routes' bytes: identical on every
            # rank iff the gathers were.
            seed = int(np.frombuffer(np.ascontiguousarray(src).tobytes(), np.uint8).astype(np.uint64).sum()) % (2**32)
            seed ^= int(src.shape[0]) * 2654435761 % (2**32)
            g = np.random.default_rng(seed)
            lam = np.full(num_experts, 64.0)
            hot = g.choice(num_experts, 24, replace=False)
            lam[hot] *= g.uniform(3, 9, size=24)
            out.a[:] = g.poisson(lam[:, None], size=(num_experts, 8)).astype(np.int32)

        st.current_stream().work(fn, tag="route_histogram")
        return out

    def mask_lent_routes(*, topk_ids, lent):
        out = st.Tensor(np.zeros(topk_ids.a.shape, np.int32), "cuda")
        src = topk_ids.a
        st.current_stream().work(lambda: np.copyto(out.a, src), tag="mask_lent")
        return out

    def pack_borrowed_rows(*, topk_ids, topk_weights, borrowed, num_slots):
        rows = st.Tensor(np.zeros((num_slots,), np.int64), "cuda")
        ids = st.Tensor(np.zeros((num_slots, TOPK), np.int32), "cuda")
        weights = st.Tensor(np.zeros((num_slots, TOPK), np.float32), "cuda")
        st.current_stream().work(None, tag="pack_borrowed")
        return rows, ids, weights

    def load_kernels():
        pass

    lending_ops.route_histogram = route_histogram
    lending_ops.mask_lent_routes = mask_lent_routes
    lending_ops.pack_borrowed_rows = pack_borrowed_rows
    lending_ops.load_kernels = load_kernels

    def muse_spark_nvfp4_experts(*, hidden_states, topk_ids, topk_weights, w13, w2, w13_scale, w2_scale,
                                 post_norm_weight, local_start, out=None):
        rows = hidden_states.a.shape[0]
        if out is None:
            out = st.Tensor(np.zeros((rows, H), np.uint16), "cuda")
        dst = out.a
        if local_start == 0 and CTX.borrowed is not None and w13.a.shape[0] == lending_ops.MAX_BORROWED_EXPERTS:
            # The borrowed call: its weights must be the loans' experts, copied in by _pull.
            expected = list(CTX.borrowed)
            w13a, w2a = w13.a, w2.a
            tag = CTX.tag

            def fn():
                for slot, expert in enumerate(expected):
                    want = expert_weights(expert, w13a.shape[1:])
                    if not np.array_equal(w13a[slot], want) or not np.array_equal(w2a[slot], want[: w2a.shape[1]]):
                        st.report_error("stale-borrowed-weights", f"tag={tag} slot={slot} expert={expert}")
                dst.fill(0)  # the mock's borrowed outputs add nothing (the check is above)

            st.current_stream().work(fn, tag="experts-borrowed")
            return out
        tag = CTX.tag
        val = pattern(rank, tag, dst.shape[0], dst.shape[1], np.uint16)

        def fn():
            np.copyto(dst, val)

        st.current_stream().work(fn, tag="experts-own")
        return out

    experts_kernel = types.SimpleNamespace(muse_spark_nvfp4_experts=muse_spark_nvfp4_experts)
    return lending_ops, experts_kernel


def expert_weights(expert, shape):
    n = int(np.prod(shape))
    return ((np.arange(n, dtype=np.uint64) * 7 + np.uint64(_mix(expert + 17) & 0xFF)) & np.uint64(0xFF)).astype(np.uint8).reshape(shape)


# ----------------------------------------------------------------------------- the rank
class RankState:
    pass_id = -1
    part = -1
    layer = -1
    where = ""


def rank_main(rank, cfg, barrier, rundir):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.setswitchinterval(0.0002)
    import simtorch as st

    world = cfg["world"]
    st.configure(rank=rank, world=world, rundir=rundir, seed=cfg["seed"] * 1009 + rank,
                 gpu_scale=cfg["gpu_scale"] * (10.0 if rank == cfg.get("slow_rank", -1) else 1.0),
                 host_scale=cfg["host_scale"] * (10.0 if rank == cfg.get("slow_rank", -1) else 1.0))
    st._BARRIER = barrier
    st.PROGRESS = np.memmap(os.path.join(rundir, "progress.bin"), dtype=np.int64, mode="r+", shape=(world,))
    PASSES = np.memmap(os.path.join(rundir, "passes.bin"), dtype=np.int64, mode="r+", shape=(world,))
    rng = random.Random(cfg["seed"] * 7 + rank)  # per-rank delays
    shared_rng = random.Random(cfg["seed"])  # identical on every rank: pass sizes etc.
    errors = []
    state = RankState()

    def err(kind, msg):
        errors.append((kind, msg))

    # ---- mocks of the server context
    class TpGroup:
        world_size = world
        rank_in_group = rank
        cpu_group = "cpu-group"
        device_group = "device-group"

        def all_gather_into_tensor(self, output, shard):
            # NCCL path (non-pipelined passes): a GPU rendezvous; writes the right answer.
            s = st.current_stream()
            st.nccl_rendezvous(s, "all_gather")
            tag = CTX.tag
            out, rows = output.a, shard.a.shape[0]

            def fn():
                for r in range(world):
                    out[r * rows:(r + 1) * rows] = pattern(r, tag, rows, out.shape[1], out.dtype)

            s.work(fn, tag="nccl-ag-result")

        def reduce_scatter_tensor(self, output, partial):
            s = st.current_stream()
            st.nccl_rendezvous(s, "reduce_scatter")
            tag = CTX.tag
            out = output.a
            rows = out.shape[0]
            full = partial.a.shape[0]

            def fn():
                acc = np.zeros(out.shape, np.uint64)
                for r in range(world):
                    acc += pattern(r, tag, full, out.shape[1], np.uint16)[rank * rows:(rank + 1) * rows]
                out[:] = (acc & np.uint64(0xFFFF)).astype(np.uint16)

            s.work(fn, tag="nccl-rs-result")

    parallel = types.SimpleNamespace(
        tp_group=TpGroup(), layernorm_sp_pipeline_part_tokens=PART_TOKENS, layernorm_sp_pipeline_pull=True,
        layernorm_sp_lend_experts=True)
    install(st, parallel, rank, world)

    pipe = _load_module("sglang.srt.layers.layernorm_sp_pipeline", PIPE_PATH)
    lend = _load_module("sglang.srt.layers.muse_spark.muse_spark_expert_lending", LEND_PATH)
    if cfg.get("peer_timeout") is not None:
        pipe._PEER_TIMEOUT_S = cfg["peer_timeout"]
    mutate = cfg.get("mutate") or ""
    if mutate == "slots1":  # negative control: one outbox per part instead of two
        pipe._SLOTS = 1

    # Delays before / after every semaphore wait and post of the real Pipeline.
    real_threading = threading

    class DelaySemaphore:
        def __init__(self, value=1):
            self._s = real_threading.Semaphore(value)

        def acquire(self, *a, **k):
            st.host_delay(0.1)
            r = self._s.acquire(*a, **k)
            st.host_delay(0.1)
            return r

        def release(self, n=1):
            st.host_delay(0.1)
            self._s.release(n)
            st.host_delay(0.1)

    fault = cfg.get("fault") or {}

    class MaybeFaultyThread(real_threading.Thread):
        started = 0

        def start(self):
            MaybeFaultyThread.started += 1
            if fault.get("kind") == "thread_start" and rank == fault["rank"] and state.pass_id == fault["pass"] \
                    and MaybeFaultyThread.started % 2 == 0:
                raise RuntimeError("injected: can't start new thread")
            super().start()

    pipe.threading = types.SimpleNamespace(Semaphore=DelaySemaphore, Thread=MaybeFaultyThread)

    # Delays around every event record / stream wait (host side of each post and wait).
    _orig_record, _orig_wait = st.Event.record, st.Stream.wait_event

    def record(self, stream=None):
        st.host_delay(0.05)
        _orig_record(self, stream)
        st.host_delay(0.05)

    def wait_event(self, event):
        st.host_delay(0.05)
        _orig_wait(self, event)
        st.host_delay(0.05)

    st.Event.record, st.Stream.wait_event = record, wait_event

    # layernorm_sp functions, per rank namespace.
    backend = types.SimpleNamespace(forward_metadata=None)
    forward_flags = types.SimpleNamespace(set=lambda k, v: None, sp_active=True)
    schedule = types.SimpleNamespace(chunked_prefill_size=MAX_ROWS, max_prefill_tokens=MAX_ROWS)
    ns = dict(
        __name__="layernorm_sp_extract", torch=st, contextlib=__import__("contextlib"), functools=functools,
        time=time, Optional=__import__("typing").Optional, Pipeline=pipe.Pipeline, PullTransport=pipe.PullTransport,
        get_parallel=lambda: parallel, get_attn_backend=lambda: backend, get_forward=lambda: forward_flags,
        get_schedule=lambda: schedule, logger=__import__("logging").getLogger("lsp"),
        eager_on_graph=lambda capture_stub: (lambda f: f),
        _sp_config=types.SimpleNamespace(eager_collectives=True, fused_collectives=False, min_tokens=0),
    )
    exec(compile(extract_lsp_source(), LSP_PATH + "<extract>", "exec"), ns)
    ns.update(LSP_OVERRIDES)
    if mutate == "noorder":  # negative control: no layer order between parts
        ns["keep_part_order"] = lambda layer_idx: None
    keep_order_stats = [0, 0]  # calls, calls where an earlier part had not reached the layer yet
    _real_keep = ns["keep_part_order"]

    def keep_part_order(layer_idx):
        p = ns["_pipeline"]
        if p is not None:
            keep_order_stats[0] += 1
            part = p._current
            if any(p._running[q] and p._reached[q] < layer_idx for q in range(part)):
                keep_order_stats[1] += 1
        _real_keep(layer_idx)

    ns_keep = keep_part_order

    # trim_cache's memory statistics: over the bound with probability p_sync.
    p_sync = cfg["p_sync"]

    def mem_hook():
        bound = ns["_reserved_bound"]
        if bound and rng.random() < p_sync:
            return bound + 1, 1 << 30
        return max(bound - 1, 0), 1 << 30

    st._SYNC_HOOK = mem_hook

    # Dumps on request of the watchdog.
    def dump_loop():
        trig = os.path.join(rundir, "dump")
        while not os.path.exists(trig):
            time.sleep(0.3)
        with open(os.path.join(rundir, f"dump-r{rank}.txt"), "w") as f:
            f.write(f"rank {rank} pass {state.pass_id} part {state.part} layer {state.layer} where {state.where}\n")
            p = ns["_pipeline"]
            if p is not None:
                f.write(f"pipeline current={p._current} running={p._running} reached={p._reached} "
                        f"admitted={p._admitted} failure={p._failure!r}\n")
            t = ns["_pull_transport"]
            if t is not None:
                f.write(f"transport sent={t._sent} recorded=\n{np.array(t._recorded)}\n")
            for line in st.describe_streams():
                f.write(line + "\n")
            f.flush()
            faulthandler.dump_traceback(file=f, all_threads=True)

    threading.Thread(target=dump_loop, daemon=True).start()

    # ---- load: the transport, as post_load_weights does
    parts_max, part_rows = ns["pipeline_outboxes"](MAX_ROWS)
    ns["prepare_pull_transport"](capacity=2 * part_rows * H, parts=parts_max)
    transport = ns["_pull_transport"]
    if transport is None:
        err("setup", "pull transport unusable")
    else:
        rec = transport._recorded

        class DelayCounts:  # host delays around the shared exchange counts
            def __getitem__(self, i):
                if rng.random() < 0.01:
                    st.host_delay(0.02)
                if mutate == "nospin":  # negative control: peers look recorded at once
                    return np.full_like(rec[i], 1 << 40)
                return rec[i]

            def __setitem__(self, i, v):
                st.host_delay(0.1)
                rec[i] = v
                st.host_delay(0.1)

            def __array__(self, *a, **k):
                return np.asarray(rec)

        transport._recorded = DelayCounts()

    # Expert tables (static) for lending, as prepare() leaves them.
    local_experts = NUM_EXPERTS // world
    w_shape = (local_experts, 4, 8)

    def table_for(r):
        path = os.path.join(rundir, f"experts-r{r}.bin")
        return path

    own = st.zeros(*w_shape, dtype=st.uint8)
    for e in range(local_experts):
        own.a[e] = expert_weights(rank * local_experts + e, w_shape[1:])
    shutil.copyfile(st._shared_regions[own.data_ptr()][0], table_for(rank) + ".tmp")
    os.replace(table_for(rank) + ".tmp", table_for(rank))
    barrier.wait()
    peers = []
    for r in range(world):
        a = np.memmap(table_for(r), dtype=np.uint8, mode="r").reshape(w_shape)
        peers.append(st.Tensor(a, "cuda"))
    experts = types.SimpleNamespace(
        experts_w13=own, experts_w2=own, experts_w13_peers=peers, experts_w2_peers=peers,
        experts_w13_scale=st.ones(local_experts), experts_w2_scale=st.ones(local_experts),
        experts_w13_scale_all=st.ones(NUM_EXPERTS), experts_w2_scale_all=st.ones(NUM_EXPERTS),
        local_expert_offset=rank * local_experts, replicas=None,
        experts_kernel_post_norm_weight=lambda norm: None, post_expert_norm=None)

    side_streams = {}
    kv = {}

    # ---- GPU-side checks (run on the current stream when it gets there)
    def produce(tag, nrows, width, dtype):
        t = st.Tensor(np.zeros((nrows, width), dtype.np), "cuda")
        val = pattern(rank, tag, nrows, width, dtype.np)
        st.current_stream().work(lambda: np.copyto(t.a, val), tag=f"produce{tag}")
        return t

    def produce_into(t, tag):
        val = pattern(rank, tag, t.a.shape[0], t.a.shape[1], t.a.dtype)
        dst = t.a
        st.current_stream().work(lambda: np.copyto(dst, val), tag=f"produce_into{tag}")

    def sample_rows(n):
        if n <= 6:
            return np.arange(n)
        return np.unique(np.concatenate([[0, n - 1], np.array([rng.randrange(n) for _ in range(4)])]))

    def verify_gather(gathered, tag, shard_rows, valid_rows, what):
        g = gathered.a

        def fn():
            for r in range(world):
                lo = r * shard_rows
                n = min(shard_rows, valid_rows - lo)
                if n <= 0:
                    continue
                rows = sample_rows(n)
                want = pattern(r, tag, shard_rows, g.shape[1], g.dtype)[rows]
                got = g[lo + rows]
                if not np.array_equal(got, want):
                    st.report_error("wrong-data", f"{what} tag={tag} from rank {r}: rows {rows.tolist()[:3]}")
                    return

        st.current_stream().work(fn, dur=0, tag=f"verify-{what}")

    def verify_rs(shard, tag, what):
        s = shard.a
        rows = s.shape[0]

        def fn():
            acc = np.zeros(s.shape, np.uint64)
            for r in range(world):
                acc += pattern(r, tag, rows, s.shape[1], np.uint16, row0=rank * rows)
            want = (acc & np.uint64(0xFFFF)).astype(np.uint16)
            if not np.array_equal(s, want):
                bad = np.nonzero((s != want).any(axis=1))[0]
                st.report_error("wrong-data", f"{what} tag={tag}: {len(bad)} wrong rows of {rows}, first {bad[:3].tolist()}")

        st.current_stream().work(fn, dur=0, tag=f"verify-{what}")

    def attention(pass_id, part, layer):
        def fn():
            kv[(layer, part)] = pass_id
            for q in (range(part) if mutate != "kvcheck" else range(part + 1, 3)):
                if kv.get((layer, q)) != pass_id:
                    st.report_error("kv-order", f"pass {pass_id} part {part} layer {layer} read part {q}'s keys "
                                                f"before they were written (has pass {kv.get((layer, q))})")

        st.current_stream().work(fn, tag=f"attn p{part} L{layer}")

    def maybe_fault(pass_id, part, layer, where):
        if fault.get("kind") == "raise" and fault["rank"] in (rank, -1) and pass_id == fault["pass"] \
                and part == fault["part"] and layer == fault["layer"] and where == fault["where"]:
            with open(os.path.join(rundir, "fault_wall"), "w") as f:
                f.write(repr(time.time()))
            raise RuntimeError(f"injected fault rank {rank} pass {pass_id} part {part} layer {layer} {where}")

    bf16, int32 = st.bfloat16, st.int32

    def gather_routes(pass_id, part, layer, rt, shard_rows, padded, lends):
        tag = tag_of(pass_id, part, layer, "routes")
        CTX.tag = tag
        cat = st.Tensor(np.zeros(rt.a.shape, np.int32), "cuda")
        cat.copy_(rt)  # torch.cat on the current stream of the router's outputs
        routes = ns["sp_gather_shards"](cat)
        verify_gather(routes, tag, shard_rows, padded, "routes")
        ids = routes[:, TOPK:]
        if not lends:
            return routes, ids, None
        ids = ids.contiguous()
        return routes, ids, lend.count_routes(topk_ids=ids, num_experts=NUM_EXPERTS)

    def moe(pass_id, part, layer, rows, padded, shard_rows):
        main = st.current_stream()
        side = side_streams.get(layer)
        if side is None:
            side = side_streams[layer] = st.Stream(name=f"moe-side-L{layer}")
        side.wait_stream(main)
        rtag = tag_of(pass_id, part, layer, "routes")
        with st.cuda.stream(side):
            st.current_stream().work(None, tag="router")
            rt = produce(rtag, shard_rows, 2 * TOPK, int32)
        lends = shard_rows * world >= LENDING_MIN  # _sp_pass_lends(hidden_states.shape[0] * tp_size)
        counts = None
        if lends:
            main.wait_stream(side)
            routes, ids, counts = gather_routes(pass_id, part, layer, rt, shard_rows, padded, lends)
        main.work(None, tag="pre_expert_proj")
        main.wait_stream(side)
        main.work(None, tag="pre_expert_norm")
        if not lends:
            routes, ids, counts = gather_routes(pass_id, part, layer, rt, shard_rows, padded, lends)
        etag = tag_of(pass_id, part, layer, "ein")
        CTX.tag = etag
        expert_input = ns["sp_gather_shards"](produce(etag, shard_rows, H, bf16))
        verify_gather(expert_input, etag, shard_rows, padded, "expert-input")
        mtag = tag_of(pass_id, part, layer, "moe")
        CTX.tag = mtag
        if counts is None:
            CTX.borrowed = None
            partial = experts_kernel_plain(expert_input)
        else:
            counts_np = lend.read_counts(pending=counts, readback=lend.scratch_for(experts).readback)
            loans = lend.plan_loans(counts_np, num_ranks=world)
            STATS_loans[0] += len(loans)
            CTX.borrowed = [loan.expert for loan in loans if loan.borrower == rank]
            partial = lend.run_experts(
                experts=experts, hidden_states=expert_input, topk_scores=routes[:, :TOPK], topk_ids=ids,
                post_norm_weight=None, loans=loans,
                out=ns["partial_out"](rows=expert_input.shape[0], width=expert_input.shape[1], dtype=bf16))
            CTX.borrowed = None
        CTX.tag = mtag
        out = ns["sp_reduce_scatter"](partial)
        verify_rs(out, mtag, "expert-rs")

    STATS_loans = [0]
    import sglang.kernels.ops.moe as moe_ops  # noqa: E402

    def experts_kernel_plain(expert_input):
        return moe_ops.muse_spark_nvfp4_experts.muse_spark_nvfp4_experts(
            hidden_states=expert_input, topk_ids=None, topk_weights=None, w13=experts.experts_w13,
            w2=experts.experts_w2, w13_scale=None, w2_scale=None, post_norm_weight=None,
            local_start=experts.local_expert_offset)

    def forward_layers(pass_id, part, rows, layers):
        padded = -(-rows // world) * world
        shard_rows = padded // world
        ns["set_sp_num_tokens"](rows)  # sp_entry_scatter
        for layer in range(layers):
            ns_keep(layer)
            state.part, state.layer, state.where = part, layer, "layer-start"
            if ns["_pipeline"] is not None:
                # The state run_pipelined moves at each hand-over must be this part's.
                if ns["_sp_state"].num_tokens != rows or backend.forward_metadata != ("meta", pass_id, part):
                    err("state", f"pass {pass_id} part {part} layer {layer}: sp_num_tokens="
                                 f"{ns['_sp_state'].num_tokens} metadata={backend.forward_metadata}")
            maybe_fault(pass_id, part, layer, "start")
            if rng.random() < 0.3:
                st.host_delay(0.2)
            if cfg.get("stall_p") and rng.random() < cfg["stall_p"]:
                time.sleep(rng.uniform(0.5, 2.0))  # a rare long host stall on this rank
            # attention: qkv_proj = column_parallel_g_matmul -> sp_exit_gather
            tag = tag_of(pass_id, part, layer, "qkv")
            CTX.tag = tag
            gathered = ns["sp_exit_gather"](produce(tag, shard_rows, H, bf16), num_tokens=ns["sp_num_tokens"]())
            verify_gather(gathered, tag, shard_rows, rows, "qkv")
            attention(pass_id, part, layer)
            # o_proj = row_parallel_gbar_matmul
            tag = tag_of(pass_id, part, layer, "o")
            CTX.tag = tag
            out = ns["partial_out"](rows=padded, width=H, dtype=bf16)
            if out is None:
                out = st.Tensor(np.zeros((padded, H), np.uint16), "cuda")
            produce_into(out, tag)
            if mutate == "skipex" and rank == 1 and pass_id == 2 and part == 0 and layer == 0:
                o = out[: padded // world]  # negative control: one rank skips one exchange
            else:
                o = ns["sp_reduce_scatter"](out)
                verify_rs(o, tag, "o_proj-rs")
            maybe_fault(pass_id, part, layer, "mid")
            moe(pass_id, part, layer, rows, padded, shard_rows)
            st.bump_progress()
        return shard_rows

    def run_pass(pass_id, num_tokens, layers):
        state.pass_id = pass_id
        ns["bound_pass_memory"]()
        cuts = ns["pipeline_cuts"](num_tokens)
        if fault.get("kind") == "nosplit" and rank == fault["rank"] and pass_id == fault["pass"]:
            with open(os.path.join(rundir, "fault_wall"), "w") as f:
                f.write(repr(time.time()))
            cuts = []  # _split_pass returned None on this rank only (Astra finding 2)
        if not cuts:
            state.part = 0
            shard_rows = forward_layers(pass_id, 0, num_tokens, layers)
            tag = tag_of(pass_id, 0, 0, "hidden")
            CTX.tag = tag
            hidden = ns["sp_exit_gather"](produce(tag, shard_rows, H, bf16), num_tokens=num_tokens)
            verify_gather(hidden, tag, shard_rows, num_tokens, "exit-hidden")
            return 1
        # _forward_pipelined
        starts = [0, *cuts]
        bounds = list(zip(starts, [*starts[1:], num_tokens]))
        padded_rows = starts[-1] + -(-(num_tokens - starts[-1]) // world) * world
        outputs = {}

        def gather(name, shard, rows):
            if name not in outputs:
                outputs[name] = shard.new_empty((padded_rows, shard.shape[1]))
            ns["sp_gather_into"](outputs[name][rows], shard)

        def run_part(part):
            start, end = bounds[part]
            backend.forward_metadata = ("meta", pass_id, part)  # init_forward_metadata
            shard_rows = forward_layers(pass_id, part, end - start, layers)
            rows = slice(start, start + shard_rows * world)
            tag = tag_of(pass_id, part, 0, "hidden")
            CTX.tag = tag
            gather("hidden", produce(tag, shard_rows, H, bf16), rows)
            tag = tag_of(pass_id, part, 0, "taps")
            CTX.tag = tag
            gather("taps", produce(tag, shard_rows, TAPS * H, bf16), rows)
            state.where = "part-done"

        ns["run_pipelined"]([functools.partial(run_part, part) for part in range(len(bounds))])
        # Consumers of the gathered outputs (logits, drafter) on the calling stream.
        for part, (start, end) in enumerate(bounds):
            shard_rows = -(-(end - start) // world)
            for name in ("hidden", "taps"):
                verify_gather(outputs[name][start:], tag_of(pass_id, part, 0, name), shard_rows,
                              min(end, num_tokens) - start if part < len(bounds) - 1 else num_tokens - start,
                              f"out-{name}")
        return len(bounds)

    # ---- the passes
    sizes = cfg["sizes"]
    counts = {}
    t0 = time.time()
    pending_sample = [None]
    result = dict(rank=rank, passes=0, parts_hist={}, errors=[], exception=None, exc_time=None)
    try:
        barrier.wait()
        stop_file = os.path.join(rundir, "stop_at")
        for pass_id in range(cfg["passes"]):
            PASSES[rank] = pass_id
            if os.path.exists(stop_file):
                try:
                    if pass_id >= int(open(stop_file).read()):
                        break
                except ValueError:
                    pass
            if cfg.get("order") == "cycle":
                num_tokens = sizes[pass_id % len(sizes)]
            else:
                num_tokens = shared_rng.choice(sizes)
            layers = cfg["layers"] if not cfg.get("layers_var") else shared_rng.choice(cfg["layers_var"])
            st.host_delay(0.3 * rng.random())
            if shared_rng.random() < cfg["p_barrier"]:  # same decision on every rank
                barrier.wait()
            parts = run_pass(pass_id, num_tokens, layers)
            counts[parts] = counts.get(parts, 0) + 1
            # Logits: an NCCL gather on the calling stream, then the sampled ids to the host
            # (with "overlap", one pass later, as the overlap scheduler does).
            if cfg.get("overlap"):
                if pending_sample[0] is not None:
                    pending_sample[0].synchronize()
                st.nccl_rendezvous(st.current_stream(), "logits")
                pending_sample[0] = st.current_stream().record_event()
            elif shared_rng.random() < cfg["p_logits"]:
                st.nccl_rendezvous(st.current_stream(), "logits")
                st.current_stream().synchronize()
            result["passes"] = pass_id + 1
        st.synchronize()
    except BaseException as e:  # noqa: BLE001
        result["exception"] = f"{type(e).__name__}: {e}"
        result["exc_wall"] = time.time()
        result["traceback"] = traceback.format_exc()[-3000:]
    result["elapsed"] = time.time() - t0
    result["parts_hist"] = counts
    result["errors"] = errors + list(st.ERRORS)
    result["loans"] = STATS_loans[0]
    result["keep_order"] = keep_order_stats
    result["synchronize_calls"] = st.STATS["synchronize"]
    result["leaked_threads"] = [t.name for t in threading.enumerate()
                                if not t.daemon and t is not threading.main_thread()]
    with open(os.path.join(rundir, f"result-r{rank}.json"), "w") as f:
        json.dump(result, f)
    os._exit(0)


fault_time = [None]


SIZES_TABLE = {
    # scaled /64: 768 = 49,152 rows (3 x 16,384); 640 = 40,960 (3 parts, last 8,192); 576 = 36,864
    # (3 parts, last 4,096); 575 = 36,800 (2 parts, last 20,416 > part); 512 = 32,768 (2 parts);
    # 320 = 20,480 (2 parts, last 4,096); 319 = 20,416 (1 part); 256 / 100 / 70 (1 part);
    # 767 / 705 (3 parts, odd last part padded)
    "mix": [768, 640, 576, 575, 512, 320, 319, 256, 100, 70, 767, 705],
    "three": [768, 640, 576, 767, 705],
    "one-three": [256, 768, 319, 576, 70, 640],
    "two": [512, 575, 320, 400],
}


# ----------------------------------------------------------------------------- orchestration
def run_config(cfg, hang_s=20.0, keep=False):
    rundir = tempfile.mkdtemp(prefix="b108-", dir="/dev/shm")
    world = cfg["world"]
    import simtorch as st

    st.create_shared_tables(rundir, world)
    for name, n in (("progress.bin", world * 8), ("nccl.bin", world * 8), ("passes.bin", world * 8)):
        with open(os.path.join(rundir, name), "wb") as f:
            f.truncate(n)
    progress = np.memmap(os.path.join(rundir, "progress.bin"), dtype=np.int64, mode="r", shape=(world,))
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(world)
    procs = [ctx.Process(target=rank_main, args=(r, cfg, barrier, rundir), daemon=True) for r in range(world)]
    t0 = time.time()
    for p in procs:
        p.start()
    last, last_t, hung = progress.copy(), time.time(), False
    time_boxed = False
    while any(p.is_alive() for p in procs):
        time.sleep(0.5)
        now = time.time()
        cur = progress.copy()
        if (cur != last).any():
            last, last_t = cur, now
        elif now - last_t > hang_s:
            hung = True
            open(os.path.join(rundir, "dump"), "w").close()
            time.sleep(4)
            break
        if now - t0 > cfg.get("max_s", 1800) and not os.path.exists(os.path.join(rundir, "stop_at")):
            # Time box: every rank stops at the same pass boundary (2 past the furthest rank).
            passes_now = np.memmap(os.path.join(rundir, "passes.bin"), dtype=np.int64, mode="r", shape=(world,))
            with open(os.path.join(rundir, "stop_at.tmp"), "w") as f:
                f.write(str(int(passes_now.max()) + 2))
            os.replace(os.path.join(rundir, "stop_at.tmp"), os.path.join(rundir, "stop_at"))
            time_boxed = True
    for p in procs:
        if p.is_alive():
            p.kill()
        p.join(5)
    results = []
    for r in range(world):
        path = os.path.join(rundir, f"result-r{r}.json")
        if os.path.exists(path):
            results.append(json.load(open(path)))
        else:
            results.append(dict(rank=r, missing=True))
    dumps = {}
    for r in range(world):
        path = os.path.join(rundir, f"dump-r{r}.txt")
        if os.path.exists(path):
            dumps[r] = open(path).read()
    fw = os.path.join(rundir, "fault_wall")
    if os.path.exists(fw):
        t_fault = float(open(fw).read())
        for r in results:
            if r.get("exc_wall"):
                r["exc_after_fault_s"] = round(r["exc_wall"] - t_fault, 2)
    out = dict(cfg=cfg, hung=hung, time_boxed=time_boxed, elapsed=time.time() - t0, results=results, dumps=dumps,
               rundir=rundir)
    if not keep and not hung:
        shutil.rmtree(rundir, ignore_errors=True)
    return out


def summarize(out):
    res = out["results"]
    passes = min((r.get("passes", 0) for r in res), default=0)
    errs = [(r["rank"], e) for r in res for e in r.get("errors", [])]
    excs = [(r["rank"], r.get("exc_after_fault_s"), (r.get("exception") or "")[:160]) for r in res if r.get("exception")]
    hist = {}
    for r in res[:1]:
        hist = r.get("parts_hist", {})
    return dict(hung=out["hung"], time_boxed=out.get("time_boxed"), passes=passes, parts_hist=hist, n_errors=len(errs), errors=errs[:10],
                exceptions=excs, elapsed=round(out["elapsed"], 1),
                loans=res[0].get("loans") if res else None, keep_order=res[0].get("keep_order") if res else None,
                syncs=[r.get("synchronize_calls") for r in res],
                leaked=[r.get("leaked_threads") for r in res if r.get("leaked_threads")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--passes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sizes", default="mix")
    ap.add_argument("--order", default="random")
    ap.add_argument("--gpu-scale", type=float, default=1.0)
    ap.add_argument("--host-scale", type=float, default=1.0)
    ap.add_argument("--slow-rank", type=int, default=-1)
    ap.add_argument("--p-sync", type=float, default=0.05)
    ap.add_argument("--p-barrier", type=float, default=0.3)
    ap.add_argument("--p-logits", type=float, default=0.6)
    ap.add_argument("--hang-s", type=float, default=20.0)
    ap.add_argument("--fault", default=None, help="json")
    ap.add_argument("--peer-timeout", type=float, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--mutate", default="")
    ap.add_argument("--layers-var", default="")
    ap.add_argument("--overlap", action="store_true")
    a = ap.parse_args()
    SIZES = SIZES_TABLE
    _unused = {
        # scaled /64: 768 = 49,152 rows (3 x 16,384); 640 = 40,960 (3 parts, last 8,192); 576 = 36,864
        # (3 parts, last 4,096); 575 = 36,800 (2 parts, last 20,416 > part); 512 = 32,768 (2 parts);
        # 320 = 20,480 (2 parts, last 4,096); 319 = 20,416 (1 part); 256 / 100 / 70 (1 part);
        # 767 / 705 (3 parts, odd last part padded)
        "mix": [768, 640, 576, 575, 512, 320, 319, 256, 100, 70, 767, 705],
        "three": [768, 640, 576, 767, 705],
        "one-three": [256, 768, 319, 576, 70, 640],
        "two": [512, 575, 320, 400],
    }
    sizes = SIZES[a.sizes] if a.sizes in SIZES else [int(x) for x in a.sizes.split(",")]
    cfg = dict(world=a.world, layers=a.layers, passes=a.passes, seed=a.seed, sizes=sizes, order=a.order,
               gpu_scale=a.gpu_scale, host_scale=a.host_scale, slow_rank=a.slow_rank, p_sync=a.p_sync,
               p_barrier=a.p_barrier, p_logits=a.p_logits, fault=json.loads(a.fault) if a.fault else None,
               peer_timeout=a.peer_timeout, mutate=a.mutate, overlap=a.overlap,
               layers_var=[int(x) for x in a.layers_var.split(",")] if a.layers_var else None)
    out = run_config(cfg, hang_s=a.hang_s)
    s = summarize(out)
    print(json.dumps(s, indent=1, default=str))
    if out["hung"]:
        for r, d in sorted(out["dumps"].items()):
            print(f"===== dump rank {r}\n{d[:6000]}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(summary=s, out=out), f, default=str)
