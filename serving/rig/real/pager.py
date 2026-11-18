"""Expert pager for the real Muse Spark Open checkpoint on one GPU (rig-only).

Every Muse MoE layer keeps K=32 expert slots on the GPU (one EP8 rank's share); the 60
NVFP4 layers alias ONE shared slot set and the 2 BF16 layers another. A layer forward
reads the routed ids on the host, splits them into waves = the eight EP8 rank ranges
[32r, 32r+32), pages each wave's experts from the safetensors files into the slots,
points the module's expert map / local offset at rank r, runs the ORIGINAL forward
(which then computes only rank r's routes), and sums the wave outputs in fp32 (what the
all-reduce does on 8 GPUs).

Page-in reproduces stock post-load bytes by running the stock processing on the paged
slice: NVFP4 -> MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin (the Marlin
branch of process_weights_after_loading); BF16 on Hopper -> plain copy (stock
prepare_trtllm_weights only selects the Triton runner, it does not touch the weights).
"""

from __future__ import annotations

import json
import os
import re
import struct
import sys
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor

import torch

K = 32  # slots = one EP8 rank's share
NUM_EXPERTS = 256
NUM_RANKS = NUM_EXPERTS // K

EXPERT_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\."
    r"(gate_up_proj|down_proj)(_weight_scale|_weight_scale_2|_input_scale)?$"
)
FP4_BIG = ("gate_up_proj", "down_proj", "gate_up_proj_weight_scale", "down_proj_weight_scale")
FP4_SMALL = (
    "gate_up_proj_weight_scale_2",
    "down_proj_weight_scale_2",
    "gate_up_proj_input_scale",
    "down_proj_input_scale",
)
BF16_BIG = ("gate_up_proj", "down_proj")
# Attributes the stock Marlin processing leaves on the layer and _forward_marlin reads.
FP4_PROCESSED = (
    "w13_weight",
    "w2_weight",
    "w13_weight_scale",
    "w2_weight_scale",
    "w13_weight_scale_2",
    "w2_weight_scale_2",
)
ST_DTYPES = {
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "I32": torch.int32,
}


def log(msg):
    sys.stderr.write(f"[rig-pager pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


def is_expert_tensor(name: str) -> bool:
    return EXPERT_RE.match(name) is not None


class CkptIndex:
    """name -> (path, absolute byte offset, dtype, shape) from the safetensors headers."""

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self._headers = {}

    def _header(self, fname):
        h = self._headers.get(fname)
        if h is None:
            path = os.path.join(self.model_dir, fname)
            with open(path, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                h = (path, 8 + n, json.loads(f.read(n)))
            self._headers[fname] = h
        return h

    def tensor(self, name):
        path, base, meta = self._header(self.weight_map[name])
        m = meta[name]
        b, e = m["data_offsets"]
        return path, base + b, ST_DTYPES[m["dtype"]], tuple(m["shape"]), e - b


class Reader:
    """Parallel buffered preads (page cache = RAM tier) into pinned host buffers."""

    def __init__(self, nthreads=16, chunk=8 << 20):
        self.pool = ThreadPoolExecutor(nthreads, thread_name_prefix="rig-pager-read")
        self.chunk = chunk
        self._fds = {}
        self._lock = threading.Lock()

    def _fd(self, path, direct=False):
        with self._lock:
            fd = self._fds.get((path, direct))
            if fd is None:
                fd = os.open(path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
                self._fds[(path, direct)] = fd
            return fd

    @staticmethod
    def _pread(fd, mv, off, wait_event=None):
        if wait_event is not None:  # the pinned block is still being copied to the GPU
            wait_event.synchronize()
        got = 0
        n = len(mv)
        while got < n:
            r = os.preadv(fd, [mv[got:]], off + got)
            if r <= 0:
                raise IOError(f"short read fd={fd} off={off + got}")
            got += r
        return n

    def submit(self, path, offset, nbytes, dst_u8: torch.Tensor, wait_event=None, direct=False):
        """dst_u8: pinned, contiguous, uint8, >= nbytes. direct: O_DIRECT (offset, size and
        buffer 4 KiB aligned), i.e. bypass and do not pollute the page cache."""
        fd = self._fd(path, direct)
        mv = memoryview(dst_u8.numpy())
        futs = []
        for o in range(0, nbytes, self.chunk):
            n = min(self.chunk, nbytes - o)
            futs.append(self.pool.submit(self._pread, fd, mv[o : o + n], offset + o, wait_event))
        return futs


def _proc_io():
    out = {}
    try:
        with open("/proc/self/io") as f:
            for line in f:
                k, v = line.split(":")
                out[k.strip()] = int(v)
    except OSError:
        pass
    return out


class Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.t = {"read": 0.0, "h2d": 0.0, "process": 0.0, "compute": 0.0, "host": 0.0}
        self.bytes_requested = 0
        self.experts_paged = 0
        self.slot_hits = 0
        self.ram_hits = 0
        self.ram_bytes = 0
        self.gpu_hits = 0
        self.waves = 0
        self.layers = 0
        self.io0 = _proc_io()
        self.wall0 = time.perf_counter()

    def snapshot(self):
        io = _proc_io()
        disk = io.get("read_bytes", 0) - self.io0.get("read_bytes", 0)
        return {
            "wall_s": round(time.perf_counter() - self.wall0, 3),
            **{f"{k}_s": round(v, 3) for k, v in self.t.items()},
            "bytes_requested_GB": round(self.bytes_requested / 1e9, 3),
            "bytes_from_disk_GB": round(disk / 1e9, 3),
            "page_cache_hit": round(1 - disk / self.bytes_requested, 3) if self.bytes_requested else None,
            "ram_cache_hits": self.ram_hits,
            "bytes_from_ram_cache_GB": round(self.ram_bytes / 1e9, 3),
            "gpu_cache_hits": self.gpu_hits,
            "experts_paged": self.experts_paged,
            "slot_hits": self.slot_hits,
            "waves": self.waves,
            "layer_calls": self.layers,
        }


class BlockPool:
    """Pinned host blocks, one expert (all its big tensors back to back) per block."""

    def __init__(self, layout, nblocks):
        self.layout = {}  # name -> (offset in block, nbytes, dtype, shape)
        off = 0
        for n, (dt, shape, per) in layout.items():
            self.layout[n] = (off, per, dt, shape)
            off += per
        self.block = off
        self.buf = torch.empty(nblocks * off, dtype=torch.uint8, pin_memory=True)
        self.free = deque(range(nblocks))
        self.events = [None] * nblocks

    def u8(self, b, n):
        off, per, _, _ = self.layout[n]
        base = b * self.block + off
        return self.buf[base : base + per]

    def typed(self, b, n):
        _, _, dt, shape = self.layout[n]
        return self.u8(b, n).view(dt).view(shape)


class RamCache:
    """Explicit RAM tier for packed NVFP4 experts: LRU over (layer, expert) of pinned blocks
    (same layout as the pack). Hits are copied to the GPU straight from the cache block;
    misses are read into a cache block with O_DIRECT. Only decode inserts."""

    CHUNK = 1 << 31  # the pinned host allocator rounds sizes up to powers of two

    def __init__(self, layout, block, nblocks):
        self.layout = layout
        self.block = block
        self.per_chunk = self.CHUNK // block
        self.chunks = []
        left = nblocks
        while left > 0:
            n = min(self.per_chunk, left)
            self.chunks.append(torch.empty(self.CHUNK if n == self.per_chunk else n * block, dtype=torch.uint8, pin_memory=True))
            left -= n
        self.n = nblocks
        self.lru = OrderedDict()
        self.free = deque(range(nblocks))
        self.events = [None] * nblocks

    def u8(self, b):
        c = self.chunks[b // self.per_chunk]
        off = (b % self.per_chunk) * self.block
        return c[off : off + self.block]

    def typed(self, b, n):
        off, per, dt, shape = self.layout[n]
        return self.u8(b)[off : off + per].view(dt).view(shape)

    def lookup(self, key):
        b = self.lru.get(key)
        if b is not None:
            self.lru.move_to_end(key)
        return b

    def alloc(self, key):
        b = self.free.popleft() if self.free else self.lru.popitem(last=False)[1]
        self.lru[key] = b
        return b, self.events[b]


class GpuCache:
    """GPU tier for decode: LRU of processed NVFP4 experts kept on the device, restricted to
    layers < max_layer so that capacity >= 8 experts per cached layer (an LRU smaller than one
    step's working set would never hit). Hits are device-to-device copies into the slots.
    Released before prefill chunks so their activations keep the memory."""

    def __init__(self, processed, capacity, num_layers):
        self.shapes = {n: (t.dtype, tuple(t.shape[1:])) for n, t in processed.items()}
        self.capacity = capacity
        self.max_layer = min(num_layers, capacity // 8)
        self.bufs = None
        self.failed = False
        self.lru = OrderedDict()

    def ensure(self, device):
        if self.bufs is None and not self.failed:
            torch.cuda.empty_cache()  # hand the freed prefill activations back first
            try:
                self.bufs = {n: torch.empty((self.capacity, *shape), dtype=dt, device=device)
                             for n, (dt, shape) in self.shapes.items()}
            except torch.OutOfMemoryError:
                self.bufs = None
                self.failed = True  # until the next prefill releases memory
                torch.cuda.empty_cache()
                log("GPU cache: allocation failed, skipped for this decode")
        return self.bufs is not None

    def release(self):
        self.failed = False
        if self.bufs is not None:
            self.bufs = None
            self.lru.clear()
            torch.cuda.empty_cache()

    def lookup(self, key):
        i = self.lru.get(key)
        if i is not None:
            self.lru.move_to_end(key)
        return i

    def insert(self, key):
        i = len(self.lru) if len(self.lru) < self.capacity else self.lru.popitem(last=False)[1]
        self.lru[key] = i
        return i


class _Scratch(torch.nn.Module):
    """A K'-expert stand-in for MuseSpark1xFp4Experts, fed to the stock processing."""


class Pager:
    def __init__(self, model_dir):
        self.index = CkptIndex(model_dir)
        self.reader = Reader(int(os.environ.get("RIG_PAGER_THREADS", "16")))
        self.timing = os.environ.get("RIG_PAGER_TIMING", "1") == "1"
        self.stats = Stats()
        self.fp4_raw = None  # shared raw slot params (construction only)
        self.fp4_processed = None  # shared processed slot params (what forward reads)
        self.fp4_workspace = None
        self.fp4_quant_method = None
        self.fp4_ref_layer = None
        self.bf16_slots = None
        self.slot_owner = {"fp4": [None] * K, "bf16": [None] * K}
        self.small = {}  # (layer, name) -> cpu tensor [256, ...]
        self._locs = {}
        self.gpu_raw = {}
        self.expert_maps = None
        self.recorder = None
        self.ram_cache = None
        self.gpu_cache = None
        self.forward_hook = None  # callable(layer, ids_cpu) for recording/stats
        self.finalized = False

    # ---------------------------------------------------------------- construction
    def adopt_fp4(self, layer):
        """Called right after MuseSpark1xFp4Experts.__init__ (K local experts)."""
        if self.fp4_raw is None:
            self.fp4_raw = {}
            for n in FP4_BIG:
                p = layer._parameters[n]
                p.data.zero_()
                self.fp4_raw[n] = p
        for n in FP4_BIG:
            layer._parameters[n] = self.fp4_raw[n]
        layer._rig_paged = "fp4"

    def adopt_bf16(self, layer):
        if self.bf16_slots is None:
            self.bf16_slots = {}
            for n in BF16_BIG:
                p = layer._parameters[n]
                p.data.zero_()
                self.bf16_slots[n] = p
        for n in BF16_BIG:
            layer._parameters[n] = self.bf16_slots[n]
        layer._rig_paged = "bf16"

    def process_fp4_layer(self, quant_method, layer, orig_process):
        """Replacement for process_weights_after_loading on a paged FP4 layer."""
        if self.fp4_processed is None:
            orig_process(quant_method, layer)  # stock Marlin processing of the slot set
            self.fp4_processed = {n: getattr(layer, n) for n in FP4_PROCESSED}
            self.fp4_workspace = layer.workspace
            self.fp4_quant_method = quant_method
            self.fp4_ref_layer = layer
            return
        for _, native in quant_method._MARLIN_PARAM_ALIASES:
            if native in layer._parameters:
                del layer._parameters[native]
        for n in FP4_PROCESSED:
            setattr(layer, n, self.fp4_processed[n])
        layer.workspace = self.fp4_workspace

    def finalize(self, model):
        from sglang.srt.models.muse_spark import MuseSpark1xMoE

        self.fp4_raw = None
        dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        self.expert_maps = []
        for r in range(NUM_RANKS):
            m = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32, device=dev)
            m[r * K : (r + 1) * K] = torch.arange(K, dtype=torch.int32, device=dev)
            self.expert_maps.append(m)
        self.layer_kind = {}
        for mod in model.modules():
            if isinstance(mod, MuseSpark1xMoE):
                kind = getattr(mod.experts, "_rig_paged", None)
                assert kind in ("fp4", "bf16"), f"layer {mod.layer_idx} not paged"
                mod.experts._rig_layer = mod.layer_idx
                self.layer_kind[mod.layer_idx] = kind
        # Small per-expert scales: keep all 256 in host RAM.
        for L, kind in self.layer_kind.items():
            if kind != "fp4":
                continue
            for n in FP4_SMALL:
                path, off, dt, shape, nb = self.index.tensor(self._name(L, n))
                with open(path, "rb") as f:
                    f.seek(off)
                    buf = bytearray(f.read(nb))
                self.small[(L, n)] = torch.frombuffer(buf, dtype=dt).reshape(shape).clone()
        # Pinned block pools + GPU raw staging (one wave of NVFP4 experts).
        L_fp4 = next(L for L, k in self.layer_kind.items() if k == "fp4")
        L_bf16 = next((L for L, k in self.layer_kind.items() if k == "bf16"), None)
        self.spec = {}
        self.pools = {}
        nblocks = {"fp4": int(os.environ.get("RIG_PAGER_FP4_BLOCKS", "64")),
                   "bf16": int(os.environ.get("RIG_PAGER_BF16_BLOCKS", "48"))}
        for kind, L, names in (("fp4", L_fp4, FP4_BIG), ("bf16", L_bf16, BF16_BIG)):
            if L is None:
                continue
            layout = {}
            for n in names:
                _, _, dt, shape, nb = self.index.tensor(self._name(L, n))
                assert shape[0] == NUM_EXPERTS, (n, shape)
                layout[n] = (dt, shape[1:], nb // NUM_EXPERTS)
                self.spec[(kind, n)] = layout[n]
                if kind == "fp4":
                    self.gpu_raw[n] = torch.empty((K, *shape[1:]), dtype=dt, device=dev)
            self.pools[kind] = BlockPool(layout, nblocks[kind])
        self.direct_min_tokens = int(os.environ.get("RIG_PAGER_DIRECT_MIN_TOKENS", "64"))  # 0 = never
        if self.direct_min_tokens <= 0:
            self.direct_min_tokens = 1 << 62
        self.pack_dir = os.environ.get("RIG_PACK_DIR")
        self.pack_ok = {}
        if self.pack_dir:
            layout = {}
            for n in FP4_PROCESSED:
                t = self.fp4_processed[n].data
                layout[n] = (t.dtype, tuple(t.shape[1:]), t[0].numel() * t.element_size())
            used = sum(v[2] for v in layout.values())
            layout["_pad"] = (torch.uint8, (-used % 4096,), -used % 4096)
            self.pools["fp4p"] = BlockPool(layout, nblocks["fp4"])
            self.pack_block = self.pools["fp4p"].block
            self.pack_layout_desc = {n: [str(v[0]), list(v[1]), v[2]] for n, v in layout.items()}
            os.makedirs(self.pack_dir, exist_ok=True)
            for L, kind in self.layer_kind.items():
                if kind == "fp4":
                    self.pack_ok[L] = self._pack_done_ok(L)
            log(f"pack {self.pack_dir}: {sum(self.pack_ok.values())}/{len(self.pack_ok)} fp4 layers complete, block {self.pack_block} B")
            gb = float(os.environ.get("RIG_RAM_CACHE_GB", "0"))
            if gb > 0:
                t0 = time.time()
                nb = int(gb * 2**30 // RamCache.CHUNK) * (RamCache.CHUNK // self.pack_block)
                self.ram_cache = RamCache(self.pools["fp4p"].layout, self.pack_block, nb)
                log(f"RAM cache: {nb} expert blocks ({nb * self.pack_block / 2**30:.1f} GiB pinned) in {time.time() - t0:.0f}s")
        gpu_gb = float(os.environ.get("RIG_GPU_CACHE_GB", "0"))
        if gpu_gb > 0 and self.pack_dir:
            per = sum(t[0].numel() * t.element_size() for t in (p.data for p in self.fp4_processed.values()))
            cap = int(gpu_gb * 2**30 // per)
            # A looked-up entry must not be evicted by the inserts of the same layer call (<= 256).
            assert cap >= NUM_EXPERTS, f"RIG_GPU_CACHE_GB too small: {cap} entries < {NUM_EXPERTS}"
            self.gpu_cache = GpuCache({n: p.data for n, p in self.fp4_processed.items()}, cap, 62)
            log(f"GPU cache: {self.gpu_cache.capacity} experts ({gpu_gb} GiB) for layers < {self.gpu_cache.max_layer}, decode only")
        torch.cuda.empty_cache()
        self.finalized = True
        log(
            f"finalized: {sum(k == 'fp4' for k in self.layer_kind.values())} fp4 + "
            f"{sum(k == 'bf16' for k in self.layer_kind.values())} bf16 paged layers; "
            f"pinned {sum(p.buf.numel() for p in self.pools.values()) / 2**30:.2f} GiB; "
            f"gpu raw staging {sum(t.numel() * t.element_size() for t in self.gpu_raw.values()) / 2**30:.2f} GiB; "
            f"torch allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB"
        )

    @staticmethod
    def _name(L, n):
        return f"model.language_model.layers.{L}.mlp.experts.{n}"

    # ---------------------------------------------------------------- page-in
    def _loc(self, L, n):
        v = self._locs.get((L, n))
        if v is None:
            path, off, dt, shape, nb = self.index.tensor(self._name(L, n))
            v = (path, off, nb // NUM_EXPERTS)
            self._locs[(L, n)] = v
        return v

    def _pack_path(self, L):
        return os.path.join(self.pack_dir, f"fp4_L{L:02d}.bin")

    def _pack_done_ok(self, L):
        try:
            with open(self._pack_path(L) + ".done") as f:
                d = json.load(f)
            return d["layout"] == self.pack_layout_desc and os.path.getsize(self._pack_path(L)) == NUM_EXPERTS * self.pack_block
        except (OSError, ValueError, KeyError):
            return False

    def build_pack(self):
        """Fill the processed-expert store: every NVFP4 expert goes once through the normal raw
        page-in (stock processing into the slots), then the slot bytes are written to
        /nvme/pack/fp4_L<L>.bin at e * block. Later page-ins of a packed layer are plain copies."""
        todo = [L for L, ok in sorted(self.pack_ok.items()) if not ok]
        if not todo:
            return
        pool = self.pools["fp4p"]
        stage = [BlockPool({n: v for n, v in zip(pool.layout, [(l[2], l[3], l[1]) for l in pool.layout.values()])}, K) for _ in range(2)]
        writer = ThreadPoolExecutor(1, thread_name_prefix="rig-pack-write")
        pending = [None, None]
        t0 = time.time()
        for li, L in enumerate(todo):
            fd = os.open(self._pack_path(L), os.O_WRONLY | os.O_CREAT, 0o644)
            os.ftruncate(fd, NUM_EXPERTS * self.pack_block)
            for r in range(NUM_RANKS):
                i = (li * NUM_RANKS + r) % 2
                if pending[i] is not None:
                    pending[i].result()
                self.page_layer("fp4", L, [(r, list(range(r * K, (r + 1) * K)))], None, use_pack=False)
                for j in range(K):
                    for n in FP4_PROCESSED:
                        stage[i].typed(j, n).copy_(self.fp4_processed[n].data[j], non_blocking=True)
                torch.cuda.current_stream().synchronize()
                pending[i] = writer.submit(os.pwrite, fd, memoryview(stage[i].buf.numpy()), r * K * self.pack_block)
            for f in pending:
                if f is not None:
                    f.result()
            os.fsync(fd)
            os.close(fd)
            with open(self._pack_path(L) + ".done", "w") as f:
                json.dump({"layout": self.pack_layout_desc, "layer": L, "sglang_commit": os.environ.get("SGLANG_BUILD_COMMIT")}, f)
            self.pack_ok[L] = True
            log(f"pack: layer {L} written ({li + 1}/{len(todo)}, {time.time() - t0:.0f}s)")
        writer.shutdown()

    def page_in(self, kind, L, r, experts):
        """Make slots e - 32r hold layer L's experts (global ids, sorted)."""
        self.page_layer(kind, L, [(r, list(experts))], None)

    def page_layer(self, kind, L, waves, compute, use_pack=True, num_tokens=1):
        """Pipelined page-in of one layer: every read of every wave is queued up front into
        the pinned block pool (bounded by its size); each expert is copied to the GPU as soon
        as its reads land; then the wave is processed (NVFP4) and computed, in wave order.
        Packed NVFP4 layers read already-processed bytes and copy them straight into the slots."""
        owner = self.slot_owner[kind]
        packed = use_pack and kind == "fp4" and self.pack_ok.get(L, False)
        pool = self.pools["fp4p" if packed else kind]
        names = FP4_BIG if kind == "fp4" else BF16_BIG
        # Prefill streams (nearly) every expert once per chunk; keep it out of the page cache
        # so the experts decode keeps re-reading stay cached.
        direct = packed and num_tokens >= self.direct_min_tokens
        plan, pending = [], deque()
        sim = list(owner)  # waves of one layer reuse slot indices: track ownership wave by wave
        for r, experts in waves:
            need = [e for e in experts if sim[e - r * K] != (L, e)]
            for e in experts:
                sim[e - r * K] = (L, e)
            self.stats.slot_hits += len(experts) - len(need)
            plan.append((r, need))
            pending.extend(need)
        inflight = {}

        cache = self.ram_cache if packed else None
        cache_insert = cache is not None and num_tokens < self.direct_min_tokens
        gcache = self.gpu_cache if packed else None
        if gcache is not None:
            if num_tokens >= self.direct_min_tokens:
                gcache.release()
                gcache = None
            elif L >= gcache.max_layer or not gcache.ensure(self.device):
                gcache = None

        def pump():
            while pending:
                e = pending[0]
                if gcache is not None:
                    gi = gcache.lookup((L, e))
                    if gi is not None:
                        pending.popleft()
                        inflight[e] = ("gpu", gi, [])
                        self.stats.gpu_hits += 1
                        continue
                if cache is not None:
                    cb = cache.lookup((L, e))
                    if cb is not None:
                        pending.popleft()
                        inflight[e] = ("ram", cb, [])
                        self.stats.ram_hits += 1
                        self.stats.ram_bytes += cache.block
                        continue
                    if cache_insert:
                        pending.popleft()
                        cb, ev = cache.alloc((L, e))
                        inflight[e] = ("ram", cb, self.reader.submit(
                            self._pack_path(L), e * cache.block, cache.block, cache.u8(cb), wait_event=ev, direct=True))
                        self.stats.bytes_requested += cache.block
                        continue
                if not pool.free:
                    break
                e = pending.popleft()
                b = pool.free.popleft()
                ev = pool.events[b]
                futs = []
                if packed:
                    blk = pool.buf[b * pool.block : (b + 1) * pool.block]
                    futs += self.reader.submit(self._pack_path(L), e * pool.block, pool.block, blk, wait_event=ev, direct=direct)
                    self.stats.bytes_requested += pool.block
                else:
                    for n in names:
                        path, off, per = self._loc(L, n)
                        futs += self.reader.submit(path, off + e * per, per, pool.u8(b, n), wait_event=ev)
                        self.stats.bytes_requested += per
                inflight[e] = ("pool", b, futs)

        pump()
        for r, need in plan:
            if need:
                t_read = 0.0
                t0 = time.perf_counter()
                for i, e in enumerate(need):
                    if e not in inflight:
                        pump()
                    src, b, futs = inflight.pop(e)
                    tw = time.perf_counter()
                    for f in futs:
                        f.result()
                    t_read += time.perf_counter() - tw
                    if packed and src == "gpu":
                        for n in FP4_PROCESSED:
                            self.fp4_processed[n].data[e - r * K].copy_(gcache.bufs[n][b])
                        continue
                    if packed:
                        holder = cache if src == "ram" else pool
                        gi = gcache.insert((L, e)) if gcache is not None else None
                        for n in FP4_PROCESSED:
                            slot = self.fp4_processed[n].data[e - r * K]
                            slot.copy_(holder.typed(b, n), non_blocking=True)
                            if gi is not None:  # stream-ordered after the H2D above
                                gcache.bufs[n][gi].copy_(slot)
                    else:
                        for n in names:
                            view = pool.typed(b, n)
                            if kind == "fp4":
                                self.gpu_raw[n][i].copy_(view, non_blocking=True)
                            else:
                                self.bf16_slots[n].data[e - r * K].copy_(view, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record()
                    if src == "ram":  # the block may be evicted and refilled once this copy is done
                        cache.events[b] = ev
                    else:
                        pool.events[b] = ev
                        pool.free.append(b)
                        pump()
                if self.timing:
                    torch.cuda.current_stream().synchronize()
                t1 = time.perf_counter()
                self.stats.t["read"] += t_read
                self.stats.t["h2d"] += (t1 - t0) - t_read
                if kind == "fp4" and not packed:
                    processed = self.process_fp4(L, need)
                    idx = torch.tensor([e - r * K for e in need], dtype=torch.long, device=self.device)
                    for n in FP4_PROCESSED:
                        dst, val = self.fp4_processed[n].data, processed[n]
                        if dst.dtype == torch.float8_e4m3fn:  # index_copy_ has no fp8 kernel
                            dst, val = dst.view(torch.uint8), val.view(torch.uint8)
                        dst.index_copy_(0, idx, val)
                    if self.timing:
                        torch.cuda.current_stream().synchronize()
                    self.stats.t["process"] += time.perf_counter() - t1
                for e in need:
                    owner[e - r * K] = (L, e)
                self.stats.experts_paged += len(need)
            if compute is not None:
                compute(r)
        assert not inflight and not pending

    def process_fp4(self, L, experts):
        """Stock Marlin processing of a len(experts)-expert slice; returns FP4_PROCESSED."""
        cnt = len(experts)
        ref = self.fp4_ref_layer
        s = _Scratch()
        s.moe_runner_config = ref.moe_runner_config
        s.intermediate_size_per_partition = ref.intermediate_size_per_partition
        s.params_dtype = ref.params_dtype
        s.quant_config = ref.quant_config
        s.num_experts = cnt
        s.num_local_experts = cnt
        idx = torch.tensor(experts, dtype=torch.long)
        for n in FP4_BIG:
            s.register_parameter(n, torch.nn.Parameter(self.gpu_raw[n][:cnt], requires_grad=False))
        for n in FP4_SMALL:
            v = self.small[(L, n)].index_select(0, idx).to(self.device)
            s.register_parameter(n, torch.nn.Parameter(v, requires_grad=False))
        self.fp4_quant_method._process_weights_for_marlin(s)
        return {n: getattr(s, n).data for n in FP4_PROCESSED}

    # ---------------------------------------------------------------- forward
    def waves(self, ids_cpu):
        flat = torch.unique(ids_cpu.flatten()).tolist()
        by_rank = {}
        for e in flat:
            if e < 0:
                continue
            by_rank.setdefault(e // K, []).append(e)
        return sorted(by_rank.items())

    def run_layer(self, module, kind, orig_forward, args, kwargs, topk_ids):
        L = module._rig_layer
        t0 = time.perf_counter()
        ids_cpu = topk_ids.to("cpu")
        if self.forward_hook is not None:
            self.forward_hook(L, ids_cpu)
        self.stats.layers += 1
        acc = [None, None]
        self.stats.t["host"] += time.perf_counter() - t0

        def compute(r):
            tc = time.perf_counter()
            if kind == "fp4":
                module._expert_map = self.expert_maps[r]
            module.local_expert_offset = r * K
            out = orig_forward(module, *args, **kwargs)
            acc[1] = out.dtype
            acc[0] = out.float() if acc[0] is None else acc[0].add_(out)
            if self.timing:
                torch.cuda.current_stream().synchronize()
            self.stats.t["compute"] += time.perf_counter() - tc
            self.stats.waves += 1

        self.page_layer(kind, L, self.waves(ids_cpu), compute, num_tokens=int(ids_cpu.shape[0]))
        return acc[0].to(acc[1])


PAGER: Pager | None = None


def get_pager():
    global PAGER
    if PAGER is None:
        PAGER = Pager(os.environ["RIG_PAGER_MODEL"])
    return PAGER
