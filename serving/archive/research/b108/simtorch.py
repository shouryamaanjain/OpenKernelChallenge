"""CPU stand-in for the slice of torch that the pipelined-pass protocol touches.

One rank = one OS process ("device"). GPU semantics kept:
  * a Stream is a FIFO executed by its own worker thread; ops run in enqueue order;
  * Event.record() bumps the event's record count on the HOST at call time and enqueues
    a marker; the marker sets the completed count when the stream reaches it;
  * Stream.wait_event(e) captures e's LATEST record count at call time (cudaStreamWaitEvent)
    and enqueues a wait for that record; an event never recorded is a no-op;
  * interprocess events live in a shared /dev/shm table, so a peer process can wait on them;
  * tensor writes / copies are ops on the current stream that touch numpy memory WHEN THE
    STREAM EXECUTES THEM (so early / stale reads show up as wrong data);
  * "cuda" tensors made by torch.zeros live in /dev/shm files so peers can map them (CUDA IPC).
  * NCCL-like collectives are modelled as a GPU-side rendezvous (see nccl_rendezvous).
"""

from __future__ import annotations

import collections
import contextlib
import itertools
import os
import random
import threading
import time
import types

import numpy as np

# ----------------------------------------------------------------------------- config
_CFG = dict(
    rank=0,
    world=1,
    rundir="/tmp",
    gpu_scale=1.0,  # multiplies every simulated GPU op duration
    host_scale=1.0,  # multiplies injected host delays
    seed=0,
    max_events=4096,
)
_rng = random.Random(0)
_rng_lock = threading.Lock()
ERRORS: list = []  # (kind, message) found by GPU-side checks
_err_lock = threading.Lock()
PROGRESS = None  # shared int64 [world] progress counters (set by harness)
STATS = collections.Counter()


def configure(**kw):
    _CFG.update(kw)
    _rng.seed(_CFG["seed"])


def report_error(kind, msg):
    with _err_lock:
        ERRORS.append((kind, msg))


def _heavy(mean_ms):
    """Heavy-tailed delay in seconds: mostly ~mean, sometimes 10-50x."""
    with _rng_lock:
        u = _rng.random()
        if u < 0.02:
            x = _rng.uniform(10, 50)
        elif u < 0.15:
            x = _rng.uniform(2, 6)
        elif u < 0.4:
            x = 0.0
        else:
            x = _rng.expovariate(1.0)
    return x * mean_ms * 1e-3


def host_delay(mean_ms=0.15):
    d = _heavy(mean_ms) * _CFG["host_scale"]
    if d > 0:
        time.sleep(d)
    else:
        time.sleep(0)  # still yields the GIL


def gpu_time(mean_ms=0.15):
    return _heavy(mean_ms) * _CFG["gpu_scale"]


def bump_progress():
    if PROGRESS is not None:
        PROGRESS[_CFG["rank"]] += 1


# ----------------------------------------------------------------------------- dtypes
class DType:
    def __init__(self, name, np_dtype):
        self.name = name
        self.np = np.dtype(np_dtype)
        self.itemsize = self.np.itemsize

    def __repr__(self):
        return f"simtorch.{self.name}"


uint8 = DType("uint8", np.uint8)
int16 = DType("int16", np.int16)
int32 = DType("int32", np.int32)
int64 = DType("int64", np.int64)
float32 = DType("float32", np.float32)
# 16-bit floats are carried as uint16 (wrapping sums keep checks exact).
bfloat16 = DType("bfloat16", np.uint16)
float16 = DType("float16", np.uint16)
_BY_NP = {np.dtype(np.uint8): uint8, np.dtype(np.int16): int16, np.dtype(np.int32): int32,
          np.dtype(np.int64): int64, np.dtype(np.float32): float32, np.dtype(np.uint16): bfloat16}


class device:  # torch.device and torch.cuda.device share a name in torch; here: torch.device
    def __init__(self, type_="cuda", index=0):
        if isinstance(type_, device):
            type_, index = type_.type, type_.index
        self.type = type_
        self.index = index

    def __repr__(self):
        return f"device({self.type}:{self.index})"


# ----------------------------------------------------------------------------- streams
_cv = threading.Condition()  # notified on every op completion in this process
_streams: list = []
_tls = threading.local()


class _Op:
    __slots__ = ("kind", "dur", "fn", "ev", "seq", "tag")

    def __init__(self, kind, dur=0.0, fn=None, ev=None, seq=0, tag=""):
        self.kind, self.dur, self.fn, self.ev, self.seq, self.tag = kind, dur, fn, ev, seq, tag


class Stream:
    _ids = itertools.count()

    def __init__(self, device=None, priority=0, name=None):
        self.id = next(Stream._ids)
        self.name = name or f"s{self.id}"
        self._q = collections.deque()
        self._qcv = threading.Condition()
        self._running = None  # op being executed
        self._worker = threading.Thread(target=self._loop, daemon=True, name=f"gpu-{self.name}")
        self._worker.start()
        _streams.append(self)

    def __repr__(self):
        return f"<Stream {self.name}>"

    # -- worker
    def _loop(self):
        while True:
            with self._qcv:
                while not self._q:
                    self._qcv.wait()
                op = self._q[0]
                self._running = op
            try:
                if op.kind == "work":
                    if op.dur > 0:
                        time.sleep(op.dur)
                    if op.fn is not None:
                        op.fn()
                elif op.kind == "record":
                    op.ev._complete(op.seq, self)
                elif op.kind == "wait":
                    op.ev._block_until(op.seq)
                elif op.kind == "host":
                    op.fn()
            except BaseException as e:  # a check raised: keep the stream alive
                report_error("gpu-op-exception", f"{self.name} {op.kind} {op.tag}: {e!r}")
            with self._qcv:
                self._q.popleft()
                self._running = None
            with _cv:
                _cv.notify_all()
            bump_progress()

    def _enqueue(self, op):
        with self._qcv:
            self._q.append(op)
            self._qcv.notify()

    # -- torch API
    def wait_event(self, event):
        target = event._latest()
        if target > 0:
            self._enqueue(_Op("wait", ev=event, seq=target, tag=getattr(event, "name", "")))

    def wait_stream(self, other):
        if other is self:
            return
        ev = Event()
        ev.record(other)
        self.wait_event(ev)

    def record_event(self, event=None):
        event = event or Event()
        event.record(self)
        return event

    def synchronize(self):
        done = threading.Event()
        self._enqueue(_Op("host", fn=done.set, tag="sync"))
        while not done.wait(1.0):
            pass

    def query(self):
        with self._qcv:
            return not self._q

    def describe(self):
        with self._qcv:
            head = list(self._q)[:3]
        return f"{self.name}: {len(self._q)} queued, head=" + ", ".join(
            f"{o.kind}:{o.tag}:{getattr(o.ev, 'name', '')}#{o.seq}" for o in head)

    # extra: enqueue simulated work
    def work(self, fn=None, dur=None, tag=""):
        self._enqueue(_Op("work", dur=gpu_time() if dur is None else dur, fn=fn, tag=tag))


# ----------------------------------------------------------------------------- events
_event_table = None  # np.memmap [max_events_total, 2] int64: (recorded, completed)
_event_owner = None  # np.memmap [max_events_total] int64: stream id+1 of the recording stream
_event_next = itertools.count()


def _attach_event_table():
    global _event_table, _event_owner
    if _event_table is None:
        n = _CFG["max_events"] * _CFG["world"]
        path = os.path.join(_CFG["rundir"], "events.bin")
        _event_table = np.memmap(path, dtype=np.int64, mode="r+", shape=(n, 2))
        _event_owner = np.memmap(path + ".own", dtype=np.int64, mode="r+", shape=(n,))


def create_shared_tables(rundir, world, max_events=4096):
    n = max_events * world
    for p, size in ((os.path.join(rundir, "events.bin"), n * 16), (os.path.join(rundir, "events.bin.own"), n * 8)):
        with open(p, "wb") as f:
            f.truncate(size)


class Event:
    def __init__(self, enable_timing=False, blocking=False, interprocess=False):
        self.interprocess = interprocess
        self.name = ""
        if interprocess:
            _attach_event_table()
            self.index = _CFG["rank"] * _CFG["max_events"] + next(_event_next)
            assert self.index < (_CFG["rank"] + 1) * _CFG["max_events"]
            self.cell = _event_table[self.index]
            self.name = f"ipc{self.index}"
        else:
            self.index = None
            self.cell = np.zeros(2, dtype=np.int64)
        self._lock = threading.Lock()

    def _latest(self):
        return int(self.cell[0])

    def record(self, stream=None):
        stream = stream or current_stream()
        with self._lock:
            seq = int(self.cell[0]) + 1
            if self.interprocess:
                owner = int(_event_owner[self.index])
                if owner and owner != stream.id + 1:
                    report_error("ipc-event-multi-stream",
                                 f"{self.name} recorded on {stream.name} after stream id {owner - 1}")
                _event_owner[self.index] = stream.id + 1
            # Host-visible "latest record" moves now (cudaEventRecord returns).
            self.cell[0] = seq
        stream._enqueue(_Op("record", ev=self, seq=seq, tag=self.name))

    def _complete(self, seq, stream):
        if seq <= int(self.cell[1]):
            report_error("event-out-of-order", f"{self.name} record {seq} after {int(self.cell[1])}")
        self.cell[1] = max(int(self.cell[1]), seq)

    def _block_until(self, seq):
        while int(self.cell[1]) < seq:
            with _cv:
                _cv.wait(0.0005 if not self.interprocess else 0.0003)

    def wait(self, stream=None):
        (stream or current_stream()).wait_event(self)

    def synchronize(self):
        self._block_until(self._latest())

    def query(self):
        return int(self.cell[1]) >= int(self.cell[0])

    def ipc_handle(self):
        assert self.interprocess
        return ("ipc-event", self.index)

    @classmethod
    def from_ipc_handle(cls, device_, handle):
        _attach_event_table()
        ev = cls.__new__(cls)
        ev.interprocess = True
        ev.index = handle[1]
        ev.cell = _event_table[ev.index]
        ev.name = f"ipc{ev.index}"
        ev._lock = threading.Lock()
        return ev


# ----------------------------------------------------------------------------- cuda module
class _CudaModule(types.SimpleNamespace):
    pass


_default_stream = None


def _get_default_stream():
    global _default_stream
    if _default_stream is None:
        _default_stream = Stream(name="default")
    return _default_stream


def current_stream(device=None):
    s = getattr(_tls, "stream", None)
    return s if s is not None else _get_default_stream()


class _StreamCtx:
    def __init__(self, stream):
        self.stream = stream

    def __enter__(self):
        self.prev = getattr(_tls, "stream", None)
        if self.stream is not None:
            _tls.stream = self.stream
        return self.stream

    def __exit__(self, *a):
        _tls.stream = self.prev
        return False


def _stream_ctx(stream):
    return _StreamCtx(stream)


class _DeviceCtx:
    def __init__(self, dev):
        self.dev = dev

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def synchronize(device=None):
    STATS["synchronize"] += 1
    events = []
    for s in list(_streams):
        done = threading.Event()
        s._enqueue(_Op("host", fn=done.set, tag="device-sync"))
        events.append(done)
    for d in events:
        while not d.wait(1.0):
            pass


_SYNC_HOOK = None  # optional callable(kind) the harness uses to model trim_cache's memory stats


def memory_stats_as_nested_dict():
    v = _SYNC_HOOK() if _SYNC_HOOK else (0, 0)
    reserved, allocated = v
    return {"reserved_bytes": {"all": {"current": reserved}},
            "allocated_bytes": {"all": {"current": allocated}}}


cuda = _CudaModule(
    Stream=Stream,
    Event=Event,
    current_stream=current_stream,
    stream=_stream_ctx,
    device=_DeviceCtx,
    current_device=lambda: 0,
    synchronize=synchronize,
    empty_cache=lambda: None,
    is_available=lambda: True,
    is_current_stream_capturing=lambda: False,
    memory_stats_as_nested_dict=memory_stats_as_nested_dict,
)

# ----------------------------------------------------------------------------- tensors
_shared_regions = {}  # base data_ptr -> (path, nbytes)
_shm_counter = itertools.count()


def _shared_array(nbytes, path=None):
    if path is None:
        path = os.path.join(_CFG["rundir"], f"shm-r{_CFG['rank']}-{next(_shm_counter)}.bin")
        with open(path, "wb") as f:
            f.truncate(max(nbytes, 1))
    a = np.memmap(path, dtype=np.uint8, mode="r+", shape=(nbytes,))
    return a, path


def _ptr(a):
    return a.__array_interface__["data"][0]


class Tensor:
    def __init__(self, a, dev="cuda"):
        self.a = a
        self.device = device(dev, 0) if isinstance(dev, str) else dev

    # -- metadata
    @property
    def shape(self):
        return tuple(self.a.shape)

    def size(self, d=None):
        return self.shape if d is None else self.shape[d]

    @property
    def dtype(self):
        return _BY_NP[self.a.dtype]

    def numel(self):
        return int(self.a.size)

    def element_size(self):
        return self.a.dtype.itemsize

    def dim(self):
        return self.a.ndim

    def data_ptr(self):
        return _ptr(self.a)

    def is_contiguous(self):
        return self.a.flags.c_contiguous

    def __len__(self):
        return self.a.shape[0]

    def __repr__(self):
        return f"T{self.shape}{self.dtype}"

    # -- views
    def view(self, *args):
        if len(args) == 1 and isinstance(args[0], DType):
            return Tensor(self.a.view(args[0].np), self.device)
        shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
        b = self.a.view()
        b.shape = tuple(int(x) for x in shape)  # raises if not expressible as a view
        return Tensor(b, self.device)

    def reshape(self, *args):
        shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
        if self.a.flags.c_contiguous:
            return self.view(*shape)
        return self.contiguous().view(*shape)

    def __getitem__(self, idx):
        if isinstance(idx, Tensor):
            raise NotImplementedError("advanced indexing")
        return Tensor(self.a[idx], self.device)

    def __setitem__(self, idx, value):
        dst = self.a

        def fn():
            dst[idx] = value.a if isinstance(value, Tensor) else value

        current_stream().work(fn, dur=gpu_time(0.01), tag="setitem")

    def contiguous(self):
        if self.a.flags.c_contiguous:
            return self
        out = Tensor(np.empty(self.a.shape, self.a.dtype), self.device)
        src = self.a
        current_stream().work(lambda: np.copyto(out.a, src), dur=gpu_time(0.02), tag="contig")
        return out

    def copy_(self, src):
        dst = self.a
        s = src.a

        def fn():
            np.copyto(dst, s.reshape(dst.shape))

        current_stream().work(fn, dur=gpu_time(0.05), tag="copy_")
        return self

    def zero_(self):
        dst = self.a
        current_stream().work(lambda: dst.fill(0), dur=gpu_time(0.01), tag="zero_")
        return self

    def fill_(self, v):
        dst = self.a
        current_stream().work(lambda: dst.fill(v), dur=gpu_time(0.01), tag="fill_")
        return self

    # -- factories
    def new_empty(self, shape, dtype=None):
        shape = shape if isinstance(shape, (tuple, list)) else (shape,)
        return Tensor(np.full(tuple(shape), 0xA5, dtype=(dtype or self.dtype).np), self.device)

    def new_zeros(self, shape, dtype=None):
        shape = shape if isinstance(shape, (tuple, list)) else (shape,)
        return Tensor(np.zeros(tuple(shape), dtype=(dtype or self.dtype).np), self.device)

    def new_tensor(self, data):
        return Tensor(np.array(data, dtype=self.a.dtype), self.device)

    def new_full(self, shape, value):
        return Tensor(np.full(tuple(shape), value, dtype=self.a.dtype), self.device)

    def to(self, dtype=None, device=None, **kw):
        if isinstance(dtype, DType) and dtype.np != self.a.dtype:
            out = Tensor(np.zeros(self.a.shape, dtype.np), self.device)
            src = self.a
            current_stream().work(lambda: np.copyto(out.a, src.astype(dtype.np)), dur=gpu_time(0.02), tag="to")
            return out
        return self

    def cpu(self):
        if self.device.type == "cpu":
            return self
        current_stream().synchronize()  # D2H copy: host blocks on the current stream
        return Tensor(self.a.copy(), "cpu")

    def numpy(self):
        return self.a

    def tolist(self):
        if self.device.type != "cpu":
            current_stream().synchronize()
        return self.a.tolist()

    def item(self):
        if self.device.type != "cpu":
            current_stream().synchronize()
        return self.a.item()

    def record_stream(self, s):
        pass

    def index_select(self, dim, index):
        assert dim == 0
        out = Tensor(np.zeros((index.a.shape[0], *self.a.shape[1:]), self.a.dtype), self.device)
        src, idx = self.a, index.a

        def fn():
            np.copyto(out.a, src[np.clip(idx, 0, src.shape[0] - 1)])

        current_stream().work(fn, dur=gpu_time(0.03), tag="index_select")
        return out

    def index_add_(self, dim, index, source):
        assert dim == 0
        dst, idx, src = self.a, index.a, source.a

        def fn():
            np.add.at(dst, np.clip(idx, 0, dst.shape[0] - 1), src.astype(dst.dtype))

        current_stream().work(fn, dur=gpu_time(0.03), tag="index_add_")
        return self


def zeros(*shape, dtype=float32, device="cuda"):
    shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    shape = tuple(int(x) for x in shape)
    n = int(np.prod(shape)) * dtype.itemsize
    if (device == "cuda" or getattr(device, "type", None) == "cuda"):
        raw, path = _shared_array(n)
        _shared_regions[_ptr(raw)] = (path, n)
        a = raw.view(dtype.np).reshape(shape)
        return Tensor(a, "cuda")
    return Tensor(np.zeros(shape, dtype.np), "cpu")


def empty(*shape, dtype=float32, device="cuda"):
    shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    return Tensor(np.full(tuple(int(x) for x in shape), 0x5A, dtype=dtype.np), "cuda")


def ones(*shape, dtype=float32, device="cuda"):
    shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    return Tensor(np.ones(tuple(int(x) for x in shape), dtype=dtype.np), "cuda")


def tensor(data, dtype=None, device="cuda"):
    a = np.array(data, dtype=(dtype.np if dtype else None))
    return Tensor(a, "cuda")


def sum(x, dim=0, out=None):  # noqa: A001
    src = x.a
    if out is None:
        out = Tensor(np.zeros(src.shape[1:], src.dtype), x.device)
    dst = out.a

    def fn():
        np.sum(src, axis=dim, out=dst, dtype=dst.dtype)

    current_stream().work(fn, dur=gpu_time(0.05), tag="sum")
    return out


# ----------------------------------------------------------------------------- misc torch API
_grad = threading.local()


def is_grad_enabled():
    return False


def is_inference_mode_enabled():
    return True


@contextlib.contextmanager
def _noop_ctx(*a, **k):
    yield


def inference_mode(mode=True):
    return _noop_ctx()


def set_grad_enabled(mode):
    return _noop_ctx()


class no_grad:
    def __call__(self, fn):
        return fn

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Compiler:
    @staticmethod
    def is_compiling():
        return False


compiler = _Compiler()


# ----------------------------------------------------------------------------- distributed (CPU group)
class _Dist(types.SimpleNamespace):
    pass


_dist_counter = itertools.count()
_BARRIER = None  # multiprocessing.Barrier set by the harness


def _all_gather_object(out, obj, group=None):
    import pickle

    n = next(_dist_counter)
    rd, rank, world = _CFG["rundir"], _CFG["rank"], _CFG["world"]
    path = os.path.join(rd, f"ago-{n}-{rank}.pkl")
    with open(path + ".tmp", "wb") as f:
        pickle.dump(obj, f)
    os.replace(path + ".tmp", path)
    _BARRIER.wait()
    for r in range(world):
        with open(os.path.join(rd, f"ago-{n}-{r}.pkl"), "rb") as f:
            out[r] = pickle.load(f)
    _BARRIER.wait()


def _barrier(group=None):
    _BARRIER.wait()


distributed = _Dist(all_gather_object=_all_gather_object, barrier=_barrier)


# ----------------------------------------------------------------------------- NCCL-like rendezvous
_nccl_table = None
_nccl_seq = itertools.count(1)


def nccl_rendezvous(stream, tag="nccl"):
    """A collective as the GPU sees it: the kernel on ``stream`` cannot finish before every
    rank's matching kernel (same sequence number) has started."""
    global _nccl_table
    if _nccl_table is None:
        _nccl_table = np.memmap(os.path.join(_CFG["rundir"], "nccl.bin"), dtype=np.int64, mode="r+",
                                shape=(_CFG["world"],))
    n = next(_nccl_seq)
    rank = _CFG["rank"]
    table = _nccl_table

    def fn():
        table[rank] = max(int(table[rank]), n)
        while (table < n).any():
            time.sleep(0.0002)

    stream.work(fn, dur=gpu_time(0.05), tag=f"{tag}#{n}")


def describe_streams():
    return [s.describe() for s in _streams]
