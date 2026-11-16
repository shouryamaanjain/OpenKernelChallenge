"""CPU-only equivalence test: snap-V7's layernorm_sp.py (pipelined_row_bytes 0,
the only value V7's model passes) against the trimmed module.

Both module files are imported as-is, next to stub sglang modules (runtime
context, envs, ceil_align, ForwardMode, UnquantizedLinearMethod).  eager_on_graph
is the real decorator, loaded from V7's breakable_cuda_graph.py.  A TP group of
world size 8, 4 or 2 is emulated by one thread per rank, run in lockstep: each
collective is an in-memory exchange between barriers, with NCCL's flat-buffer
semantics.  Every collective call is logged per rank (name, shapes, dtype,
strides, storage offsets) and every output is compared bit for bit, along with
its shape, stride, dtype and whether it aliases its input.

Run (CPU only):
  docker exec -e CUDA_VISIBLE_DEVICES= okc-serve nice -n 19 \
      python3 -I -B /work/serving/research/b69/trim/test_trim_equiv.py
"""

import ast
import enum
import importlib.util
import os
import queue
import random
import sys
import threading
import time
import traceback
import types
import zlib
from types import SimpleNamespace

import torch

# The loaded files live in the snap-* trees: never write __pycache__ next to them.
sys.dont_write_bytecode = True
torch.set_num_threads(1)  # one GEMM schedule: bit-reproducible CPU matmuls

ROOT = "/work/serving" if os.path.isdir("/work/serving") else "/home/ubuntu/okc-work/serving"
REL = "python/sglang/srt/layers/layernorm_sp.py"
PATHS = {
    "V7": f"{ROOT}/snap-V7/{REL}",
    "W5": f"{ROOT}/snap-W5/{REL}",
    "trim2": f"{ROOT}/research/b69/trim/layernorm_sp.trim2.py",
    "trim_b68": f"{ROOT}/research/b68/size3/layernorm_sp.trim.py",
    "trim2.W": f"{ROOT}/research/b69/trim/layernorm_sp.trim2.W.py",
}
BCG = (
    f"{ROOT}/snap-V7/python/sglang/srt/model_executor/runner_backend_utils/"
    "breakable_cuda_graph/breakable_cuda_graph.py"
)
COMMON = f"{ROOT}/snap-V7/python/sglang/srt/utils/common.py"


# ----------------------------------------------------------------------------
# Stubs for the sglang imports of layernorm_sp.py
# ----------------------------------------------------------------------------
def _module(name, **attrs):
    mod = types.ModuleType(name)
    mod.__path__ = []  # importable as a package
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


def _real_functions(path, names):
    """Exec the named top-level functions of a source file (no imports run)."""
    tree = ast.parse(open(path).read())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in body) == sorted(names), names
    ns = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
    return {n: ns[n] for n in names}


class _EnvFlag:
    def __init__(self):
        self.value = False
        self.reads = 0

    def get(self):
        self.reads += 1
        return self.value


DETERMINISTIC = _EnvFlag()
FLAGS = SimpleNamespace(sp=SimpleNamespace(enabled=True))
_tls = threading.local()


class ForwardMode(enum.Enum):
    EXTEND = 1
    DECODE = 2


class UnquantizedLinearMethod:
    def apply(self, layer, x, bias=None):
        out = x @ layer.weight.t()
        return out if bias is None else out + bias


class OtherLinearMethod:
    """Not an UnquantizedLinearMethod: keeps the participant on the plain path."""

    def apply(self, layer, x, bias=None):
        out = x @ layer.weight.t()
        return out if bias is None else out + bias


def _install_stubs():
    _module("sglang")
    _module("sglang.srt")
    _module("sglang.srt.layers")
    _module("sglang.srt.layers.quantization")
    _module(
        "sglang.srt.layers.quantization.unquant",
        UnquantizedLinearMethod=UnquantizedLinearMethod,
    )
    _module("sglang.srt.environ", envs=SimpleNamespace(
        SGLANG_ENABLE_DETERMINISTIC_INFERENCE=DETERMINISTIC
    ))
    _module(
        "sglang.srt.runtime_context",
        get_flags=lambda: FLAGS,
        get_forward=lambda: _tls.forward,
        get_parallel=lambda: _tls.parallel,
    )
    _module(
        "sglang.srt.utils",
        get_device_module=lambda: torch.cuda,
        is_hip=lambda: False,
        is_xpu=lambda: False,
    )
    _module("sglang.srt.utils.common", **_real_functions(COMMON, ["ceil_div", "ceil_align"]))
    _module("sglang.srt.model_executor")
    _module("sglang.srt.model_executor.forward_batch_info", ForwardMode=ForwardMode)
    _module("sglang.srt.model_executor.runner_backend_utils")
    pkg = _module("sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph")
    _module(
        "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.cuda_utils",
        checkCudaErrors=lambda result: result,
    )
    bcg = _load(
        "sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph."
        "breakable_cuda_graph",
        BCG,
    )
    pkg.eager_on_graph = bcg.eager_on_graph
    return bcg


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# warm_up_collectives allocates on torch.cuda.current_device(), and V7's creates
# the pipelining side stream; on a CPU-only host both are faked and logged.
class _FakeStream:
    def __init__(self, device=None, priority=0):
        _log("cuda.Stream", f"device={device}", f"priority={priority}")


torch.cuda.current_device = lambda: "cpu"
torch.cuda.Stream = _FakeStream


# ----------------------------------------------------------------------------
# Emulated TP group: one thread per rank, collectives exchange through memory
# ----------------------------------------------------------------------------
def _log(*event):
    _tls.log.append(tuple(event))


def _desc(t):
    return (tuple(t.shape), str(t.dtype), t.stride(), t.storage_offset())


class _World:
    def __init__(self, size):
        self.size = size
        self.barrier = threading.Barrier(size, timeout=300)
        self.slots = [None] * size


class FakeGroup:
    def __init__(self, world, rank):
        self.world = world
        self.world_size = world.size
        self.rank_in_group = rank
        self.device_group = SimpleNamespace(group_name="fake_tp")

    def _exchange(self, tensor):
        self.world.slots[self.rank_in_group] = tensor.detach().clone()
        self.world.barrier.wait()
        slots = list(self.world.slots)
        self.world.barrier.wait()
        return slots

    def _check(self, output, input_):
        assert output.is_contiguous() and input_.is_contiguous(), "NCCL needs dense"
        assert output.dtype == input_.dtype

    def all_gather_into_tensor(self, output, input_):
        _log("all_gather_into_tensor", _desc(output), _desc(input_))
        self._check(output, input_)
        assert output.numel() == input_.numel() * self.world_size
        slots = self._exchange(input_)
        output.view(-1).copy_(torch.cat([s.reshape(-1) for s in slots]))

    def reduce_scatter_tensor(self, output, input_):
        _log("reduce_scatter_tensor", _desc(output), _desc(input_))
        self._check(output, input_)
        assert input_.numel() == output.numel() * self.world_size
        slots = self._exchange(input_)
        n, r = output.numel(), self.rank_in_group
        acc = slots[0].reshape(-1)[r * n : (r + 1) * n].clone()
        for s in slots[1:]:
            acc += s.reshape(-1)[r * n : (r + 1) * n]
        output.view(-1).copy_(acc)

    def all_to_all_single(self, output, input_):
        _log("all_to_all_single", _desc(output), _desc(input_))
        self._check(output, input_)
        assert output.numel() == input_.numel()
        assert input_.numel() % self.world_size == 0
        slots = self._exchange(input_)
        n, r = input_.numel() // self.world_size, self.rank_in_group
        output.view(-1).copy_(torch.cat([s.reshape(-1)[r * n : (r + 1) * n] for s in slots]))


class FakeForward:
    def __init__(self):
        self.sp_active = True

    def set(self, name, value):
        _log("forward.set", name, value)
        setattr(self, name, value)


class FakeCapture:
    """What eager_on_graph's wrapper touches on a BreakableCUDAGraphCapture."""

    def __init__(self):
        self._barrier_fn = None
        self.cuda_graph = SimpleNamespace(_break_fns=[])

    def _end_current_segment(self):
        _log("segment_end")

    def _begin_new_segment(self):
        _log("segment_begin")


class RankPool:
    """Persistent rank threads; run(fn) calls fn(rank) on every rank in lockstep."""

    def __init__(self, size):
        self.size = size
        self.inbox = [queue.Queue() for _ in range(size)]
        self.outbox = queue.Queue()
        for rank in range(size):
            threading.Thread(target=self._serve, args=(rank,), daemon=True).start()

    def _serve(self, rank):
        while True:
            fn, world, capture = self.inbox[rank].get()
            _tls.parallel = SimpleNamespace(tp_group=FakeGroup(world, rank))
            _tls.forward = FakeForward()
            _tls.log = []
            try:
                if capture:
                    cap = FakeCapture()
                    token = BCG_MOD._current_capture_var.set(cap)
                    try:
                        result = fn(rank)
                    finally:
                        BCG_MOD._current_capture_var.reset(token)
                    _log("replay", len(cap.cuda_graph._break_fns))
                    for replay in cap.cuda_graph._break_fns:
                        replay()
                else:
                    result = fn(rank)
                self.outbox.put((rank, True, result, _tls.log))
            except BaseException:
                world.barrier.abort()
                self.outbox.put((rank, False, traceback.format_exc(), _tls.log))

    def run(self, fn, capture=False):
        world = _World(self.size)
        for rank in range(self.size):
            self.inbox[rank].put((fn, world, capture))
        out = [None] * self.size
        for _ in range(self.size):
            rank, ok, result, log = self.outbox.get()
            out[rank] = (ok, result, log)
        failures = [r for r in out if not r[0]]
        if failures:
            # Report the root failure, not the BrokenBarrierErrors it caused.
            root = [f for f in failures if "BrokenBarrierError" not in f[1]] or failures
            raise RuntimeError(root[0][1])
        return [r[1] for r in out], [r[2] for r in out]


# ----------------------------------------------------------------------------
# Comparison
# ----------------------------------------------------------------------------
_INT_VIEW = {
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float32: torch.int32,
    torch.int32: torch.int32,
}


SIZE1_STRIDE_DIFFS = {}


def _layout_stride(t):
    # torch ignores the stride of a size-1 dim (is_contiguous, indexing).
    return tuple(None if n == 1 else s for s, n in zip(t.stride(), t.shape))


def same(a, b, path="out"):
    """Raise on the first difference: type, shape, dtype, stride, contiguity, bits.

    Strides of size-1 dims may differ (no element is ever addressed through
    them); each such case is counted in SIZE1_STRIDE_DIFFS and reported."""
    if torch.is_tensor(a) or torch.is_tensor(b):
        assert torch.is_tensor(a) and torch.is_tensor(b), f"{path}: tensor vs non-tensor"
        assert a.shape == b.shape, f"{path}: shape {tuple(a.shape)} vs {tuple(b.shape)}"
        assert a.dtype == b.dtype, f"{path}: dtype {a.dtype} vs {b.dtype}"
        assert _layout_stride(a) == _layout_stride(b), (
            f"{path}: stride {a.stride()} vs {b.stride()}"
        )
        assert a.is_contiguous() == b.is_contiguous(), f"{path}: contiguity"
        if a.stride() != b.stride():
            key = path.split(".", 1)[-1]
            n, example = SIZE1_STRIDE_DIFFS.get(key, (0, None))
            SIZE1_STRIDE_DIFFS[key] = (
                n + 1,
                example or f"shape {tuple(a.shape)}: ref {a.stride()} vs cand {b.stride()}",
            )
        view = _INT_VIEW[a.dtype]
        assert torch.equal(a.contiguous().view(view), b.contiguous().view(view)), (
            f"{path}: values differ"
        )
        return 1
    if isinstance(a, (tuple, list)):
        assert isinstance(b, (tuple, list)) and len(a) == len(b), f"{path}: len"
        return sum(same(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b)))
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), f"{path}: keys"
        return sum(same(a[k], b[k], f"{path}.{k}") for k in a)
    assert a == b, f"{path}: {a!r} vs {b!r}"
    return 0


def aliases(out, src):
    return out.untyped_storage().data_ptr() == src.untyped_storage().data_ptr()


def collectives(log):
    return [e for e in log if e[0] in ("all_gather_into_tensor", "reduce_scatter_tensor", "all_to_all_single")]


# ----------------------------------------------------------------------------
# Scenarios
# ----------------------------------------------------------------------------
H, N_COL = 8, 12


class FakeLinear:
    def __init__(self, weight, tp_group, quant_method):
        self.weight = weight
        self.bias = None
        self.tp_group = tp_group
        self.quant_method = quant_method


def make_data(num_tokens, world, dtype, seed):
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=g).to(dtype)

    padded = -(-num_tokens // world) * world
    rows = padded // world
    return dict(
        x_full=rnd(num_tokens, H),
        wide=rnd(num_tokens, H + 3),
        shard=[rnd(rows, H) for _ in range(world)],
        shard_wide=[rnd(rows, H + 5) for _ in range(world)],
        routes=[
            torch.randint(-(2**31), 2**31 - 1, (rows, 6), generator=g, dtype=torch.int32)
            for _ in range(world)
        ],
        partial=[rnd(padded, H) for _ in range(world)],
        w_col=[rnd(N_COL, H) for _ in range(world)],
        w_row=[rnd(H, N_COL) for _ in range(world)],
        attn=[rnd(num_tokens, N_COL) for _ in range(world)],
        full_weight=rnd(H, world * N_COL),
        ids=torch.zeros(num_tokens, dtype=torch.int64),
    )


def clone_data(d):
    return {
        k: [t.clone() for t in v] if isinstance(v, list) else v.clone() for k, v in d.items()
    }


def scenario(mod, rank, num_tokens, d, quant):
    """Every V7-reachable non-fused entry point, chained as the model chains them."""
    tp_group = _tls.parallel.tp_group
    res = {}
    shard = mod.sp_entry_scatter(d["x_full"])
    res["entry"] = shard
    res["entry_aliases_input"] = aliases(shard, d["x_full"])
    res["entry_noncontig"] = mod.sp_entry_scatter(d["wide"][:, :H])
    res["sp_num_tokens"] = mod.sp_num_tokens()
    res["exit"] = mod.sp_exit_gather(d["shard"][rank], num_tokens=num_tokens)
    res["exit_noncontig"] = mod.sp_exit_gather(
        d["shard_wide"][rank][:, :H], num_tokens=num_tokens
    )
    res["gather_shards"] = mod.sp_gather_shards(d["shard"][rank])
    res["gather_shards_aliases_input"] = aliases(res["gather_shards"], d["shard"][rank])
    res["gather_shards_int32"] = mod.sp_gather_shards(d["routes"][rank])
    res["reduce_scatter"] = mod.sp_reduce_scatter(d["partial"][rank])
    res["reduce_scatter_shards"] = mod.sp_reduce_scatter_shards(d["partial"][rank])
    col = FakeLinear(d["w_col"][rank], tp_group, quant)
    row = FakeLinear(d["w_row"][rank], tp_group, quant)
    mod.set_sp_num_tokens(num_tokens)
    res["col"] = mod.column_parallel_g_matmul(col, shard, None)
    res["row"] = mod.row_parallel_gbar_matmul(row, d["attn"][rank], None)
    res["row_of_col"] = mod.row_parallel_gbar_matmul(row, res["col"], None)
    res["exit_row"] = mod.sp_exit_gather(res["row_of_col"], num_tokens=num_tokens)
    for name, kwargs in {
        "meg_extend": dict(hidden_states_before_norm=shard, input_ids=d["ids"]),
        "meg_extend_nobn": dict(hidden_states_before_norm=None, input_ids=d["ids"]),
        "meg_noids": dict(hidden_states_before_norm=shard, input_ids=None),
    }.items():
        res[name] = mod.maybe_exit_gather(
            hidden_states=res["row_of_col"], forward_mode=ForwardMode.EXTEND, **kwargs
        )
    res["meg_decode"] = mod.maybe_exit_gather(
        hidden_states=res["row_of_col"],
        hidden_states_before_norm=shard,
        input_ids=d["ids"],
        forward_mode=ForwardMode.DECODE,
    )
    return res


def scenario_w(mod, rank, num_tokens, d):
    x = d["attn"][rank]
    return {"a2a": mod.sp_all_to_all_matmul(x, d["full_weight"])}


CONFIGS = {
    # V7's non-Marlin (CUTLASS) Muse path and Qwen3: configure_sp is not called.
    "default": None,
    # V7's Marlin path (the judged one): eager collectives, no fused GEMMs.
    "marlin": dict(min_tokens=0, fused_collectives=False, eager_collectives=True),
    "marlin_min": dict(min_tokens=97, fused_collectives=False, eager_collectives=True),
    "plain": dict(min_tokens=0, fused_collectives=False, eager_collectives=False),
}


def configure(mod, cfg):
    if cfg is None:
        mod._sp_config = mod._SPModelConfig()
    else:
        mod.configure_sp(**cfg)


class Tally:
    def __init__(self):
        self.cases = 0
        self.tensors = 0
        self.collectives = 0
        self.events = 0


def compare_case(pools, ref, cand, world, num_tokens, dtype, cfg_name, capture, tally, w_line=False):
    seed = zlib.crc32(repr((world, num_tokens, str(dtype), cfg_name)).encode())
    data = make_data(num_tokens, world, dtype, seed)
    outs, logs = {}, {}
    for mod in (ref, cand):
        configure(mod, CONFIGS[cfg_name])
        d = clone_data(data)
        quant = OtherLinearMethod() if cfg_name == "default" else UnquantizedLinearMethod()
        if w_line:
            fn = lambda rank, mod=mod, d=d: scenario_w(mod, rank, num_tokens, d)  # noqa: E731
        else:
            fn = lambda rank, mod=mod, d=d, q=quant: scenario(mod, rank, num_tokens, d, q)  # noqa: E731
        outs[mod], logs[mod] = pools[world].run(fn, capture=capture)
    where = f"world={world} M={num_tokens} {dtype} cfg={cfg_name} capture={capture}"
    try:
        tally.tensors += same(outs[ref], outs[cand])
        assert logs[ref] == logs[cand], "collective / event sequence differs"
    except AssertionError as e:
        raise AssertionError(f"{where}: {e}") from None
    tally.cases += 1
    tally.collectives += sum(len(collectives(l)) for l in logs[ref])
    tally.events += sum(len(l) for l in logs[ref])
    return logs[ref]


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def row_counts(rng):
    dense = list(range(1, 301))
    edges = []
    for base in (512, 1024, 2048, 4096, 8192, 16384):
        edges += [base - 1, base, base + 1, base + 3, base + 7, base + 31]
    edges += [12345, 19993, 19999, 20000]
    sampled = sorted(rng.sample(range(301, 20001), 40))
    return dense, sorted(set(edges + sampled))


def main():
    t0 = time.time()
    global BCG_MOD
    BCG_MOD = _install_stubs()
    mods = {k: _load(f"layernorm_sp__{k.replace('.', '_')}", p) for k, p in PATHS.items()}
    v7, t2, tb, w5, t2w = (mods[k] for k in ("V7", "trim2", "trim_b68", "W5", "trim2.W"))
    print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
    for k, p in PATHS.items():
        print(f"  {k:9s} {p}")
    print(f"  eager_on_graph: real, from {BCG}")
    failures = []

    def check(name, fn):
        t = time.time()
        try:
            msg = fn()
            print(f"[PASS] {name}: {msg} ({time.time() - t:.1f}s)")
        except Exception:
            failures.append(name)
            print(f"[FAIL] {name}\n{traceback.format_exc()}")

    rng = random.Random(20261116)
    dense, sparse = row_counts(rng)
    pools = {w: RankPool(w) for w in (8, 4, 2)}

    # 0. Premise: V7's layout helpers are the identity at pipelined_row_bytes 0.
    def premise():
        n = 0
        for det in (False, True):
            DETERMINISTIC.value = det
            for cfg in CONFIGS.values():
                configure(v7, cfg)
                assert v7._sp_config.pipelined_row_bytes == 0
                assert v7._pipelined_row_bytes() == 0
                for world in (1, 2, 4, 8):
                    assert v7._padding_multiple(world) == world
                for padded in range(0, 20009):
                    assert v7._sp_parts(padded) == 1
                    n += 1
        DETERMINISTIC.value = False
        return f"_sp_parts == 1 for {n} (padded, config, env) points; _padding_multiple(tp) == tp"

    check("premise: V7 helpers at pipelined_row_bytes 0", premise)

    # 1. configure_sp / runs_sp / sp_fused_matmul_eligible: identical decisions.
    def config_and_predicates():
        import msgspec

        n = 0
        for cfg in CONFIGS.values():
            for mod in (v7, t2):
                configure(mod, cfg)
            a = msgspec.structs.asdict(v7._sp_config)
            assert a.pop("pipelined_row_bytes") == 0
            assert a == msgspec.structs.asdict(t2._sp_config), (a, t2._sp_config)
            for enabled in (True, False):
                FLAGS.sp.enabled = enabled
                for mode in ForwardMode:
                    for nt in (None, 0, 1, 96, 97, 98, 4096):
                        assert v7.runs_sp(mode, nt) == t2.runs_sp(mode, nt)
                        assert v7.runs_sp(mode, num_tokens=nt) == t2.runs_sp(
                            mode, num_tokens=nt
                        )
                        n += 2
            FLAGS.sp.enabled = True

        class Probe:
            """Linear stand-in that logs attribute reads (evaluation order)."""

            def __init__(self, reads, **attrs):
                object.__setattr__(self, "_reads", reads)
                object.__setattr__(self, "_attrs", attrs)

            def __getattr__(self, name):
                self._reads.append(name)
                if name in self._attrs:
                    return self._attrs[name]
                raise AttributeError(name)

        saved = (v7._HAS_TORCH_SYMM_MEM_FUSED, t2._HAS_TORCH_SYMM_MEM_FUSED)
        for has in (False, True):
            v7._HAS_TORCH_SYMM_MEM_FUSED = t2._HAS_TORCH_SYMM_MEM_FUSED = has
            for fused in (True, False):
                for mod in (v7, t2):
                    mod.configure_sp(min_tokens=0, fused_collectives=fused)
                for cutlass in ("absent", False, True):
                    for bias in (None, torch.zeros(1)):
                        for quant in (UnquantizedLinearMethod(), OtherLinearMethod()):
                            for dt in (torch.bfloat16, torch.float16, torch.float32):
                                got = []
                                for mod in (v7, t2):
                                    reads = []
                                    attrs = dict(
                                        bias=bias, quant_method=quant, weight=torch.zeros(1, dtype=dt)
                                    )
                                    if cutlass != "absent":
                                        attrs["_sp_use_cutlass"] = cutlass
                                    ok = mod.sp_fused_matmul_eligible(Probe(reads, **attrs))
                                    got.append((ok, reads))
                                assert got[0] == got[1], got
                                n += 1
        v7._HAS_TORCH_SYMM_MEM_FUSED, t2._HAS_TORCH_SYMM_MEM_FUSED = saved
        try:
            t2.configure_sp(min_tokens=0, fused_collectives=True, pipelined_row_bytes=0)
            raise AssertionError("trimmed configure_sp accepted pipelined_row_bytes")
        except TypeError:
            pass
        return f"{n} decisions identical (incl. attribute-read order of sp_fused_matmul_eligible)"

    check("configure_sp / runs_sp / sp_fused_matmul_eligible", config_and_predicates)

    # 2. sp_entry_scatter is rank-local: dense sweep of every row count 1..20000.
    def entry_dense():
        n = 0
        stride_cases = set()
        for world in (8, 4, 2):
            for num_tokens in range(1, 20001):
                x = torch.randn(num_tokens, 2) if num_tokens % 97 else torch.randn(num_tokens, 2).to(torch.bfloat16)
                x_nc = torch.randn(num_tokens, 3)[:, :2]  # non-contiguous rows
                for rank in range(world):
                    _tls.parallel = SimpleNamespace(tp_group=SimpleNamespace(world_size=world, rank_in_group=rank))
                    for inp in (x, x_nc):
                        a = v7.sp_entry_scatter(inp)
                        a_alias = aliases(a, inp)
                        b = t2.sp_entry_scatter(inp)
                        same((a, a_alias, v7.sp_num_tokens()), (b, aliases(b, inp), t2.sp_num_tokens()))
                        if a.stride() != b.stride():
                            stride_cases.add((world, num_tokens, inp.is_contiguous()))
                        n += 1
        return (
            f"{n} (world, M, rank, contiguous?) shards identical, M = 1..20000, world 8/4/2; "
            f"size-1-dim stride differs only at (world, M, input contiguous) = {sorted(stride_cases)}"
        )

    check("sp_entry_scatter dense 1..20000", entry_dense)

    # 3. Every entry point on the emulated TP group, eager and capture+replay.
    def full_suite(ref, cand, label, counts_dense, counts_sparse, configs, dtypes, captures):
        def run():
            try:
                return body()
            finally:
                DETERMINISTIC.value = False

        def body():
            tally = Tally()
            sample_log = None
            SIZE1_STRIDE_DIFFS.clear()
            for world in (8, 4, 2):
                counts = counts_dense + counts_sparse
                if world != 8:
                    counts = counts_dense[:136] + counts_sparse
                for cfg_name in configs:
                    for dtype in dtypes:
                        for capture in captures:
                            # The capture path matters only where eager collectives break the graph
                            # or where plain ones get captured; run it on a subset of the rows.
                            rows = counts if not capture else [m for m in counts if m <= 70 or m in counts_sparse[::3]]
                            for num_tokens in rows:
                                DETERMINISTIC.value = num_tokens % 2 == 0
                                log = compare_case(
                                    pools, ref, cand, world, num_tokens, dtype, cfg_name, capture, tally
                                )
                                if (
                                    label == "V7 vs trim2"
                                    and (world, num_tokens, cfg_name, capture, dtype)
                                    == (8, 37, "marlin", True, torch.bfloat16)
                                ):
                                    sample_log = log[0]
            for key, (n, example) in sorted(SIZE1_STRIDE_DIFFS.items()):
                print(f"    size-1-dim stride differs ({label}): {key} x{n}, e.g. {example}")
            if sample_log is not None:
                print(f"    sample rank-0 event log ({label}, world 8, M=37, marlin, capture+replay):")
                for e in sample_log:
                    print(f"      {e}")
            return (
                f"{tally.cases} cases, {tally.tensors} tensors bit-identical, "
                f"{tally.collectives} collective calls + {tally.events - tally.collectives} other events "
                f"in identical order"
            )

        return run

    check(
        "V7 vs trim2: all non-fused entry points, world 8/4/2",
        full_suite(
            v7, t2, "V7 vs trim2", dense, sparse, list(CONFIGS), (torch.bfloat16, torch.float32), (False, True)
        ),
    )
    check(
        "V7 vs trim(b68) (your original file): same suite, reduced rows",
        full_suite(
            v7, tb, "V7 vs trim(b68)", dense[:64], sparse[::4], ["default", "marlin"], (torch.bfloat16,), (False, True)
        ),
    )

    # 4. warm_up_collectives: call sequence only.
    def warm_up():
        lines = []
        for world in (8, 4, 2):
            for cfg_name in CONFIGS:
                got = {}
                for mod in (v7, t2):
                    configure(mod, CONFIGS[cfg_name])
                    mod_logs = []
                    for _ in range(2):  # second call: V7's stream is cached
                        _, logs = pools[world].run(lambda rank, mod=mod: mod.warm_up_collectives())
                        mod_logs.append(logs)
                    got[mod] = mod_logs
                for call in range(2):
                    for rank in range(world):
                        a, b = got[v7][call][rank], got[t2][call][rank]
                        assert collectives(a) == collectives(b), (world, cfg_name, a, b)
                        extra = [e for e in a if e not in b]
                        assert [e for e in b if e not in a] == []
                        if extra:
                            assert extra[0][0] == "cuda.Stream" and len(extra) == 1, extra
                            lines.append((world, cfg_name, call, rank))
                if world == 8:
                    print(f"    world 8 cfg={cfg_name}: rank-0 V7 {got[v7][0][0]}")
                    print(f"    world 8 cfg={cfg_name}: rank-0 trim2 {got[t2][0][0]}")
        # world 1: early return in both
        pool1 = RankPool(1)
        for mod in (v7, t2):
            configure(mod, CONFIGS["marlin"])
            _, logs = pool1.run(lambda rank, mod=mod: mod.warm_up_collectives())
            assert logs == [[]], logs
        firsts = sorted({(w, c) for w, c, call, _ in lines if call == 0})
        assert all(call == 0 for _, _, call, _ in lines), "V7 made a stream twice"
        return (
            "identical collective sequences; V7's only extra event is one side-stream "
            f"creation per process on the first call, where eager is on: {firsts}"
        )

    check("warm_up_collectives (call sequence)", warm_up)

    # 5. W line: W5's sp_all_to_all_matmul vs trim2.W's (one part, tp padding).
    def w_line():
        tally = Tally()
        for world in (8, 4, 2):
            for dtype in (torch.bfloat16, torch.float32):
                for capture in (False, True):
                    rows = (dense[:120] if world == 8 else dense[:40]) + sparse[::2]
                    for num_tokens in rows:
                        compare_case(pools, w5, t2w, world, num_tokens, dtype, "marlin", capture, tally, w_line=True)
        return f"{tally.cases} cases, {tally.tensors} tensors bit-identical, {tally.collectives} all_to_all_single calls in identical order"

    check("W line: W5 vs trim2.W sp_all_to_all_matmul", w_line)
    check(
        "W line: W5 vs trim2.W, the V7 suite",
        full_suite(w5, t2w, "W5 vs trim2.W", dense[:48], sparse[::4], ["default", "marlin"], (torch.bfloat16,), (False, True)),
    )

    # 6. Negative controls: the harness must see a pipelined layout, and out-of-contract
    #    inputs are reported (they never occur in V7: SP needs tp > 1, and every
    #    reduce-scatter input has a multiple of tp rows).
    def negative_controls():
        notes = []
        tally = Tally()
        DETERMINISTIC.value = True  # V7's guard: no sub-blocks in deterministic mode
        v7.configure_sp(
            min_tokens=0, fused_collectives=False, eager_collectives=True, pipelined_row_bytes=1 << 40
        )
        guarded = (v7._sp_parts(64), v7._padding_multiple(8))
        assert guarded == (1, 8), guarded
        notes.append(f"pipelined V7 under SGLANG_ENABLE_DETERMINISTIC_INFERENCE: (parts, multiple) = {guarded}")
        DETERMINISTIC.value = False
        v7.configure_sp(
            min_tokens=0, fused_collectives=False, eager_collectives=True, pipelined_row_bytes=1 << 40
        )
        saved = v7._SPModelConfig
        v7._SPModelConfig = lambda **_: v7._sp_config  # keep the pipelined config across configure()
        layout = (v7._sp_parts(64), v7._padding_multiple(8))
        assert layout == (4, 32), layout
        try:
            compare_case(pools, v7, t2, 8, 37, torch.float32, "marlin", False, tally)
            raise LookupError("harness did not see V7's pipelined layout")
        except (AssertionError, RuntimeError) as e:
            first = str(e).strip().splitlines()[0] if str(e).strip() else repr(e)
            notes.append(f"pipelined V7 (parts=4) flagged as different: {first[:120]}")
        finally:
            v7._SPModelConfig = saved
            configure(v7, None)
        # M = 0: V7's reshape(parts, tp, -1, h) on zero rows.
        x0 = torch.empty(0, 4)
        for world in (8, 4, 2):
            for rank in range(world):
                _tls.parallel = SimpleNamespace(
                    tp_group=SimpleNamespace(world_size=world, rank_in_group=rank)
                )
                same(v7.sp_entry_scatter(x0), t2.sp_entry_scatter(x0))
        notes.append(
            f"M=0 sp_entry_scatter (torch {torch.__version__}): V7 and trim2 both return "
            f"shape {tuple(t2.sp_entry_scatter(x0).shape)}, identical at world 8/4/2"
        )
        # tp = 1: V7's sp_gather_shards still issues a 1-rank all-gather (fresh copy),
        # trim2's returns the input (a view) with no collective.
        pool1 = RankPool(1)
        x = torch.randn(5, 3)
        (a,), (la,) = pool1.run(lambda rank: v7.sp_gather_shards(x))
        (b,), (lb,) = pool1.run(lambda rank: t2.sp_gather_shards(x))
        assert torch.equal(a, b)
        notes.append(
            f"tp=1 sp_gather_shards: equal values; V7 log {collectives(la)} aliases={aliases(a, x)}; "
            f"trim2 log {collectives(lb)} aliases={aliases(b, x)}"
        )
        # Reduce-scatter input rows not a multiple of tp: V7 drops the tail rows, trim2
        # hands NCCL the whole tensor (an error on a real group, an assert here).
        partial = [torch.randn(8 * 3 + 5, 4) for _ in range(8)]
        (ok_v7,) = [pools[8].run(lambda rank: v7.sp_reduce_scatter(partial[rank]).shape)[0][0]]
        try:
            pools[8].run(lambda rank: t2.sp_reduce_scatter(partial[rank]))
            t2_res = "returns"
        except RuntimeError:
            t2_res = "fails (input numel != output numel * tp)"
        notes.append(f"29-row partial at tp 8: V7 silently reduces rows 0..23 -> {tuple(ok_v7)}; trim2 {t2_res}")
        for n in notes:
            print(f"    {n}")
        return "harness detects a layout change; out-of-contract differences listed above"

    check("negative controls and out-of-contract inputs", negative_controls)

    print(f"\nenv reads by V7's _pipelined_row_bytes during the run: {DETERMINISTIC.reads}")
    print(f"total time {time.time() - t0:.0f}s")
    if failures:
        print(f"RESULT: FAIL ({len(failures)}): {failures}")
        sys.exit(1)
    print("RESULT: PASS")


if __name__ == "__main__":
    main()
