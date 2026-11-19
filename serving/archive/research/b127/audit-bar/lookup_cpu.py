"""Evaluate the lookup Triton bodies on CPU. Also reject host calls in JIT bodies."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class Pointer:
    def __init__(self, array, index=0):
        self.array = array
        self.index = index

    def __add__(self, offset):
        return Pointer(self.array, self.index + offset)


def pointer(array):
    flat = np.asarray(array).reshape(-1)
    assert np.shares_memory(flat, array)
    return Pointer(flat)


class Tensor(np.ndarray):
    """Give the production launch wrapper PyTorch's stride API on NumPy storage."""

    def stride(self, dim=None):
        strides = tuple(s // self.itemsize for s in self.strides)
        return strides if dim is None else strides[dim]

    def as_pointer(self):
        root = self
        while isinstance(root.base, np.ndarray):
            root = root.base
        offset = (self.ctypes.data - root.ctypes.data) // self.itemsize
        return pointer(root) + offset


class Launch:
    def __init__(self, kernels, name):
        self.kernels = kernels
        self.name = name

    def __getitem__(self, grid):
        def run(*args):
            self.kernels.launches.append(self.name)
            fn = getattr(self.kernels, self.name)
            args = [
                arg.as_pointer() if isinstance(arg, Tensor) else arg for arg in args
            ]
            for program in np.ndindex(grid):
                self.kernels.program = program
                fn(*args)

        return run


def address(ptr, mask):
    index, mask = np.broadcast_arrays(ptr.index, mask)
    assert np.all((index[mask] >= 0) & (index[mask] < len(ptr.array)))
    return index, mask


def load(ptr, mask=True, other=0):
    index, mask = address(ptr, mask)
    return np.asarray(np.where(mask, ptr.array[np.where(mask, index, 0)], other))


def store(ptr, value, mask=True):
    index, mask = address(ptr, mask)
    ptr.array[index[mask]] = np.broadcast_to(value, index.shape)[mask]


class Calls(ast.NodeTransformer):
    def visit_Call(self, node):
        fn = node.func
        if isinstance(fn, ast.Name):
            assert fn.id in ("_walk_confidence", "_chain", "_tdiv"), ast.unparse(node)
            return self.generic_visit(node)
        assert isinstance(fn, ast.Attribute), ast.unparse(node)
        if fn.attr == "to":
            fn.attr = "astype"
        else:
            assert isinstance(fn.value, ast.Name) and fn.value.id == "tl", ast.unparse(
                node
            )
        return self.generic_visit(node)

    def visit_BinOp(self, node):
        # Triton's integer // truncates toward zero (arith.divsi), unlike Python's floor.
        node = self.generic_visit(node)
        if isinstance(node.op, ast.FloorDiv):
            return ast.copy_location(
                ast.Call(func=ast.Name(id="_tdiv", ctx=ast.Load()), args=[node.left, node.right], keywords=[]), node)
        return node


def _tdiv(a, b):
    a = np.asarray(a)
    if np.issubdtype(a.dtype, np.integer) and isinstance(b, (int, np.integer)):
        q = np.abs(a) // abs(b)
        return np.where((a < 0) != (b < 0), -q, q)
    return a // b


class Kernels:
    def __init__(self, path=None):
        path = path or (
            Path(__file__).resolve().parents[1]
            / "python/sglang/kernels/ops/speculative/dflash.py"
        )
        language = SimpleNamespace(
            program_id=lambda axis: self.program[axis],
            load=load,
            store=store,
            atomic_max=lambda ptr, key, sem: store(ptr, np.maximum(load(ptr), key)),
            arange=np.arange,
            min=np.min,
            max=np.max,
            maximum=np.maximum,
            where=np.where,
            static_range=range,
            full=np.full,
            float32=np.float32,
            float64=np.float64,
            sum=np.sum,
            exp=np.exp,
            div_rn=lambda x, y: np.divide(x, y, dtype=np.float32),
            int32=np.int32,
            constexpr=int,
            debug_barrier=lambda: None,
        )
        names = {
            "_chain",
            "_walk_confidence",
            "_lookup_tile",
            "_apply_lookup",
            "store_lookup",
        }
        env = {"tl": language, "_tdiv": _tdiv}
        self.language = language
        self.launches = []
        wrapper = {
            "_lookup_tile": Launch(self, "_lookup_tile"),
            "_apply_lookup": Launch(self, "_apply_lookup"),
            "triton": SimpleNamespace(
                cdiv=lambda a, b: (a + b - 1) // b,
                next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
            ),
            "torch": SimpleNamespace(full_like=np.full_like),
        }
        for body in ast.parse(path.read_text()).body:
            if isinstance(body, ast.FunctionDef) and body.name in names:
                assert [ast.unparse(d) for d in body.decorator_list] == ["triton.jit"]
                body.decorator_list = []
                module = ast.fix_missing_locations(ast.Module(body=[Calls().visit(body)], type_ignores=[]))
                exec(compile(module, str(path), "exec"), env)
                setattr(self, body.name, env[body.name])
            elif isinstance(body, ast.Assign) and isinstance(body.value, ast.Constant):
                if isinstance(body.targets[0], ast.Name):
                    wrapper[body.targets[0].id] = body.value.value
            elif isinstance(body, ast.FunctionDef) and body.name == "substitute_lookup":
                module = ast.Module(body=[body], type_ignores=[])
                exec(compile(module, str(path), "exec"), wrapper)
                self.substitute_lookup = wrapper[body.name]


def compare(kernels, streams, width, threshold, history_arrays, expected, rng):
    pool, rows, positions, walk = history_arrays(streams, width)
    ring, slots, anchors = pointer(pool), pointer(rows), pointer(positions)
    best = np.full(len(pool), -1, dtype=np.int32)
    keyptr = pointer(best)
    bs, columns = walk.shape
    tile = 128
    tiles = (width + tile - 1) // tile
    for tag in (0, 1, 2):
        tags = np.ones(bs, dtype=np.uint8)
        tags[-1] = 0
        tags[bs // 2] = tag
        keys, wanted = expected(streams, width, rows, walk, tags, threshold)
        for item in rng.permutation(bs * tiles):
            kernels.program = divmod(int(item), tiles)
            kernels._lookup_tile(
                ring, slots, anchors, keyptr, positions.shape[1], width, tile
            )
        np.testing.assert_array_equal(best, keys)
        actual = walk.copy()
        output = pointer(actual)
        for b in rng.permutation(bs):
            kernels.program = [int(b)]
            kernels._apply_lookup(
                ring,
                slots,
                anchors,
                keyptr,
                output,
                pointer(tags),
                positions.shape[1],
                width,
                columns,
                threshold,
                bs,
                1 << (bs - 1).bit_length(),
                1 << (columns - 1).bit_length(),
                None,
                (0, 0, 0, 0),
                1,
                3,
                1.0,
                5,
                (0.0,) * 3,
            )
        np.testing.assert_array_equal(actual, wanted)
        np.testing.assert_array_equal(best, np.full_like(best, -1))
