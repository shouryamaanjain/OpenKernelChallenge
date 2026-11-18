"""Rig-only runtime shims, loaded by every Python process when rig/shim is on PYTHONPATH.

Nothing here touches the SGLang source tree; each shim is opt-in through an env var:

  RIG_SHARED_GPU=1   run several TP ranks on one physical GPU (--gpu-id-step 0):
                     - relax the gpu_id_step >= 1 assert in validation_hook to >= 0
                       (source rewrite at import; fails loudly if the line moved)
                     - give each rank process its own NCCL_HOSTID so NCCL does not
                       abort with "Duplicate GPU detected" (ranks then talk over NCCL's
                       network transport instead of P2P/SHM)
                     - SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
  RIG_SHARE_EXPERTS=1  after dummy load, alias layers 1..N-1 expert tensors onto the first
                     layer of the same expert class (one physical copy, same shapes/kernels)
  RIG_FORCE_CUSTOM_AR=1  make stock's NVLink/P2P probes pass (custom all-reduce between
                     ranks on one GPU). Tried: V2 fails symmetric-memory rendezvous, V1 hangs.
  RIG_STOCK_EXT_DIR=<image python dir>  serve the image's prebuilt Rust extensions to a
                     git checkout run from PYTHONPATH (the checkout has no .so files)
  RIG_MEMREPORT=1    log GPU bytes per submodule after dummy load, and torch/NVML memory
                     around CUDA graph capture
  RIG_DUMP_HIDDEN=<dir>  rank 0 saves, for every prefill forward of at least RIG_DUMP_HIDDEN_MIN
                     (default 256) rows, the final hidden states of all rows (after the
                     sequence-parallel exit gather, if any) and the packed DFlash aux hidden
                     states as <dir>/hs-<n>.pt / aux-<n>.pt (compare with tests/hidden_diff.py)
  RIG_DUMP_VERIFY=<rows>  with RIG_DUMP_HIDDEN: rank 0 keeps the packed aux hidden states (one slice per tapped layer)
                     of every DFlash verify forward (captured graphs included) in a GPU ring of <rows> rows and saves
                     it as <dir>/verify.pt at each later prefill forward (compare with tests/verify_ring_diff.py)
  RIG_SP_MIN_TOKENS=<n>  rig-only: lower the row count from which Muse runs sequence-parallel
                     prefill with rank-local experts (4096 in the tree), so that 8 ranks sharing
                     one card can exercise the path with prompts that fit their memory
  RIG_SP_ORDERED_EXPERTS=1  rig-only, trees with the block-cyclic SP layout: the expert gathers and the expert
                     reduce-scatter use token order (sub-collectives) instead of shard order; hidden states
                     must then be bit-identical to a tree with the contiguous layout
  RIG_LOG_SP_PIPELINE=1  log once per rank when the pipelined SP collectives first run (trees that have them)
  RIG_LEND_MIN_ROUTES=<n> / RIG_LOG_LENDING=1  trees with per-pass expert lending: lower the smallest loan worth
                     making (512 routes in the tree) so dummy routing lends too; log how often lending ran
  RIG_LOG_REPLICAS=1 / RIG_REPLICA_BREAK=rows|table / RIG_REPLICA_BREAK_SCALE=1  trees with decode expert replicas:
                     log every fill (entries, table hash, rows on this rank); negative controls (rank 1 leaves its
                     replica rows empty / keeps an empty table; replicas run with another expert's scale)
  RIG_DUMP_EXPERT_SUMS=<dir>  after the real loader's load_weights: per rank, the row sums of every
                     router tensor and of every expert-stacked tensor of each layer (one number per
                     expert slot), as <dir>/rank<r>.pt (compare with tests/expert_sums_diff.py)
  RIG_EPLB_MIN_GAIN_PERMILLE=<n>  rig-only: the swap EPLB algorithm's gain threshold (20 in the tree);
                     0 makes it swap on any gain, so the uniform routing of dummy weights still moves experts
  RIG_DUMP_PLACEMENT=<file>  rank 0 writes {"physical_to_logical_map": ...} after every expert location
                     update (the placement an --init-expert-location launch needs to reproduce the state)
  RIG_LOG_VERIFY_ATTN=1  log the first call of the fused verify attention kernel per (requests, window, plan)
  RIG_NO_VERIFY_ATTN=1  the fused verify attention kernel reports no plan, so the stock chain runs
  RIG_TWIN=<dir>  judge twin: timing of a multi-rank server on ONE GPU as if every rank had its own. Inside an
                     eager forward (ModelRunner.forward, not a graph replay or capture) a rank holds a cross-process
                     GPU token while it computes; before every torch.distributed collective it synchronizes, logs the
                     segment (ms it held the token), releases the token and waits ON THE CPU until every rank has
                     arrived, so no rank's collective kernel spins while another rank computes; after the
                     collective all ranks wait again, then take the token one by one. <dir>/rank<r>.jsonl gets one
                     line per segment: pass, seq, collective kind, bytes, caller, ms (analysis/twin_report.py:
                     per collective interval the slowest rank = the node's compute path without collective time;
                     the sum over ranks = what one GPU would need for all ranks' shares). The first segment of a
                     pass (before its first collective) is not protected and not logged. Only passes of at least
                     RIG_TWIN_MIN_ROWS rows (1024; must exceed the largest prefill graph) take part.
  RIG_TWIN_ROUTES=<npy>  with the sequence-parallel path: replace the routed expert ids of every large pass by
                     recorded real routing ([rows, layers, 8]; rig layer l reads recorded layer 3 + 14 l), so the
                     ranks' expert loads are as uneven as on real prompts (the dummy router is near uniform).
                     RIG_TWIN_ROUTE_BASE=<b> RIG_TWIN_EXPERTS=<n>: the rig's ranks stand for the judge ranks that
                     own experts [b, b + n) (4 ranks of a 128-expert model = judge ranks 0-3 with b = 0, ranks
                     4-7 with b = 128); routes to other experts are masked (-1), so every rig rank computes
                     exactly one judge rank's routes. Not with lending or replicas (their plans see 4 ranks).
  RIG_LOG_SORTED=1  rank 0 logs the rows of every by-expert BF16 call (no second, fused call; see RIG_BF16_SORT_CHECK)
  RIG_DUMP_STATE=<dir>  with --load-format dummy: after the dummy init of the target model and
                     BEFORE any post-load processing, write its state dict to <dir> as
                     safetensors shards + index (a real-format checkpoint for the real
                     loader path), copy the model dir's config/tokenizer files, and exit
"""

import importlib.abc
import importlib.machinery
import os
import time
import sys

_PATCHES = {}
_SOURCE_PATCHES = {}


def _after_import(modname):
    def deco(fn):
        prev = _PATCHES.get(modname)
        if prev is None:
            _PATCHES[modname] = fn
        else:  # several shims on one module: run them in registration order

            def both(mod, _a=prev, _b=fn):
                _a(mod)
                _b(mod)

            _PATCHES[modname] = both
        return fn

    return deco


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, inner, fn):
        self._inner, self._fn = inner, fn

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        self._fn(module)


class _SourcePatchingLoader(importlib.machinery.SourceFileLoader):
    def __init__(self, fullname, path, edits):
        super().__init__(fullname, path)
        self._edits = edits

    def get_code(self, fullname):
        src = self.get_source(fullname)
        for edit in self._edits:
            # An edit is (old, new), or a list of such pairs for trees that word the line differently: the first
            # one that matches exactly once is applied, and one must.
            choices = edit if isinstance(edit, list) else [edit]
            hits = [(old, new) for old, new in choices if src.count(old) == 1]
            if not hits:
                raise RuntimeError(f"rig shim: expected one of {[old for old, _ in choices]!r} once in {self.path}")
            src = src.replace(*hits[0])
        _log(f"source-patched {fullname} ({len(self._edits)} edit(s))")
        return compile(src, self.path, "exec", dont_inherit=True)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        fn, edits = _PATCHES.get(fullname), _SOURCE_PATCHES.get(fullname)
        if fn is None and edits is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        if edits is not None:
            spec.loader = _SourcePatchingLoader(fullname, spec.origin, edits)
        if fn is not None:
            spec.loader = _PatchingLoader(spec.loader, fn)
        return spec


def _log(msg):
    sys.stderr.write(f"[rig-shim pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


if os.environ.get("RIG_SHARED_GPU") == "1" and os.environ.get("RIG_MULTIMEM") != "1":
    # The multimem all-gather can never be built with all ranks on one GPU (the symmetric-memory rendezvous refuses
    # overlapping devices), and near the card's memory edge its lazy build hangs the rig: one rank fails its own
    # 256 MiB allocation and falls back to NCCL alone while the others wait in the rendezvous (CE5 pull chain,
    # step 3, Nov 16). Skip the build: every rank takes the NCCL fallback it ends up with anyway. RIG_MULTIMEM=1
    # restores the attempt.
    _SOURCE_PATCHES["sglang.srt.distributed.device_communicators.triton_symm_mem_ag"] = [
        ("    def _build(self, x: torch.Tensor):\n        if x.dim() != 2 or x.dtype != torch.bfloat16:\n            return None\n",
         "    def _build(self, x: torch.Tensor):\n        return None\n")]


if os.environ.get("RIG_SHARED_GPU") == "1":
    # Stock aborts when TP ranks of one node do not fit in the memory balance window;
    # all ranks share one GPU here, so imbalance is expected.
    os.environ.setdefault("SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK", "0")

    # Stock asserts gpu_id_step >= 1; 0 puts every rank on base_gpu_id. server_args is
    # read-only once resolved, so rewrite the one assert when the module is loaded.
    _SOURCE_PATCHES["sglang.srt.arg_groups.validation_hook"] = [
        ('assert cfg.gpu_id_step >= 1, "gpu_id_step must be positive"',
         'assert cfg.gpu_id_step >= 0, "gpu_id_step must be non-negative"'),
    ]

    @_after_import("torch.distributed.distributed_c10d")
    def _per_rank_nccl_hostid(mod):
        orig = mod.init_process_group

        def init_process_group(*args, **kwargs):
            rank = kwargs.get("rank", -1)
            if rank is None or rank < 0:
                rank = int(os.environ.get("RANK", "-1"))
            if rank >= 0 and "NCCL_HOSTID" not in os.environ:
                os.environ["NCCL_HOSTID"] = f"rig-shared-gpu-rank{rank}"
                _log(f"NCCL_HOSTID={os.environ['NCCL_HOSTID']}")
            return orig(*args, **kwargs)

        mod.init_process_group = init_process_group
        # torch.distributed re-exports the function; rebind once it is imported.
        td = sys.modules.get("torch.distributed")
        if td is not None:
            td.init_process_group = init_process_group

    @_after_import("torch.distributed")
    def _rebind_td(mod):
        c10d = sys.modules.get("torch.distributed.distributed_c10d")
        if c10d is not None:
            mod.init_process_group = c10d.init_process_group


if os.environ.get("RIG_SP_MIN_TOKENS") or os.environ.get("RIG_SP_FUSED") == "1" or os.environ.get("RIG_SP_ORDERED_EXPERTS") == "1":
    # RIG_SP_FUSED=1: rig-only, let the SP linears take PyTorch's fused symmetric-memory collectives
    _edits = []
    if os.environ.get("RIG_SP_ORDERED_EXPERTS") == "1":
        # Trees with the block-cyclic SP layout: gather the expert input and routes in token order (one
        # sub-collective per sub-block) instead of shard order, so the experts see the rows patch-N showed them.
        _edits.append(("expert_input = layernorm_sp.sp_gather_shards(expert_input)",
                       "expert_input = layernorm_sp.sp_exit_gather(expert_input, num_tokens=expert_input.shape[0] * self.tp_size)"))
        _edits.append(("routes = layernorm_sp.sp_gather_shards(",
                       "routes = (lambda t: layernorm_sp.sp_exit_gather(t, num_tokens=t.shape[0] * self.tp_size))("))
        _edits.append(("return layernorm_sp.sp_reduce_scatter_shards(partial)",
                       "return layernorm_sp.sp_reduce_scatter(partial)"))
    if os.environ.get("RIG_SP_MIN_TOKENS"):
        _edits.append(("_SP_GATHERED_EXPERTS_MIN_TOKENS = 4096",
                       f"_SP_GATHERED_EXPERTS_MIN_TOKENS = {int(os.environ['RIG_SP_MIN_TOKENS'])}"))
    if os.environ.get("RIG_SP_FUSED") == "1":
        _edits.append(("min_tokens=_SP_GATHERED_EXPERTS_MIN_TOKENS, fused_collectives=False",
                       "min_tokens=_SP_GATHERED_EXPERTS_MIN_TOKENS, fused_collectives=True"))
    _SOURCE_PATCHES["sglang.srt.models.muse_spark"] = _edits


if os.environ.get("RIG_LOG_SP_PIPELINE") == "1" or os.environ.get("RIG_OPROJ_BREAK") == "1" or os.environ.get("RIG_LOG_OPROJ") == "1" or os.environ.get("RIG_PULL_BREAK") == "1" or os.environ.get("RIG_LOG_PULL") == "1" or os.environ.get("RIG_PULL_CHECK") == "1":
    _edits = []
    if os.environ.get("RIG_PULL_BREAK") == "1":
        # Negative control for the pulled qkv gather (trees that have it): every copy reads the WRONG peer's outbox,
        # so a pair test that still passes is blind to the pulled rows.
        _edits.append(("            gathered[peer].view(-1).copy_(pulled.outboxes[peer][:elements])\n",
                       "            gathered[peer].view(-1).copy_(pulled.outboxes[(peer + 1) % tp_size][:elements])\n"))
    if os.environ.get("RIG_PULL_CHECK") == "1":
        # Diagnostic for the pulled qkv gather: on its first calls, compare each block's INPUT rows with an NCCL
        # all-gather of the shards (copy / ordering check) and each block's OUTPUT rows with one F.linear over
        # the gathered rows (GEMM check), and with one torch.mm over them (linear vs mm). Logged per rank.
        _edits.append(("    return output.view(-1, weight.shape[1])\n",
                       "    if _RIG_PULLCHK[0] < 24:\n"
                       "        _RIG_PULLCHK[0] += 1\n"
                       "        import torch.nn.functional as _F\n"
                       "        rows = shard.shape[0]\n"
                       "        ref_in = shard.new_empty((tp_size * rows, shard.shape[1]))\n"
                       "        tp_group.all_gather_into_tensor(ref_in, shard)\n"
                       "        ref_in = ref_in.view(tp_size, rows, -1)\n"
                       "        ref_out = _F.linear(ref_in.view(tp_size * rows, -1), linear.weight).view(tp_size, rows, -1)\n"
                       "        mm_out = torch.mm(ref_in.view(tp_size * rows, -1), weight).view(tp_size, rows, -1)\n"
                       "        bad_in = [int(((shard if b == rank else gathered[b]) != ref_in[b]).any(dim=1).sum()) for b in range(tp_size)]\n"
                       "        bad_out = [int((output[b] != ref_out[b]).any(dim=1).sum()) for b in range(tp_size)]\n"
                       "        bad_mm = int((mm_out != ref_out).any(dim=2).sum())\n"
                       "        logger.warning('rig: pull check %d rank %d rows %d: input rows differing per block %s, output rows differing per block %s, one mm vs F.linear rows differing %d',\n"
                       "                       _RIG_PULLCHK[0], rank, rows, bad_in, bad_out, bad_mm)\n"
                       "    return output.view(-1, weight.shape[1])\n"))
        _edits.append(("_pulled_gather: Optional[_PulledGather] = None\n", "_pulled_gather: Optional[_PulledGather] = None\n_RIG_PULLCHK = [0]\n"))
    if os.environ.get("RIG_LOG_PULL") == "1":
        # Count the forwards whose qkv took the pulled gather (logged at 1, 10, 100, ...).
        _edits.append(("    if _pulls_gather(linear=linear, shard=input_parallel, bias=bias):\n",
                       "    if _pulls_gather(linear=linear, shard=input_parallel, bias=bias):\n"
                       "        _RIG_PULL[0] += 1\n"
                       "        if _RIG_PULL[0] in (1, 10, 100, 1000, 10000):\n"
                       "            logger.warning('rig: pulled qkv gathers %d (shard rows %d)', _RIG_PULL[0], input_parallel.shape[0])\n"))
        _edits.append(("_pulled_gather: Optional[_PulledGather] = None\n", "_pulled_gather: Optional[_PulledGather] = None\n_RIG_PULL = [0]\n"))
    if os.environ.get("RIG_LOG_SP_PIPELINE") == "1":
        # The side stream is created by the first pipelined SP collective: its log line proves the path ran.
        _edits.append(("    return torch.cuda.Stream(device=device_index, priority=-1)\n",
                       "    import logging\n"
                       "    logging.getLogger(__name__).warning('rig: pipelined SP collective path active (side stream created)')\n"
                       "    return torch.cuda.Stream(device=device_index, priority=-1)\n"))
    if os.environ.get("RIG_OPROJ_BREAK") == "1":
        # Negative control for the replicated o_proj (trees that have it): the owner lines the ranks' head outputs
        # up in the WRONG rank order, so a pair test that still passes is blind to the exchange.
        _edits.append(("    features = incoming.view(tp_size, rows, width).transpose(0, 1)\n",
                       "    features = incoming.view(tp_size, rows, width).flip(0).transpose(0, 1)\n"))
    if os.environ.get("RIG_LOG_OPROJ") == "1":
        # Count the forwards that took the replicated o_proj path (logged at 1, 10, 100, ...).
        _edits.append(("    assert _sp_config.eager_collectives\n    tp_size = get_parallel().tp_group.world_size\n    x = x.contiguous()\n",
                       "    assert _sp_config.eager_collectives\n    tp_size = get_parallel().tp_group.world_size\n    x = x.contiguous()\n"
                       "    _RIG_OPROJ[0] += 1\n"
                       "    if _RIG_OPROJ[0] in (1, 10, 100, 1000, 10000):\n"
                       "        import logging\n"
                       "        logging.getLogger(__name__).warning('rig: replicated o_proj exchanges %d (rows %d)', _RIG_OPROJ[0], x.shape[0])\n"))
        # the counter's definition: after a module constant (pipelined trees), or ahead of the function (trimmed ones)
        _edits.append([("_PIPELINE_MAX_PARTS = 4\n", "_PIPELINE_MAX_PARTS = 4\n_RIG_OPROJ = [0]\n"),
                       ("def sp_all_to_all_matmul(", "_RIG_OPROJ = [0]\n\n\ndef sp_all_to_all_matmul(")])
    _SOURCE_PATCHES["sglang.srt.layers.layernorm_sp"] = _edits


if os.environ.get("RIG_LEND_MIN_ROUTES") or os.environ.get("RIG_LOG_LENDING") == "1" or os.environ.get("RIG_LEND_BREAK") == "1" or os.environ.get("RIG_LEND_BREAK_SCALE") == "1":
    # Trees with per-pass expert lending. RIG_LEND_MIN_ROUTES=<n>: the smallest loan worth making (512 in the
    # tree); 1 makes the near-uniform routing of dummy weights lend too. RIG_LOG_LENDING=1: log how many expert
    # stages ran with loans, the loans made and how often this rank borrowed (at 1, 10, 100, ... stages).
    _edits = []
    if os.environ.get("RIG_LEND_MIN_ROUTES"):
        _edits.append(("_MIN_MOVED_ROUTES = 512\n", f"_MIN_MOVED_ROUTES = {int(os.environ['RIG_LEND_MIN_ROUTES'])}\n"))
        # and no charge for the borrowed call, or balanced routing never clears it
        _edits.append(("_BORROWED_CALL_ROUTES = 512\n", "_BORROWED_CALL_ROUTES = 0\n"))
    if os.environ.get("RIG_LOG_LENDING") == "1":
        _edits.append([(_line, _line + "_RIG_LENDING = {'stages': 0, 'loans': 0, 'borrowed': 0}\n") for _line in (
            "_SPLIT_UNITS = 8\n", "_SPLIT_UNITS = lending_ops.SPLIT_UNITS\n")])
        _count = ("    _RIG_LENDING['stages'] += 1\n"
                  "    _RIG_LENDING['loans'] += len(loans)\n"
                  "    _RIG_LENDING['borrowed'] += bool(borrowed)\n"
                  "    if _RIG_LENDING['stages'] in (1, 10, 100, 1000, 10000):\n"
                  "        import logging\n"
                  "        logging.getLogger(__name__).warning('rig: expert lending %s', _RIG_LENDING)\n")
        # one borrowed expert per rank (patch-S2 / U), or a list of them (lending v2)
        _edits.append([(_line, _line + _count) for _line in (
            "    borrowed = next((loan for loan in loans if loan.borrower == rank), None)\n",
            "    borrowed = [loan for loan in loans if loan.borrower == rank]\n")])
    if os.environ.get("RIG_LEND_BREAK") == "1":
        # Negative control: the borrower pulls the WRONG expert (the owner's next slot), so a pair test that still
        # passes is blind to the borrowed path.
        _edits.append([
            ("        scratch.w13[0].copy_(experts.experts_w13_peers[loan.donor][local])\n",
             "        scratch.w13[0].copy_(experts.experts_w13_peers[loan.donor][(local + 1) % 32])\n"),
            ("            scratch.w13[slot].copy_(experts.experts_w13_peers[loan.donor][local])\n",
             "            scratch.w13[slot].copy_(experts.experts_w13_peers[loan.donor][(local + 1) % 32])\n")])
    if os.environ.get("RIG_LEND_BREAK_SCALE") == "1":
        # Negative control: the borrowed expert runs with ANOTHER expert's global scale (needs a model whose experts
        # have distinct scales, e.g. -e128-reals).
        _edits.append([
            ("    scratch.w13_scale[0] = experts.experts_w13_scale_all[loan.expert]\n",
             "    scratch.w13_scale[0] = experts.experts_w13_scale_all[(loan.expert + 1) % experts.experts_w13_scale_all.shape[0]]\n"),
            ("        scratch.w13_scale[slot] = experts.experts_w13_scale_all[loan.expert]\n",
             "        scratch.w13_scale[slot] = experts.experts_w13_scale_all[(loan.expert + 1) % experts.experts_w13_scale_all.shape[0]]\n")])
    _SOURCE_PATCHES["sglang.srt.layers.muse_spark.muse_spark_expert_lending"] = _edits


if os.environ.get("RIG_LOG_REPLICAS") == "1" or os.environ.get("RIG_REPLICA_BREAK") or os.environ.get("RIG_REPLICA_BREAK_SCALE") == "1":
    # Trees with decode expert replicas. RIG_LOG_REPLICAS=1: log, per rank and filled layer, the table's entry count,
    # a hash of its entries (must be the same on every rank) and the rows this rank filled.
    _edits = []
    if os.environ.get("RIG_LOG_REPLICAS") == "1":
        _edits.append(("    replicas.filled = True\n",
                       "    replicas.filled = True\n"
                       "    import logging, zlib\n"
                       "    logging.getLogger(__name__).warning('rig: replicas filled: rank %d entries %d hash %08x rows here %d',\n"
                       "        tp_group.rank_in_group, len(plan), zlib.crc32(repr(entries).encode()),\n"
                       "        sum(host == tp_group.rank_in_group for _, host, _ in plan))\n"))
    if os.environ.get("RIG_REPLICA_BREAK") == "rows":
        # Negative control: rank 1 publishes the table but leaves its replica rows empty, so the routes moved to it
        # come out as zeros; a pair test that still passes is blind to the moves.
        _edits.append(("        if host == tp_group.rank_in_group:\n", "        if host == tp_group.rank_in_group and host != 1:\n"))
    if os.environ.get("RIG_REPLICA_BREAK") == "table":
        # Negative control: rank 1 keeps an empty table (it computes the experts the others moved away from it too,
        # and none of those moved to it).
        _edits.append(("    replicas.table[: len(entries)] = torch.tensor(entries, dtype=torch.int32)\n",
                       "    if tp_group.rank_in_group != 1:\n"
                       "        replicas.table[: len(entries)] = torch.tensor(entries, dtype=torch.int32)\n"))
    if os.environ.get("RIG_REPLICA_BREAK_SCALE") == "1":
        # Negative control: a replica runs with ANOTHER expert's global scale (needs distinct scales: -e128-reals).
        _edits.append(("            replicas.w13_scale[row] = experts.experts_w13_scale_all[expert]\n",
                       "            replicas.w13_scale[row] = experts.experts_w13_scale_all[(expert + 1) % experts.experts_w13_scale_all.shape[0]]\n"))
    _SOURCE_PATCHES["sglang.srt.layers.muse_spark.muse_spark_expert_replicas"] = _edits


if os.environ.get("RIG_TWIN"):
    import fcntl
    import json
    import mmap
    import struct
    import time

    _TW = {"dir": os.environ["RIG_TWIN"], "tok": None, "held": False, "t0": 0.0, "seq": 0, "pass": 0, "rows": 0,
           "depth": 0, "log": None, "arr": None, "rank": None, "world": None, "mode": "", "armed": False, "ev": None,
           "nvtx": os.environ.get("RIG_TWIN_NVTX") == "1"}

    def _tw_init():
        import torch.distributed as td

        os.makedirs(_TW["dir"], exist_ok=True)
        _TW["rank"], _TW["world"] = td.get_rank(), td.get_world_size()
        _TW["tok"] = open("/dev/shm/rig-twin.token", "a+")
        path = "/dev/shm/rig-twin.arrive"
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        if os.fstat(fd).st_size < 4096:
            os.ftruncate(fd, 4096)
        _TW["arr"] = mmap.mmap(fd, 4096)
        _TW["log"] = open(f"{_TW['dir']}/rank{_TW['rank']}.jsonl", "a", buffering=1)

    def _tw_wait_all(slot_base, ident):
        # every rank writes the id it reached into its own slot and waits (on the CPU) for the others
        arr, world, rank = _TW["arr"], _TW["world"], _TW["rank"]
        struct.pack_into("<q", arr, 8 * (slot_base + rank), ident)
        while True:
            if all(struct.unpack_from("<q", arr, 8 * (slot_base + r))[0] >= ident for r in range(world)):
                return
            time.sleep(0.00005)

    def _tw_take():
        import faulthandler

        fcntl.flock(_TW["tok"], fcntl.LOCK_EX)
        _TW["held"] = True
        # a holder that blocks on something the twin does not intercept stalls every rank: show where
        faulthandler.dump_traceback_later(45, exit=False)
        import torch

        # GPU-side clock of the segment: the event is processed once this process has the GPU (after the
        # context switch from the previous rank), so "gpu" excludes the switch that "ms" (wall) includes
        _TW["ev"] = torch.cuda.Event(enable_timing=True)
        _TW["ev"].record()
        if _TW["nvtx"]:  # one range per segment for nsys: "tw <pass> <seq of the collective that will end it>"
            torch.cuda.nvtx.range_push(f"tw {_TW['pass']} {_TW['seq'] + 1}")
        _TW["t0"] = time.perf_counter()

    def _tw_end_segment(kind, nbytes, where):
        import torch

        if not _TW["held"]:
            return
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        torch.cuda.synchronize()
        if _TW["nvtx"]:
            torch.cuda.nvtx.range_pop()
        ms = 1e3 * (time.perf_counter() - _TW["t0"])
        gpu = _TW["ev"].elapsed_time(end)
        import faulthandler

        faulthandler.cancel_dump_traceback_later()
        fcntl.flock(_TW["tok"], fcntl.LOCK_UN)
        _TW["held"] = False
        _TW["log"].write(json.dumps({"p": _TW["pass"], "s": _TW["seq"], "k": kind, "b": nbytes, "ms": round(ms, 4),
                                     "gpu": round(gpu, 4),
                                     "rows": _TW["rows"], "w": where, "m": _TW["mode"]}) + "\n")

    def _tw_caller():
        f = sys._getframe(2)
        for _ in range(8):
            name = f.f_code.co_filename
            if "parallel_state" not in name and "/torch/" not in name and "sitecustomize" not in name:
                return f"{os.path.basename(name)}:{f.f_code.co_name}:{f.f_lineno}"
            f = f.f_back
            if f is None:
                break
        return "?"

    @_after_import("torch.distributed")
    def _tw_collectives(mod):
        c10d = sys.modules["torch.distributed.distributed_c10d"]

        def wrap(name):
            orig = getattr(c10d, name, None) or getattr(mod, name)

            def collective(*args, **kwargs):
                import torch

                # only passes large enough to run eagerly: a smaller one replays a captured graph whose own
                # collectives need every rank at once, so nobody may hold the token across it
                if _TW["depth"] == 0 or not _TW["armed"] or torch.cuda.is_current_stream_capturing():
                    return orig(*args, **kwargs)
                if _TW["log"] is None:
                    _tw_init()
                nbytes = max([a.numel() * a.element_size() for a in args if torch.is_tensor(a)] or [0])
                _TW["seq"] += 1
                ident = (_TW["pass"] << 24) | _TW["seq"]
                _tw_end_segment(name, nbytes, _tw_caller())
                _tw_wait_all(0, ident)  # nobody's collective kernel runs while a rank still computes
                out = orig(*args, **kwargs)
                torch.cuda.synchronize()
                _tw_wait_all(16, ident)  # ... and nobody computes while a collective kernel still runs
                _tw_take()
                return out

            setattr(c10d, name, collective)
            setattr(mod, name, collective)

        # every blocking collective of this torch (2.14 adds all_gather_single / reduce_scatter_single, which SGLang
        # prefers): a rank that enters an unwrapped one while holding the token deadlocks the twin
        for _name in ("all_reduce", "all_gather_into_tensor", "all_gather_single", "all_gather", "reduce_scatter_tensor",
                      "reduce_scatter_single", "reduce_scatter", "all_to_all_single", "all_to_all", "broadcast",
                      "barrier", "send", "recv", "gather", "scatter", "reduce"):
            if hasattr(c10d, _name) or hasattr(mod, _name):
                wrap(_name)

    @_after_import("sglang.srt.model_executor.model_runner")
    def _tw_runner(mod):
        orig = mod.ModelRunner.forward

        def forward(self, forward_batch, *args, **kwargs):
            if _TW["depth"] == 0:
                _TW["pass"] += 1
                _TW["seq"] = 0
                ids = forward_batch.input_ids
                _TW["rows"] = int(ids.shape[0]) if ids is not None else -1
                _TW["mode"] = str(forward_batch.forward_mode).split(".")[-1]
                _TW["armed"] = _TW["rows"] >= int(os.environ.get("RIG_TWIN_MIN_ROWS", "1024"))
            _TW["depth"] += 1
            try:
                return orig(self, forward_batch, *args, **kwargs)
            finally:
                _TW["depth"] -= 1
                if _TW["depth"] == 0:
                    _tw_end_segment("pass_end", 0, "")

        mod.ModelRunner.forward = forward
        _log("judge twin: GPU token + segment log -> " + _TW["dir"])

    if os.environ.get("RIG_TWIN_ROUTES"):
        _SOURCE_PATCHES.setdefault("sglang.srt.models.muse_spark", []).extend([
            ("logger = logging.getLogger(__name__)\n",
             "logger = logging.getLogger(__name__)\n"
             "_RIG_TWIN_ROUTES = {'a': None, 'cur': {}}\n\n\n"
             "def _rig_twin_routes(topk_ids, layer_idx):\n"
             "    import os\n"
             "    import numpy as np\n"
             "    st = _RIG_TWIN_ROUTES\n"
             "    if st['a'] is None:\n"
             "        st['a'] = np.load(os.environ['RIG_TWIN_ROUTES'], mmap_mode='r')\n"
             "    a, rows = st['a'], topk_ids.shape[0]\n"
             "    if rows < 1024:\n"
             "        return topk_ids\n"
             "    cur = st['cur'].get(layer_idx, 0)\n"
             "    if cur + rows > a.shape[0]:\n"
             "        cur = 0\n"
             "    st['cur'][layer_idx] = cur + rows\n"
             "    ids = np.asarray(a[cur:cur + rows, (3 + 14 * layer_idx) % a.shape[1], :]).astype(np.int32)\n"
             "    # RIG_TWIN_ROUTE_BASE / RIG_TWIN_EXPERTS: this rig's ranks stand for the judge ranks owning experts\n"
             "    # [base, base + experts); a route to any other judge rank's expert has no owner here (-1).\n"
             "    base, n = int(os.environ.get('RIG_TWIN_ROUTE_BASE', '0')), int(os.environ.get('RIG_TWIN_EXPERTS', '256'))\n"
             "    ids = ids - base\n"
             "    ids[(ids < 0) | (ids >= n)] = -1\n"
             "    return torch.from_numpy(ids).to(device=topk_ids.device, dtype=topk_ids.dtype)\n"),
            ("        topk_ids = routes[:, self.top_k :]\n",
             "        topk_ids = _rig_twin_routes(routes[:, self.top_k :], self.layer_idx)\n"),
        ])


if os.environ.get("RIG_DUMP_HIDDEN"):
    _HIDDEN_DIR = os.environ["RIG_DUMP_HIDDEN"]
    _HIDDEN_MIN = int(os.environ.get("RIG_DUMP_HIDDEN_MIN", "256"))
    _hidden_count = {"hs": 0, "aux": 0}

    def _save_hidden(kind, tensor):
        import torch

        os.makedirs(_HIDDEN_DIR, exist_ok=True)
        path = os.path.join(_HIDDEN_DIR, f"{kind}-{_hidden_count[kind]}.pt")
        torch.save(tensor.detach().to("cpu"), path)
        _log(f"saved {path} {tuple(tensor.shape)} {tensor.dtype}")
        _hidden_count[kind] += 1

    def _is_rank0_prefill(forward_mode, rows):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.runtime_context import get_parallel

        return forward_mode == ForwardMode.EXTEND and rows >= _HIDDEN_MIN and get_parallel().tp_rank == 0

    @_after_import("sglang.srt.layers.layernorm_sp")
    def _dump_final_hidden(mod):
        orig = mod.maybe_exit_gather

        def maybe_exit_gather(*, hidden_states, hidden_states_before_norm, input_ids, forward_mode):
            out = orig(hidden_states=hidden_states, hidden_states_before_norm=hidden_states_before_norm,
                       input_ids=input_ids, forward_mode=forward_mode)
            if input_ids is not None and _is_rank0_prefill(forward_mode, input_ids.shape[0]):
                _log(f"prefill rows={input_ids.shape[0]} sp_enabled={mod.layernorm_sp_enabled()} "
                     f"runs_sp={mod.runs_sp(forward_mode, input_ids.shape[0])} hidden_in={tuple(hidden_states.shape)}")
                _save_hidden("hs", out[0])
            return out

        mod.maybe_exit_gather = maybe_exit_gather

    @_after_import("sglang.srt.models.muse_spark")
    def _dump_aux_hidden(mod):
        from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states

        cls = mod.MuseSpark1xLogitsProcessor
        orig = cls.forward

        def forward(self, input_ids, hidden_states, lm_head, logits_metadata, aux_hidden_states=None, *a, **kw):
            if aux_hidden_states is not None and input_ids is not None and _is_rank0_prefill(
                logits_metadata.forward_mode, input_ids.shape[0]
            ):
                _save_hidden("aux", pack_aux_hidden_states(aux_hidden_states))
            return orig(self, input_ids, hidden_states, lm_head, logits_metadata, aux_hidden_states, *a, **kw)

        cls.forward = forward


if os.environ.get("RIG_DUMP_VERIFY") and os.environ.get("RIG_DUMP_HIDDEN"):
    # Rank 0 appends the packed DFlash aux hidden states (one slice per tapped layer) of every verify forward to a
    # ring of RIG_DUMP_VERIFY rows on the GPU (tensor ops only, so it also runs inside the captured verify graphs)
    # and writes the ring to <RIG_DUMP_HIDDEN>/verify.pt at every later eager prefill forward: end a recording with
    # a prompt. Random weights amplify rounding from layer to layer: only the first slice separates rounding from
    # an error in that layer.
    _VERIFY_ROWS = int(os.environ["RIG_DUMP_VERIFY"])
    _verify = {}

    @_after_import("sglang.srt.models.muse_spark")
    def _ring_verify_aux(mod):
        from sglang.srt.layers.aux_hidden_states import pack_aux_hidden_states

        cls = mod.MuseSpark1xLogitsProcessor
        orig = cls.forward

        def forward(self, input_ids, hidden_states, lm_head, logits_metadata, aux_hidden_states=None, *a, **kw):
            import torch

            from sglang.srt.model_executor.forward_batch_info import ForwardMode
            from sglang.srt.runtime_context import get_parallel

            mode = logits_metadata.forward_mode
            if aux_hidden_states is not None and get_parallel().tp_rank == 0:
                capturing = torch.cuda.is_current_stream_capturing()
                if mode == ForwardMode.TARGET_VERIFY:
                    packed = pack_aux_hidden_states(aux_hidden_states)
                    if "ring" not in _verify and not capturing:
                        _verify["ring"] = torch.zeros((_VERIFY_ROWS, packed.shape[-1]), dtype=packed.dtype, device=packed.device)
                        _verify["pos"] = torch.zeros((), dtype=torch.int64, device=packed.device)
                    if "ring" in _verify:
                        idx = (_verify["pos"] + torch.arange(packed.shape[0], device=packed.device)) % _VERIFY_ROWS
                        _verify["ring"].index_copy_(0, idx, packed)
                        _verify["pos"].add_(packed.shape[0])
                elif mode == ForwardMode.EXTEND and "ring" in _verify and not capturing:
                    n = min(int(_verify["pos"]), _VERIFY_ROWS)
                    os.makedirs(_HIDDEN_DIR, exist_ok=True)
                    torch.save(_verify["ring"][:n].cpu(), os.path.join(_HIDDEN_DIR, "verify.pt"))
                    _log(f"saved verify ring: {n} rows")
            return orig(self, input_ids, hidden_states, lm_head, logits_metadata, aux_hidden_states, *a, **kw)

        cls.forward = forward


if os.environ.get("RIG_FORCE_CUSTOM_AR") == "1":
    # The judge's 8 GPUs are NVLink-connected, so stock picks custom all-reduce there; on one
    # shared GPU the NVML NVLink / P2P probes fail and stock falls back to NCCL. Make them pass
    # so the custom AR (CUDA IPC between rank processes on the same device) is exercised.
    # Only sensible under MPS: its spin-waiting kernels need all ranks resident at once.
    @_after_import("sglang.srt.distributed.device_communicators.custom_all_reduce_utils")
    def _force_custom_ar(mod):
        mod.is_full_nvlink = lambda *a, **k: True
        mod.can_p2p = lambda *a, **k: True
        _log("RIG_FORCE_CUSTOM_AR: NVLink/P2P probes forced true")


def _share_expert_weights(model):
    """Alias every Muse MoE layer's large expert tensors to the first layer of the same
    expert class (NVFP4 / BF16), so deep dummy models fit. Same shapes, same kernels,
    one physical copy. Must run before CUDA graph capture (it does: right after load)."""
    import torch

    from sglang.srt.models.muse_spark import MuseSpark1xMoE

    ref_by_cls, saved = {}, 0
    for name, m in model.named_modules():
        if not isinstance(m, MuseSpark1xMoE):
            continue
        ex = m.experts
        ref = ref_by_cls.setdefault(type(ex), ex)
        if ref is ex:
            continue
        for attr, t in list(vars(ex).items()) + list(ex._parameters.items()) + list(ex._buffers.items()):
            if not isinstance(t, torch.Tensor) or not t.is_cuda or t.numel() * t.element_size() < (32 << 20):
                continue
            r = getattr(ref, attr, None)
            if not isinstance(r, torch.Tensor) or r.shape != t.shape or r.dtype != t.dtype:
                continue
            saved += t.numel() * t.element_size()
            if attr in ex._parameters:
                ex._parameters[attr].data = r.data
            elif attr in ex._buffers:
                ex._buffers[attr] = r
            else:
                setattr(ex, attr, r)
    torch.cuda.empty_cache()
    _log(f"RIG_SHARE_EXPERTS: aliased {saved / 2**30:.2f} GiB of expert tensors onto {len(ref_by_cls)} reference layer(s)")


def _process_gpu_mib():
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
            if p.pid == os.getpid():
                return p.usedGpuMemory / 2**20
    except Exception:  # noqa: BLE001
        pass
    return float("nan")


if os.environ.get("RIG_MEMREPORT") == "1":

    @_after_import("sglang.srt.model_executor.model_runner_components.cuda_graph_setup")
    def _memreport_capture(mod):
        import torch

        orig = mod.capture_cuda_graphs

        def capture_cuda_graphs(*args, **kwargs):
            _log(
                f"memreport before graph capture: torch allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, "
                f"reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB, process (NVML) {_process_gpu_mib() / 1024:.2f} GiB"
            )
            out = orig(*args, **kwargs)
            _log(
                f"memreport after graph capture: torch allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, "
                f"reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB, process (NVML) {_process_gpu_mib() / 1024:.2f} GiB"
            )
            return out

        mod.capture_cuda_graphs = capture_cuda_graphs


if os.environ.get("RIG_MEMREPORT") == "1" or os.environ.get("RIG_SHARE_EXPERTS") == "1":

    @_after_import("sglang.srt.model_loader.loader")
    def _memreport(mod):
        import torch

        orig = mod.DummyModelLoader.load_model

        def load_model(self, *args, **kwargs):
            model = orig(self, *args, **kwargs)
            if os.environ.get("RIG_SHARE_EXPERTS") == "1":
                _share_expert_weights(model)
                torch.cuda.empty_cache()  # hand the aliased layers' blocks back: the ranks share one card
            if os.environ.get("RIG_MEMREPORT") != "1":
                return model
            sizes = {}
            for name, t in list(model.named_parameters()) + list(model.named_buffers()):
                if t is None or not t.is_cuda:
                    continue
                parts = name.split(".")
                key = ".".join(parts[:4]) if parts[:3] == ["model", "language_model", "layers"] else ".".join(parts[:2])
                sizes[key] = sizes.get(key, 0) + t.numel() * t.element_size()
            tot = sum(sizes.values())
            _log(
                f"memreport {type(model).__name__}: params+buffers {tot / 2**30:.2f} GiB, "
                f"allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB, "
                f"reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB"
            )
            for k, v in sorted(sizes.items(), key=lambda kv: -kv[1])[:25]:
                _log(f"memreport   {v / 2**30:8.3f} GiB  {k}")
            return model

        mod.DummyModelLoader.load_model = load_model


class _StockExtensionFinder(importlib.abc.MetaPathFinder):
    """Serve the image's prebuilt Rust/PyO3 extensions (gitignored build artifacts that a
    git checkout lacks; SGLANG_RUST_BUILD_MODE=never forbids building them) to a
    checkout run from PYTHONPATH. Only used when the module is absent from that tree."""

    def __init__(self, stock_python_dir):
        import glob

        self._so = {}
        for path in glob.glob(os.path.join(stock_python_dir, "sglang", "**", "*.so"), recursive=True):
            rel = os.path.relpath(path, stock_python_dir)
            name = rel.split(".")[0].replace(os.sep, ".")
            self._so[name] = path

    def find_spec(self, fullname, path, target=None):
        stock = self._so.get(fullname)
        if stock is None:
            return None
        if importlib.machinery.PathFinder.find_spec(fullname, path) is not None:
            return None
        _log(f"using stock extension {stock}")
        return importlib.util.spec_from_file_location(fullname, stock)


if os.environ.get("RIG_STOCK_EXT_DIR"):
    import importlib.util

    sys.meta_path.append(_StockExtensionFinder(os.environ["RIG_STOCK_EXT_DIR"]))



if os.environ.get("RIG_DUMP_STATE"):

    @_after_import("sglang.srt.model_loader.loader")
    def _dump_state(mod):
        orig = mod.initialize_dummy_weights

        def initialize_dummy_weights(model, *args, **kwargs):
            orig(model, *args, **kwargs)
            if type(model).__name__ != "MuseSparkForConditionalGeneration":
                return
            import json
            import shutil

            import torch
            from safetensors.torch import save_file

            out = os.environ["RIG_DUMP_STATE"]
            os.makedirs(out, exist_ok=True)
            weight_map, shard, shard_bytes, files = {}, {}, 0, []

            def flush():
                nonlocal shard, shard_bytes
                if not shard:
                    return
                name = f"model-{len(files) + 1:05d}.safetensors"
                save_file(shard, os.path.join(out, name))
                files.append(name)
                for k in shard:
                    weight_map[k] = name
                shard, shard_bytes = {}, 0

            for key, t in model.state_dict().items():
                t = t.detach()
                if t.dtype == torch.float8_e4m3fn:
                    # block scales: finite positive values like a real checkpoint has
                    t = torch.full(t.shape, 96.0, device=t.device).to(torch.float8_e4m3fn)
                elif t.dtype == torch.uint8:
                    t = torch.randint(0, 256, t.shape, dtype=torch.uint8, device=t.device)
                shard[key] = t.cpu().contiguous()
                shard_bytes += t.numel() * t.element_size()
                if shard_bytes > (3 << 30):
                    flush()
            flush()
            json.dump({"metadata": {"format": "pt"}, "weight_map": weight_map},
                      open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)
            src = os.environ.get("RIG_DUMP_SRC", "")
            for f in os.listdir(src) if src else []:
                if os.path.isfile(os.path.join(src, f)) and not f.endswith(".safetensors"):
                    shutil.copy(os.path.join(src, f), os.path.join(out, f))
            _log(f"RIG_DUMP_STATE: wrote {len(weight_map)} tensors in {len(files)} shards to {out}")
            sys.stderr.flush()
            os._exit(0)

        mod.initialize_dummy_weights = initialize_dummy_weights




if os.environ.get("RIG_DUMP_EXPERT_SUMS"):

    @_after_import("sglang.srt.models.muse_spark")
    def _dump_expert_sums(mod):
        cls = mod.MuseSparkTextForCausalLM
        orig = cls.load_weights

        def load_weights(self, weights):
            import torch

            from sglang.srt.runtime_context import get_parallel

            out = orig(self, weights)
            sums = {}
            named = dict(self.named_parameters())
            named.update({k: v for k, v in self.named_buffers() if k not in named})
            for name, t in named.items():
                if ".mlp.gate." in name or (".mlp.experts." in name and "post_expert_norm" not in name):
                    if t.dim() >= 1 and t.shape[0] > 1:
                        sums[name] = t.detach().double().flatten(1).sum(1).cpu() if t.dim() > 1 else t.detach().double().cpu()
            d = os.environ["RIG_DUMP_EXPERT_SUMS"]
            os.makedirs(d, exist_ok=True)
            torch.save(sums, os.path.join(d, f"rank{get_parallel().tp_rank}.pt"))
            _log(f"RIG_DUMP_EXPERT_SUMS: {len(sums)} tensors -> {d}/rank{get_parallel().tp_rank}.pt")
            return out

        cls.load_weights = load_weights


if os.environ.get("RIG_EPLB_MIN_GAIN_PERMILLE"):

    @_after_import("sglang.srt.eplb.eplb_algorithms.swap")
    def _eplb_min_gain(mod):
        mod._MIN_GAIN_PERMILLE = int(os.environ["RIG_EPLB_MIN_GAIN_PERMILLE"])
        _log(f"swap EPLB gain threshold set to {mod._MIN_GAIN_PERMILLE} permille")


if os.environ.get("RIG_DUMP_PLACEMENT"):

    @_after_import("sglang.srt.eplb.expert_location")
    def _dump_placement(mod):
        orig = mod.ExpertLocationMetadata.update

        def update(self, other, update_layer_ids):
            import json

            from sglang.srt.runtime_context import get_parallel

            before = self.physical_to_logical_map_cpu.clone()
            orig(self, other, update_layer_ids)
            if get_parallel().tp_rank == 0:
                moved = int((before != self.physical_to_logical_map_cpu).sum())
                with open(os.environ["RIG_DUMP_PLACEMENT"], "w") as f:
                    json.dump({"physical_to_logical_map": self.physical_to_logical_map_cpu.tolist()}, f)
                _log(f"expert location update: {len(update_layer_ids)} layers, {moved} slots changed")

        mod.ExpertLocationMetadata.update = update


if os.environ.get("RIG_LOG_VERIFY_ATTN") == "1" or os.environ.get("RIG_NO_VERIFY_ATTN") == "1":

    @_after_import("sglang.kernels.ops.attention.muse_spark_verify_attention")
    def _verify_attention_shim(mod):
        if os.environ.get("RIG_NO_VERIFY_ATTN") == "1":
            mod.verify_attention_plan = lambda *a, **k: None
            _log("RIG_NO_VERIFY_ATTN: fused verify attention disabled")
            return
        inner, seen = mod.muse_spark_verify_attention, set()

        def logged(**kw):
            key = (kw["page_table"].shape[0], kw["window"], kw["plan"].kernel, kw["plan"].num_clusters, kw["plan"].cluster_size)
            if key not in seen:
                seen.add(key)
                _log(f"verify attention kernel: requests {key[0]} window {key[1]} kernel {key[2]} plan {key[3]}x{key[4]} "
                     f"lanes {kw['plan'].norm_lanes} table {tuple(kw['page_table'].shape)} cache {tuple(kw['k_cache'].shape)}")
            return inner(**kw)

        mod.muse_spark_verify_attention = logged


if os.environ.get("RIG_LOG_VERIFY_ATTN") == "1":

    @_after_import("sglang.srt.models.muse_spark")
    def _verify_attention_probe(mod):
        cls = mod.MuseSpark1xAttention
        inner, state = cls._verify_attention_inputs, {"n": 0}

        def probed(self, qkv, positions, forward_batch):
            out = inner(self, qkv, positions, forward_batch)
            if out is None and forward_batch.forward_mode.is_target_verify() and state["n"] < 2:
                state["n"] += 1
                from sglang.srt.model_executor.forward_context import get_attn_backend

                b = get_attn_backend()
                facts = {"static": self.use_verify_attention_kernel, "backend": type(b).__name__}
                for name in ("fa_impl_ver", "topk", "speculative_num_draft_tokens", "page_size", "use_mla", "fa_skip_kv_cache",
                             "kv_cache_dtype", "use_sliding_window_kv_pool"):
                    facts[name] = getattr(b, name, "n/a")
                try:
                    md = b.forward_metadata
                    kc, vc = b.token_to_kv_pool.get_kv_buffer(self.layer_idx)
                    facts.update(requests=md.cache_seqlens_int32.shape[0], tokens=qkv.shape[0], positions=str(positions.dtype),
                                 table=None if md.page_table is None else (tuple(md.page_table.shape), md.page_table.is_contiguous()),
                                 swa_table=None if md.swa_page_table is None else (tuple(md.swa_page_table.shape), md.swa_page_table.is_contiguous()),
                                 swa_loc=None if md.swa_out_cache_loc is None else str(md.swa_out_cache_loc.dtype),
                                 loc=str(forward_batch.out_cache_loc.dtype), k=(str(kc.dtype), tuple(kc.shape), kc.is_contiguous()),
                                 heads=(self.num_heads, self.num_kv_heads, self.head_dim), rope=self.use_rope,
                                 window=self._verify_attention_window, k_scale=self.attn.k_scale is None)
                except Exception as e:  # probe only
                    facts["probe_error"] = repr(e)
                _log(f"verify attention NOT used (layer {self.layer_idx}): {facts}")
            return out

        cls._verify_attention_inputs = probed


if os.environ.get("RIG_LEND_MIN_TOKENS"):
    # rig-only: lower the row count from which an SP pass lends experts (5,120 in the tree), so that passes small
    # enough for 4 unshared-expert ranks on one card still lend (set it on both sides of a pair)
    @_after_import("sglang.srt.models.muse_spark")
    def _lend_min_tokens(mod):
        mod._SP_LENDING_MIN_TOKENS = int(os.environ["RIG_LEND_MIN_TOKENS"])
        _log(f"rig: lending from {mod._SP_LENDING_MIN_TOKENS} rows")


if os.environ.get("RIG_LOG_PIPELINE") == "1" or os.environ.get("RIG_PIPELINE_BREAK") or os.environ.get("RIG_PIPELINE_CHECK") == "1" or os.environ.get("RIG_RS_SUM") == "1":
    # Trees with pipelined SP passes (layernorm_sp_pipeline). RIG_LOG_PIPELINE=1: log passes 1, 10, 100, ... with the
    # hand-overs and (pull transport) the exchanges that went over CUDA IPC. RIG_PIPELINE_BREAK=seqlens|shift|nofence:
    # negative controls (see below). RIG_PIPELINE_CHECK=1: every pulled reduce-scatter is also run as the collective
    # and compared (largest |difference| in units of the larger operand's bf16 spacing is logged for the first calls).
    _PL = {"passes": 0, "hand": 0, "pulled": 0, "checked": 0}

    @_after_import("sglang.srt.layers.layernorm_sp_pipeline")
    def _pl_pipeline(mod):
        orig_hand = mod.Pipeline.hand_over

        def hand_over(self):
            _PL["hand"] += 1
            return orig_hand(self)

        mod.Pipeline.hand_over = hand_over
        orig_ex = mod.PullTransport.exchange

        def exchange(self, **kwargs):
            _PL["pulled"] += 1
            if kwargs.get("pipeline") is None:
                # a whole (unpipelined) pass's exchange over CUDA IPC, or the load-time measurement
                _PL["whole"] = _PL.get("whole", 0) + 1
                if _PL["whole"] in (10, 100, 1000, 10000):
                    _log(f"rig: {_PL['whole']} exchanges over CUDA IPC outside pipelined passes")
            return orig_ex(self, **kwargs)

        mod.PullTransport.exchange = exchange
        if os.environ.get("RIG_PIPELINE_BREAK") in ("seqlens", "shift"):
            # seqlens: the first half gets the whole pass's sequence lengths (reads keys nobody wrote: crashes in the
            # attention kernel). shift: the second half's lengths are 8 short, so each of its queries attends to the
            # keys up to 8 rows before its own (in bounds: a quiet numerical error the comparison must catch).
            orig_split = mod.split_extend_batch
            kind = os.environ["RIG_PIPELINE_BREAK"]

            def split_extend_batch(batch, *, cut):
                first, second = orig_split(batch, cut=cut)
                if kind == "seqlens":
                    first.seq_lens = batch.seq_lens[: first.batch_size].clone()
                    first.seq_lens_cpu = batch.seq_lens_cpu[: first.batch_size].clone()
                else:
                    second.seq_lens = second.seq_lens - 8
                    second.seq_lens_cpu = second.seq_lens_cpu - 8
                return [first, second]

            mod.split_extend_batch = split_extend_batch
            _log(f"rig: RIG_PIPELINE_BREAK={kind}")
        if os.environ.get("RIG_PIPELINE_BREAK") == "raise":
            # the second part of the third pipelined pass fails at its 7th hand-over on every rank: the pass must end
            # in that error on the calling thread, not hang
            def hand_over_raise(self):
                if _PL["passes"] == 3 and self.current_part() == 1:
                    _PL["raise"] = _PL.get("raise", 0) + 1
                    if _PL["raise"] == 7:
                        raise RuntimeError("rig: RIG_PIPELINE_BREAK=raise")
                return counted_hand(self)

            counted_hand = mod.Pipeline.hand_over
            mod.Pipeline.hand_over = hand_over_raise
            _log("rig: RIG_PIPELINE_BREAK=raise: part 1 of pipelined pass 3 raises")
        if os.environ.get("RIG_PIPELINE_BREAK") == "ipc":
            # rank 1 cannot open its peers' interprocess events: every rank must fall back to the collectives
            import torch

            orig_open = torch.cuda.Event.from_ipc_handle

            def from_ipc_handle(device, handle):
                import torch.distributed as td

                if td.get_rank() == 1:
                    raise RuntimeError("rig: RIG_PIPELINE_BREAK=ipc")
                return orig_open(device, handle)

            torch.cuda.Event.from_ipc_handle = staticmethod(from_ipc_handle)
            _log("rig: RIG_PIPELINE_BREAK=ipc: rank 1 fails to open the peers' events")
        if os.environ.get("RIG_PIPELINE_BREAK") == "nofence":
            # the pulls no longer wait for the peers' interprocess events (never-recorded local events in their place)
            def exchange_nofence(self, **kwargs):
                import torch

                if not hasattr(self, "_rig_idle"):
                    self._rig_idle = [[[torch.cuda.Event() for _ in slots] for slots in parts] for parts in self._posted]
                    self._rig_idle[self._rank] = self._posted[self._rank]
                    self._posted = self._rig_idle
                return counted_ex(self, **kwargs)

            counted_ex = mod.PullTransport.exchange
            mod.PullTransport.exchange = exchange_nofence
            _log("rig: RIG_PIPELINE_BREAK=nofence: pulls do not wait for the peers' events")

    @_after_import("sglang.srt.layers.layernorm_sp")
    def _pl_sp(mod):
        # the ranks time-slice one card here: the load-time rate of the IPC exchange says nothing, keep the transport
        if hasattr(mod, "_PULL_MIN_RATE"):
            # RIG_PIPELINE_BREAK=slow: a floor nothing reaches, so the load-time gate must drop the transport
            mod._PULL_MIN_RATE = 1e15 if os.environ.get("RIG_PIPELINE_BREAK") == "slow" else 1.0
        if os.environ.get("RIG_MIN_PART_TOKENS") and hasattr(mod, "_MIN_PART_TOKENS"):
            # RIG_MIN_PART_TOKENS=N: a pass's last part may be as short as N rows (the tree merges a remainder under
            # 4,096 rows into the part before it). The rig's real-weights passes are 8,192 rows, so four parts of
            # 2,048 rows need this to line up with 2,048-row chunks.
            mod._MIN_PART_TOKENS = int(os.environ["RIG_MIN_PART_TOKENS"])
            _log(f"rig: RIG_MIN_PART_TOKENS: a pass's last part is at least {mod._MIN_PART_TOKENS} rows")
        orig = mod.run_pipelined

        def run_pipelined(parts):
            _PL["passes"] += 1
            before = (_PL["hand"], _PL["pulled"])
            out = orig(parts)
            n = _PL["passes"]
            if n in (1, 2, 10, 100, 1000):
                _log(f"rig: pipelined pass {n}: {_PL['hand'] - before[0]} hand-overs, {_PL['pulled'] - before[1]} exchanges over CUDA IPC")
            return out

        mod.run_pipelined = run_pipelined
        if os.environ.get("RIG_RS_SUM") == "1":
            # RIG_RS_SUM=1: a reduce-scatter that goes through the collective is computed as an all-gather of the ranks'
            # partials and torch.sum over this rank's rows of each in rank order: the order a pulled reduce-scatter sums
            # in. A tree that pulls a reduce-scatter is then bit-identical to one that sends it through NCCL.
            true_rs = mod._reduce_scatter_into
            _PL["rs_sum"] = 0

            def _rs_sum(output, partial):
                import torch

                if mod._pulls(partial):
                    return true_rs(output, partial)
                tp_group = mod.get_parallel().tp_group
                world, rank, rows = tp_group.world_size, tp_group.rank_in_group, output.shape[0]
                full = partial.new_empty((world * partial.shape[0], *partial.shape[1:]))
                with mod._exchange():
                    tp_group.all_gather_into_tensor(full, partial)
                torch.sum(full.view(world, world, rows, *partial.shape[1:])[:, rank], dim=0, out=output)
                _PL["rs_sum"] += 1
                if _PL["rs_sum"] in (1, 100, 1000):
                    _log(f"rig: RIG_RS_SUM: reduce-scatter {_PL['rs_sum']} of {tuple(partial.shape)} as all-gather + sum in rank order")

            mod._reduce_scatter_into = _rs_sum
            mod._eager_reduce_scatter_into = mod.eager_on_graph(capture_stub=mod._zero_output)(_rs_sum)
        if os.environ.get("RIG_PIPELINE_CHECK") == "1":
            orig_rs = mod._reduce_scatter_into

            def _reduce_scatter_into(output, partial):
                import torch

                pulled = mod._pulls(partial)
                orig_rs(output, partial)
                if not pulled or _PL["checked"] >= 40:
                    return
                _PL["checked"] += 1
                # the collective, outside the pipeline's turn-taking (every rank is at this exchange)
                pipeline, mod._pipeline = mod._pipeline, None
                try:
                    ref = torch.empty_like(output)
                    mod.get_parallel().tp_group.reduce_scatter_tensor(ref, partial)
                    # the ranks' addends' magnitudes summed: the scale of the sum's rounding (a sum may cancel)
                    mag = torch.empty_like(output)
                    mod.get_parallel().tp_group.reduce_scatter_tensor(mag, partial.abs())
                finally:
                    mod._pipeline = pipeline
                a, b = output.float(), ref.float()
                spacing = mag.float().clamp(min=1e-30) * 2.0 ** -8  # bf16: 8 significand bits
                worst = float(((a - b).abs() / spacing).max())
                if os.environ.get("RIG_PIPELINE_CHECK_SUM") == "1":
                    # exact: every rank's partial through the COLLECTIVE (all-gather), this rank's rows of each summed
                    # the way the tree sums its pulled addends: must equal the pulled result bit for bit
                    tp_group = mod.get_parallel().tp_group
                    world, rank, rows = tp_group.world_size, tp_group.rank_in_group, output.shape[0]
                    pipeline, mod._pipeline = mod._pipeline, None
                    try:
                        full = partial.new_empty((world * partial.shape[0], *partial.shape[1:]))
                        tp_group.all_gather_into_tensor(full, partial)
                    finally:
                        mod._pipeline = pipeline
                    addends = full.view(world, world, rows, *partial.shape[1:])[:, rank]
                    expect = torch.sum(addends, dim=0)
                    differ = int((output != expect).any(dim=-1).sum())
                    _PL["sum_bad"] = _PL.get("sum_bad", 0) + (differ > 0)
                    if differ or _PL["checked"] in (1, 10, 20, 40):
                        _log(f"rig: pipeline sum check {_PL['checked']}: pulled reduce-scatter vs the sum of the all-gathered addends: "
                             f"{differ} of {rows} rows differ ({_PL['sum_bad']} calls with a difference so far)")
                _log(f"rig: pipeline check {_PL['checked']}: reduce-scatter of {tuple(partial.shape)} pulled vs collective: "
                     f"{int((output != ref).any(dim=-1).sum())} of {output.shape[0]} rows differ, worst {worst:.2f} spacings, "
                     f"finite {bool(torch.isfinite(a).all())}")

            mod._reduce_scatter_into = _reduce_scatter_into
            # the eager wrapper was bound at import: rebind it to the checked function
            mod._eager_reduce_scatter_into = mod.eager_on_graph(capture_stub=mod._zero_output)(_reduce_scatter_into)
            orig_ag = mod._all_gather_into
            _PL["ag"] = 0
            _PL["ag_bad"] = 0

            def _all_gather_into(output, shard):
                import torch

                pulled = mod._pulls(shard)
                orig_ag(output, shard)
                if not pulled:
                    return
                _PL["ag"] += 1
                pipeline, mod._pipeline = mod._pipeline, None
                try:
                    ref = torch.empty_like(output)
                    mod.get_parallel().tp_group.all_gather_into_tensor(ref, shard)
                finally:
                    mod._pipeline = pipeline
                same = (output.reshape(output.shape[0], -1) == ref.reshape(ref.shape[0], -1)).all(dim=1)
                if bool(same.all()):
                    if _PL["ag"] in (1, 10, 100, 1000):
                        _log(f"rig: pipeline check: pulled all-gather {_PL['ag']} of {tuple(shard.shape)} {shard.dtype} equals the collective's")
                    return
                _PL["ag_bad"] += 1
                bad = (~same).nonzero().flatten()
                rows = shard.shape[0]
                if _PL["ag_bad"] <= 12:
                    _log(f"rig: pipeline check: pulled all-gather {_PL['ag']} of {tuple(shard.shape)} {shard.dtype} DIFFERS from the collective's: "
                         f"{bad.numel()} rows, first {int(bad[0])} last {int(bad[-1])} (shards of {rows} rows: peers {sorted(set((bad // rows).tolist()))}), "
                         f"part {pipeline.current_part() if pipeline is not None else '-'}")

            mod._all_gather_into = _all_gather_into
            mod._eager_all_gather_into = mod.eager_on_graph(capture_stub=mod._zero_output)(_all_gather_into)
            if not hasattr(mod, "_all_to_all_matmul_into"):
                return  # trees without the replicated o_proj path (PL8b on): nothing more to check
            orig_a2a = mod._all_to_all_matmul_into
            _PL["a2a"] = 0
            _PL["a2a_bad"] = 0

            def _all_to_all_matmul_into(output, x, full_weight):
                import torch

                pulled = mod._pulls(x)
                orig_a2a(output, x, full_weight)
                if not pulled:
                    return
                _PL["a2a"] += 1
                # the same exchange as the collective (outside the pipeline's turn-taking) and the same GEMM
                pipeline, mod._pipeline = mod._pipeline, None
                try:
                    ref = torch.empty_like(output)
                    orig_a2a(ref, x, full_weight)
                finally:
                    mod._pipeline = pipeline
                differ = int((output != ref).any(dim=-1).sum())
                _PL["a2a_bad"] += differ > 0
                if differ or _PL["a2a"] in (1, 10, 100, 1000):
                    _log(f"rig: pipeline check: pulled all-to-all {_PL['a2a']} of {tuple(x.shape)} -> {tuple(output.shape)}: "
                         f"{differ} of {output.shape[0]} rows differ from the collective's ({_PL['a2a_bad']} calls with a difference so far)")

            mod._all_to_all_matmul_into = _all_to_all_matmul_into
            mod._eager_all_to_all_matmul_into = mod.eager_on_graph(capture_stub=mod._zero_output)(_all_to_all_matmul_into)


if os.environ.get("RIG_PASS_MEM") == "1":
    # RIG_PASS_MEM=1: GPU bytes torch allocates for one prefill pass of the DFlash worker, above the level at its start:
    # the peak inside the target model's forward, the peak of the whole step (taps -> draft KV), what is kept after it,
    # and a trace of the allocated bytes at the SP exchanges of the pass (largest values). Every rank logs passes of
    # RIG_PASS_MEM_ROWS (4096) rows or more.
    _PM = {"on": False, "base": 0, "target": 0, "trace": []}

    @_after_import("sglang.srt.managers.tp_worker")
    def _pm_tp(mod):
        orig = mod.TpModelWorker.forward_batch_generation

        def forward_batch_generation(self, *args, **kwargs):
            out = orig(self, *args, **kwargs)
            if _PM["on"] and not _PM["target"]:
                import torch

                torch.cuda.synchronize()
                _PM["target"] = torch.cuda.max_memory_allocated() - _PM["base"]
                _PM["after_target"] = torch.cuda.memory_allocated() - _PM["base"]
            return out

        mod.TpModelWorker.forward_batch_generation = forward_batch_generation

    @_after_import("sglang.srt.layers.layernorm_sp")
    def _pm_sp(mod):
        def sampled(name):
            orig = getattr(mod, name)

            def fn(output, operand):
                if _PM["on"]:
                    import torch

                    _PM["trace"].append((torch.cuda.memory_allocated() - _PM["base"], name[1:4], tuple(operand.shape)))
                return orig(output, operand)

            setattr(mod, name, fn)
            setattr(mod, "_eager" + name, mod.eager_on_graph(capture_stub=mod._zero_output)(fn))

        sampled("_all_gather_into")
        sampled("_reduce_scatter_into")

    @_after_import("sglang.srt.speculative.dflash_worker_v2")
    def _pm_worker(mod):
        orig = mod.DFlashWorkerV2.forward_batch_generation

        def forward_batch_generation(self, batch, *args, **kwargs):
            import torch

            rows = int(batch.input_ids.shape[0]) if batch.forward_mode.is_extend() and batch.input_ids is not None else 0
            if rows < int(os.environ.get("RIG_PASS_MEM_ROWS", "4096")):
                return orig(self, batch, *args, **kwargs)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            _PM.update(on=True, base=torch.cuda.memory_allocated(), target=0, trace=[])
            try:
                out = orig(self, batch, *args, **kwargs)
                torch.cuda.synchronize()
            finally:
                _PM["on"] = False
            g = 2.0 ** 30
            peak = torch.cuda.max_memory_allocated() - _PM["base"]
            kept = torch.cuda.memory_allocated() - _PM["base"]
            top = sorted(_PM["trace"], reverse=True)[:3]
            _log(f"rig: pass mem: {rows} rows: target forward peak {_PM['target'] / g:.2f} GiB ({_PM['target'] / rows / 1024:.0f} KB per row), "
                 f"left after it {_PM.get('after_target', 0) / g:.2f}, whole step peak {peak / g:.2f} GiB ({peak / rows / 1024:.0f} KB per row), "
                 f"kept {kept / g:.2f}, reserved now {torch.cuda.memory_reserved() / g:.2f} GiB; at exchanges: "
                 + "; ".join(f"{b / g:.2f} before {k} {shape}" for b, k, shape in top) + f" ({len(_PM['trace'])} exchanges)")
            return out

        mod.DFlashWorkerV2.forward_batch_generation = forward_batch_generation


if os.environ.get("RIG_IDLE_ROW_BYTES") or os.environ.get("RIG_LOG_TRIM") == "1":
    # Trees with layernorm_sp.trim_idle_cache (PL5m on). RIG_IDLE_ROW_BYTES=N: the idle-cache bound per row of the
    # largest prefill pass (the tree's is 196,608), e.g. 1024 to force a trim at every eager SP pass.
    # RIG_LOG_TRIM=1: log each trim with the reserved bytes before and after (first 10, then every 50th).
    _TR = {"n": 0}

    @_after_import("sglang.srt.layers.layernorm_sp")
    def _trim(mod):
        if not hasattr(mod, "trim_idle_cache"):
            return
        if os.environ.get("RIG_IDLE_ROW_BYTES"):
            mod._IDLE_CACHE_BYTES_PER_ROW = int(os.environ["RIG_IDLE_ROW_BYTES"])
            _log(f"rig: idle cache bound {mod._IDLE_CACHE_BYTES_PER_ROW} B per row")
        orig = mod.trim_idle_cache

        def trim_idle_cache():
            import torch

            before = torch.cuda.memory_reserved()
            orig()
            after = torch.cuda.memory_reserved()
            if after != before:
                _TR["n"] += 1
                if _TR["n"] <= 10 or _TR["n"] % 50 == 0:
                    _log(f"rig: idle cache trim {_TR['n']}: reserved {before / 2**30:.2f} -> {after / 2**30:.2f} GiB (allocated {torch.cuda.memory_allocated() / 2**30:.2f})")

        mod.trim_idle_cache = trim_idle_cache


if os.environ.get("RIG_SEG_MAP") == "1":
    # RIG_SEG_MAP=1: torch's allocator map after every prefill pass of RIG_SEG_MAP_ROWS (4096) rows or more: reserved /
    # allocated bytes and the peak of reserved, the segments mapped since the first such pass began (wholly free, partly
    # used = pinned, the free bytes inside them) and the largest pinned ones with their live blocks.
    # RIG_SEG_FRAMES=1 adds the Python allocation site of those blocks (records every allocation's stack: slow).
    # RIG_SEG_EVERY=N logs every Nth pass only (default 1).
    _SM = {"base": None, "n": 0}
    _SM_FRAMES = os.environ.get("RIG_SEG_FRAMES") == "1"

    def _sm_site(block):
        frames = block.get("frames") or []
        names = [f"{os.path.basename(f['filename'])}:{f['line']}:{f['name']}" for f in frames if "sglang" in f.get("filename", "")]
        return " < ".join(names[:4]) or "?"

    def _sm_segments():
        import torch

        if _SM_FRAMES:
            return torch.cuda.memory._snapshot()["segments"]
        return torch.cuda.memory_snapshot()

    def _sm_report(rows):
        import torch

        torch.cuda.synchronize()
        _SM["n"] += 1
        if _SM["n"] % int(os.environ.get("RIG_SEG_EVERY", "1")):
            return
        g, m = 2.0 ** 30, 2.0 ** 20
        segs = _sm_segments()
        new = [s for s in segs if s["address"] not in _SM["base"]]
        old = [s for s in segs if s["address"] in _SM["base"]]
        free = [s for s in new if s["active_size"] == 0]
        pinned = [s for s in new if 0 < s["active_size"] < s["total_size"]]
        full = [s for s in new if s["active_size"] == s["total_size"]]
        size = lambda group: sum(s["total_size"] for s in group) / g
        hole = lambda group: sum(s["total_size"] - s["active_size"] for s in group) / g
        streams = {}
        for s in new:
            streams[s["stream"]] = streams.get(s["stream"], 0) + s["total_size"]
        top = sorted(pinned, key=lambda s: s["active_size"] - s["total_size"])[:4]
        detail = []
        for s in top:
            live = [b for b in s["blocks"] if b["state"] != "inactive"]
            text = f"{s['total_size'] / m:.0f} MiB holds " + "+".join(f"{b['size'] / m:.1f}" for b in live[:4])
            if _SM_FRAMES:
                text += " [" + " | ".join(_sm_site(b) for b in live[:2]) + "]"
            detail.append(text)
        _log(f"rig: seg map {_SM['n']}: {rows} rows: reserved {torch.cuda.memory_reserved() / g:.2f} GiB (peak {torch.cuda.max_memory_reserved() / g:.2f}), "
             f"allocated {torch.cuda.memory_allocated() / g:.2f}; new segments {len(new)} = {size(new):.2f} GiB: wholly free {len(free)} = {size(free):.2f}, "
             f"pinned {len(pinned)} = {size(pinned):.2f} with {hole(pinned):.2f} free inside, full {len(full)} = {size(full):.2f}; "
             f"first-pass segments {len(old)} = {size(old):.2f} GiB with {hole(old):.2f} free inside; streams {len(streams)}: "
             + ",".join(f"{v / g:.2f}" for v in sorted(streams.values(), reverse=True)[:4]) + "; largest holes: " + "; ".join(detail))

    @_after_import("sglang.srt.speculative.dflash_worker_v2")
    def _sm_worker(mod):
        orig = mod.DFlashWorkerV2.forward_batch_generation
        if _SM_FRAMES:
            import torch

            torch.cuda.memory._record_memory_history(enabled="all", context="all", stacks="python")

        def forward_batch_generation(self, batch, *args, **kwargs):
            rows = int(batch.input_ids.shape[0]) if batch.forward_mode.is_extend() and batch.input_ids is not None else 0
            if rows < int(os.environ.get("RIG_SEG_MAP_ROWS", "4096")):
                return orig(self, batch, *args, **kwargs)
            if _SM["base"] is None:
                import torch

                torch.cuda.synchronize()
                _SM["base"] = {s["address"] for s in torch.cuda.memory_snapshot()}
                torch.cuda.reset_peak_memory_stats()
            out = orig(self, batch, *args, **kwargs)
            _sm_report(rows)
            return out

        mod.DFlashWorkerV2.forward_batch_generation = forward_batch_generation


if os.environ.get("RIG_ALLOC_TRACE"):
    # RIG_ALLOC_TRACE=<dir>: every rank records torch's CUDA allocation history (no stacks) and appends it in chunks to
    # <dir>/alloc-<pid>.pkl: ("pass", rows, allocated, reserved, events) for each prefill pass of RIG_ALLOC_TRACE_ROWS
    # (4096) rows or more and ("gap", 0, ...) for whatever ran since the previous chunk (the first gap is the load).
    # An event is (action, address, size, stream, pool id). Replay: rig/analysis/alloc_replay.py.
    def _at_flush(kind, rows):
        import pickle

        import torch

        trace = torch.cuda.memory._snapshot()["device_traces"][torch.cuda.current_device()]
        torch.cuda.memory._record_memory_history(enabled="all", context=None, clear_history=True)
        events = [(e["action"], e.get("addr"), e.get("size"), e.get("stream"), e.get("pool_id")) for e in trace]
        path = os.path.join(os.environ["RIG_ALLOC_TRACE"], f"alloc-{os.getpid()}.pkl")
        with open(path, "ab") as f:
            pickle.dump((kind, rows, torch.cuda.memory_allocated(), torch.cuda.memory_reserved(), events), f)

    @_after_import("sglang.srt.speculative.dflash_worker_v2")
    def _at_worker(mod):
        import torch

        os.makedirs(os.environ["RIG_ALLOC_TRACE"], exist_ok=True)
        torch.cuda.memory._record_memory_history(enabled="all", context=None)
        orig = mod.DFlashWorkerV2.forward_batch_generation

        def forward_batch_generation(self, batch, *args, **kwargs):
            rows = int(batch.input_ids.shape[0]) if batch.forward_mode.is_extend() and batch.input_ids is not None else 0
            if rows < int(os.environ.get("RIG_ALLOC_TRACE_ROWS", "4096")):
                return orig(self, batch, *args, **kwargs)
            _at_flush("gap", 0)
            out = orig(self, batch, *args, **kwargs)
            _at_flush("pass", rows)
            return out

        mod.DFlashWorkerV2.forward_batch_generation = forward_batch_generation


if os.environ.get("RIG_PENDING") == "1":
    # RIG_PENDING=1: bytes torch holds PENDING FREE inside a prefill pass of RIG_PENDING_ROWS (4096) rows or more: blocks
    # the host has freed but that were used on another stream (NCCL records the collectives' tensors on its stream),
    # so they return to the pool only when that stream catches up. Sampled at every SP exchange (active - allocated
    # bytes of memory_stats); the pass logs the largest value, where it occurred and reserved bytes above the start.
    # RIG_PENDING_LAYERS=1 adds one sample per model layer (hooks the decoder layers' forward).
    _PD = {"on": False, "samples": [], "start": 0}

    def _pd_sample(tag):
        import torch

        st = torch.cuda.memory_stats()
        _PD["samples"].append((st["active_bytes.all.current"] - st["allocated_bytes.all.current"], st["reserved_bytes.all.current"] - _PD["start"],
                               st["allocated_bytes.all.current"], tag))

    @_after_import("sglang.srt.layers.layernorm_sp")
    def _pd_sp(mod):
        def sampled(name):
            orig = getattr(mod, name)

            def fn(output, operand):
                if _PD["on"]:
                    _pd_sample(name[1:4])
                return orig(output, operand)

            setattr(mod, name, fn)
            setattr(mod, "_eager" + name, mod.eager_on_graph(capture_stub=mod._zero_output)(fn))

        sampled("_all_gather_into")
        sampled("_reduce_scatter_into")

    @_after_import("sglang.srt.speculative.dflash_worker_v2")
    def _pd_worker(mod):
        orig = mod.DFlashWorkerV2.forward_batch_generation

        def forward_batch_generation(self, batch, *args, **kwargs):
            import torch

            rows = int(batch.input_ids.shape[0]) if batch.forward_mode.is_extend() and batch.input_ids is not None else 0
            if rows < int(os.environ.get("RIG_PENDING_ROWS", "4096")):
                return orig(self, batch, *args, **kwargs)
            _PD.update(on=True, samples=[], start=torch.cuda.memory_reserved())
            t0 = time.perf_counter()
            try:
                out = orig(self, batch, *args, **kwargs)
                host = time.perf_counter() - t0
                _pd_sample("end")
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
            finally:
                _PD["on"] = False
            g = 2.0 ** 30
            samples = _PD["samples"]
            worst = max(range(len(samples)), key=lambda i: samples[i][0])
            step = max(1, len(samples) // 12)
            _log(f"rig: pending free: {rows} rows: host returned after {1e3 * host:.0f} ms, GPU done after {1e3 * wall:.0f} ms; {len(samples)} samples; "
                 f"largest pending {samples[worst][0] / g:.2f} GiB at sample {worst} ({samples[worst][3]}), reserved above the start then {samples[worst][1] / g:.2f}, "
                 f"largest reserved above the start {max(x[1] for x in samples) / g:.2f} GiB; pending along the pass: "
                 + " ".join(f"{x[0] / g:.2f}" for x in samples[::step]))
            return out

        mod.DFlashWorkerV2.forward_batch_generation = forward_batch_generation


if os.environ.get("RIG_PASS_ROW_BYTES") or os.environ.get("RIG_LOG_TRIM") == "1":
    # Trees with layernorm_sp.trim_cache (PL5n on: a pass's bound on reserved memory, checked at its start and at every
    # SP exchange). RIG_PASS_ROW_BYTES=N: the pass budget per row of the largest prefill pass (the tree's is 229,376),
    # e.g. 1024 to force a trim at nearly every exchange. RIG_LOG_TRIM=1: log each trim with the reserved bytes before
    # and after and the bound (first 10, then every 100th).
    _TC = {"n": 0}

    @_after_import("sglang.srt.layers.layernorm_sp")
    def _trim_cache(mod):
        if not hasattr(mod, "trim_cache"):
            return
        if os.environ.get("RIG_PASS_ROW_BYTES"):
            mod._PASS_BYTES_PER_ROW = int(os.environ["RIG_PASS_ROW_BYTES"])
            _log(f"rig: pass budget {mod._PASS_BYTES_PER_ROW} B per row")
        orig = mod.trim_cache

        def trim_cache():
            import torch

            before = torch.cuda.memory_reserved()
            fires = bool(mod._pass_budget) and mod._reserved_bound < before
            bound = mod._reserved_bound
            # Trees from PL9q1 on: the reserved bytes no trim returns, read once at the first bounded pass.
            if getattr(mod, "_unreleasable", -1) >= 0 and not _TC.get("u"):
                _TC["u"] = 1
                _log(f"rig: unreleasable reserved {mod._unreleasable / 2.0 ** 30:.3f} GiB (reserved {before / 2.0 ** 30:.2f}, allocated {torch.cuda.memory_allocated() / 2.0 ** 30:.2f})")
            orig()
            if fires:
                _TC["n"] += 1
                if _TC["n"] <= 10 or _TC["n"] % 100 == 0:
                    g = 2.0 ** 30
                    _log(f"rig: cache trim {_TC['n']}: reserved {before / g:.2f} -> {torch.cuda.memory_reserved() / g:.2f} GiB (allocated {torch.cuda.memory_allocated() / g:.2f}), "
                         f"bound {bound / g:.2f} -> {mod._reserved_bound / g:.2f}")

        mod.trim_cache = trim_cache


if os.environ.get("RIG_HOST_TIME") == "1":
    # RIG_HOST_TIME=1: what a pipelined pass costs the HOST per part: CPU time of the part's thread over its body
    # (time.thread_time: blocked waits for the baton are not in it) with the spin-waits measured apart: the wait for
    # the peers' hosts inside a pulled exchange, the lending read-back (waits for the GPU), a trim. Logged per
    # pipelined pass: per part CPU ms, spins, the rest (= work: launches, Python), exchange calls and the CPU of one
    # outside its spin (grows with the number of peers: one stream wait and one copy launch each).
    import threading as _ht_threading

    _HT = {}
    _HT_DONE = []
    _HT_PASS = {"n": 0}

    def _ht_state():
        return _HT.setdefault(_ht_threading.get_ident(), {"spin": 0.0, "read": 0.0, "trim": 0.0, "exch": 0.0, "n": 0, "hand": 0, "start": None, "last": None})

    class _HtTime:
        """The pipeline module's `time`: the first monotonic() of an exchange is its deadline, every later one an
        iteration of the wait for the peers."""

        def __getattr__(self, name):
            return getattr(time, name)

        def monotonic(self):
            st = _ht_state()
            cpu = time.thread_time()
            if st["start"] is None:
                st["start"] = cpu
            else:
                st["last"] = cpu
            return time.monotonic()

    @_after_import("sglang.srt.layers.layernorm_sp_pipeline")
    def _ht_pipeline(mod):
        mod.time = _HtTime()
        orig_part = mod.Pipeline._run_part

        def _run_part(self, part, body, results):
            def timed():
                _HT.pop(_ht_threading.get_ident(), None)
                st = _ht_state()
                cpu, wall = time.thread_time(), time.perf_counter()
                try:
                    return body()
                finally:
                    _HT_DONE.append(dict(st, part=part, cpu=time.thread_time() - cpu, wall=time.perf_counter() - wall))

            return orig_part(self, part, timed, results)

        mod.Pipeline._run_part = _run_part
        orig_hand = mod.Pipeline.hand_over

        def hand_over(self):
            _ht_state()["hand"] += 1
            return orig_hand(self)

        mod.Pipeline.hand_over = hand_over
        orig_ex = mod.PullTransport.exchange

        def exchange(self, **kwargs):
            st = _ht_state()
            st["start"] = st["last"] = None
            cpu = time.thread_time()
            try:
                return orig_ex(self, **kwargs)
            finally:
                spin = st["last"] - st["start"] if st["last"] is not None else 0.0
                st["spin"] += spin
                st["exch"] += time.thread_time() - cpu - spin
                st["n"] += 1

        mod.PullTransport.exchange = exchange
        orig_run = mod.Pipeline.run

        def run(self, bodies):
            del _HT_DONE[:]
            wall = time.perf_counter()
            try:
                return orig_run(self, bodies)
            finally:
                wall = time.perf_counter() - wall
                _HT_PASS["n"] += 1
                parts = sorted(_HT_DONE, key=lambda d: d["part"])
                ms = lambda key: "[" + " ".join(f"{1e3 * d[key]:.1f}" for d in parts) + "]"
                work = [d["cpu"] - d["spin"] - d["read"] - d["trim"] for d in parts]
                calls = sum(d["n"] for d in parts)
                _log(f"rig: host time: pass {_HT_PASS['n']}: {len(parts)} parts in {1e3 * wall:.0f} ms of wall; per part CPU ms {ms('cpu')}, spin for the peers {ms('spin')}, "
                     f"read-back {ms('read')}, trims {ms('trim')}, work [" + " ".join(f"{1e3 * w:.1f}" for w in work) + f"] = {1e3 * sum(work):.1f} ms; "
                     f"{calls} pulled exchanges, {1e6 * sum(d['exch'] for d in parts) / max(calls, 1):.0f} us of CPU each outside the spin; hand-overs {sum(d['hand'] for d in parts)}")

        mod.Pipeline.run = run

    @_after_import("sglang.srt.layers.muse_spark.muse_spark_expert_lending")
    def _ht_lending(mod):
        orig = mod.read_counts

        def read_counts(*args, **kwargs):
            cpu = time.thread_time()
            try:
                return orig(*args, **kwargs)
            finally:
                _ht_state()["read"] += time.thread_time() - cpu

        mod.read_counts = read_counts

    @_after_import("sglang.srt.layers.layernorm_sp")
    def _ht_sp(mod):
        if not hasattr(mod, "trim_cache"):
            return
        orig = mod.trim_cache

        def trim_cache():
            cpu = time.thread_time()
            try:
                return orig()
            finally:
                _ht_state()["trim"] += time.thread_time() - cpu

        mod.trim_cache = trim_cache




if os.environ.get("RIG_HOST_PROFILE"):
    # RIG_HOST_PROFILE=<dir>: cProfile of the part threads of pipelined passes (where the host time of a part's
    # layer goes), one profiler per part thread, summed over the passes from the second on (the first carries
    # one-time work). After every pass the totals so far are written to <dir>/host-profile-<pid>.txt (top 45 by own
    # time and by cumulative time). The profiler itself slows Python calls: read shares, not absolute times.
    import cProfile as _hp_cprofile
    import io as _hp_io
    import pstats as _hp_pstats

    _HP = {"stats": None, "passes": 0}

    @_after_import("sglang.srt.layers.layernorm_sp_pipeline")
    def _hp_pipeline(mod):
        orig_part = mod.Pipeline._run_part
        orig_run = mod.Pipeline.run

        def _run_part(self, part, body, results):
            def profiled():
                if _HP["passes"] < 1:
                    return body()
                prof = _hp_cprofile.Profile()
                try:
                    return prof.runcall(body)
                finally:
                    if _HP["stats"] is None:
                        _HP["stats"] = _hp_pstats.Stats(prof)
                    else:
                        _HP["stats"].add(prof)

            return orig_part(self, part, profiled, results)

        def run(self, bodies):
            try:
                return orig_run(self, bodies)
            finally:
                _HP["passes"] += 1
                if _HP["stats"] is not None:
                    out = _hp_io.StringIO()
                    st = _HP["stats"]
                    st.stream = out
                    out.write(f"pipelined passes profiled: {_HP['passes'] - 1}\n")
                    st.sort_stats("tottime").print_stats(45)
                    st.sort_stats("cumulative").print_stats(45)
                    os.makedirs(os.environ["RIG_HOST_PROFILE"], exist_ok=True)
                    with open(os.path.join(os.environ["RIG_HOST_PROFILE"], f"host-profile-{os.getpid()}.txt"), "w") as f:
                        f.write(out.getvalue())

        mod.Pipeline._run_part = _run_part
        mod.Pipeline.run = run


if os.environ.get("RIG_GAP_LOG") == "1":
    # RIG_GAP_LOG=1: at the first eager (not capturing) prefill forward of at least 2,049 rows, what stays reserved
    # beyond the live tensors after an empty_cache(): the quantity PL9q's bound calls `_unreleasable` (free space in
    # segments that live tensors pin, CUDA graph pools). Logged once per process, with torch's own fragmentation
    # counters, to see how it scales with the number of layers and with the loader.
    _GAP = {"done": False}

    @_after_import("sglang.srt.models.muse_spark")
    def _gap_model(mod):
        orig = mod.MuseSpark1xModel.forward

        def forward(self, input_ids, positions, forward_batch, input_embeds=None):
            import torch

            rows = input_ids.shape[0] if input_ids is not None else input_embeds.shape[0]
            if not _GAP["done"] and rows >= 2049 and not torch.cuda.is_current_stream_capturing():
                _GAP["done"] = True
                g = 2.0 ** 30
                r0, a0 = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                r1, a1 = torch.cuda.memory_reserved(), torch.cuda.memory_allocated()
                st = torch.cuda.memory_stats()
                _log(f"rig: gap at the first eager pass ({rows} rows, {len(self.layers)} layers): reserved {r0 / g:.3f} -> {r1 / g:.3f} GiB, allocated {a1 / g:.3f}, "
                     f"unreleasable {(r1 - a1) / g:.3f} GiB; inactive split {st.get('inactive_split_bytes.all.current', 0) / g:.3f} GiB, "
                     f"segments {st.get('segment.all.current', 0)}, large-pool inactive split {st.get('inactive_split_bytes.large_pool.current', 0) / g:.3f}, "
                     f"small-pool {st.get('inactive_split_bytes.small_pool.current', 0) / g:.3f}")
            return orig(self, input_ids, positions, forward_batch, input_embeds)

        mod.MuseSpark1xModel.forward = forward


if os.environ.get("RIG_DUMP_KV"):
    # RIG_DUMP_KV=<dir>: rank 0 saves every KV write of RIG_DUMP_KV_MIN (64) rows or more as <dir>/kv-NNNNN.pt
    # (pool class and dtype, layer id, write ids, K and V rows as handed to the pool; only the outermost
    # set_kv_buffer of a nested pool). tests/cmp_kv.py compares two trees' dumps: what a tree leaves unwritten
    # must be rows nothing reads, and what it writes must be the other tree's values.
    _KV_DIR = os.environ["RIG_DUMP_KV"]
    _KV_MIN = int(os.environ.get("RIG_DUMP_KV_MIN", "64"))
    _kv_state = {"n": 0, "depth": 0}

    def _wrap_set_kv_buffer(cls):
        orig = cls.__dict__["set_kv_buffer"]

        def set_kv_buffer(self, layer, loc_info, cache_k, cache_v, *a, **kw):
            import torch
            from sglang.srt.mem_cache.memory_pool import unwrap_write_loc
            from sglang.srt.runtime_context import get_parallel

            outer = _kv_state["depth"] == 0
            # (not while a graph is being captured: no copy to the host is allowed there, and no request is served)
            if (outer and cache_k is not None and cache_k.shape[0] >= _KV_MIN and get_parallel().tp_rank == 0
                    and not torch.cuda.is_current_stream_capturing()):
                loc = unwrap_write_loc(loc_info)[0]
                os.makedirs(_KV_DIR, exist_ok=True)
                torch.save({"pool": f"{type(self).__name__}:{getattr(self, 'dtype', None)}", "layer": int(layer.layer_id),
                            "loc": loc.detach().to("cpu"), "k": cache_k.detach().to("cpu"), "v": cache_v.detach().to("cpu")},
                           os.path.join(_KV_DIR, f"kv-{_kv_state['n']:05d}.pt"))
                _kv_state["n"] += 1
            _kv_state["depth"] += 1
            try:
                return orig(self, layer, loc_info, cache_k, cache_v, *a, **kw)
            finally:
                _kv_state["depth"] -= 1

        cls.set_kv_buffer = set_kv_buffer

    def _dump_kv_pools(mod):
        import inspect

        for _, cls in inspect.getmembers(mod, inspect.isclass):
            if cls.__module__ == mod.__name__ and "set_kv_buffer" in cls.__dict__:
                _wrap_set_kv_buffer(cls)

    _after_import("sglang.srt.mem_cache.memory_pool")(_dump_kv_pools)
    _after_import("sglang.srt.mem_cache.swa_memory_pool")(_dump_kv_pools)


if os.environ.get("RIG_DUMP_DRAFTS"):
    # RIG_DUMP_DRAFTS=<dir>: rank 0 records the drafter's proposed tokens of every verify step (the block handed to
    # the target) and rewrites <dir>/drafts.pt every 8 steps and at every prefill. Proposals depend on the draft
    # context KV, so two trees that hold the same context where the drafter reads it give the same list.
    _DRAFT_DIR = os.environ["RIG_DUMP_DRAFTS"]
    _drafts = []

    def _save_drafts():
        import torch

        os.makedirs(_DRAFT_DIR, exist_ok=True)
        torch.save(_drafts, os.path.join(_DRAFT_DIR, "drafts.pt"))

    @_after_import("sglang.srt.speculative.dflash_info")
    def _dump_drafts(mod):
        cls = mod.DFlashVerifyInput
        orig = cls.prepare_for_verify

        def prepare_for_verify(self, *a, **kw):
            from sglang.srt.runtime_context import get_parallel

            import torch

            if get_parallel().tp_rank == 0 and self.draft_token.numel() and not torch.cuda.is_current_stream_capturing():
                _drafts.append(self.draft_token.detach().to("cpu"))
                if len(_drafts) % 8 == 0:
                    _save_drafts()
            return orig(self, *a, **kw)

        cls.prepare_for_verify = prepare_for_verify

    @_after_import("sglang.srt.layers.layernorm_sp")
    def _flush_drafts(mod):
        orig = mod.maybe_exit_gather

        def maybe_exit_gather(**kw):
            if _drafts:
                _save_drafts()
            return orig(**kw)

        mod.maybe_exit_gather = maybe_exit_gather


if os.environ.get("RIG_LOG_PLAN"):
    # RIG_LOG_PLAN=1: rank 0 logs each prefill pass's plan (trees that have one): rows, draft-context ranges,
    # last-layer ranges, and per request (prefix, extend, total, draft_from).
    @_after_import("sglang.srt.speculative.dflash_worker_v2")
    def _log_plan(mod):
        cls = mod.DFlashWorkerV2
        if not hasattr(cls, "_plan_prefill_pass"):
            return
        orig = cls._plan_prefill_pass

        def _plan_prefill_pass(self, batch):
            from sglang.srt.runtime_context import get_parallel

            plan = orig(self, batch)
            if get_parallel().tp_rank == 0 and batch.reqs:
                reqs = [(p, e, len(r.full_untruncated_fill_ids), r.kv.draft_from, int(r.skip_radix_cache_insert))
                        for r, p, e in zip(batch.reqs, batch.prefix_lens, batch.extend_lens)]
                _log(f"rig: pass plan: {'none' if plan is None else f'rows {plan.num_tokens} draft {plan.draft_rows} tail {plan.tail_rows}'}"
                     f" | reqs (prefix, extend, total, draft_from, barred) {reqs}")
            return plan

        cls._plan_prefill_pass = _plan_prefill_pass


if os.environ.get("RIG_BF16_SLICE_CHECK"):
    # RIG_BF16_SLICE_CHECK=1: rank 0 checks every SP expert stage that called the BF16 experts more than once (the
    # sliced call of snap-PL9q4): the slices' inputs, concatenated, go through ONE call again and the result must
    # equal the slices' outputs bit for bit. Logs "rig: BF16 slice check: rows R as [slices]: equal True|False".
    # Works on dummy weights: the comparison is at the experts' output, not behind the model's later layers.
    @_after_import("sglang.srt.models.muse_spark")
    def _bf16_slice_check(mod):
        import threading

        from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts as _E

        local = threading.local()
        orig_fwd = _E.forward

        def forward(self, hidden_states, topk_scores, topk_ids, post_expert_norm, *a, **kw):
            out = orig_fwd(self, hidden_states, topk_scores, topk_ids, post_expert_norm, *a, **kw)
            calls = getattr(local, "calls", None)
            if calls is not None:
                calls.append((hidden_states, topk_scores, topk_ids, out))
            return out

        _E.forward = forward
        cls = mod.MuseSpark1xMoE
        orig = cls._forward_sp_experts_gathered

        def _forward_sp_experts_gathered(self, *, expert_input, routes):
            import torch
            from sglang.srt.runtime_context import get_parallel

            if (not isinstance(self.experts, _E) or get_parallel().tp_rank != 0
                    or torch.cuda.is_current_stream_capturing()):
                return orig(self, expert_input=expert_input, routes=routes)
            local.calls = []
            try:
                out = orig(self, expert_input=expert_input, routes=routes)
                calls = local.calls
            finally:
                local.calls = None
            if len(calls) > 1:
                x, w, i = (torch.cat([c[k] for c in calls]) for k in range(3))
                ref = orig_fwd(self.experts, x, w, i, self.experts.post_expert_norm)
                got = torch.cat([c[3] for c in calls])
                _log(f"rig: BF16 slice check: rows {x.shape[0]} as {[int(c[0].shape[0]) for c in calls]}: "
                     f"equal {bool(torch.equal(ref, got))}")
            return out

        cls._forward_sp_experts_gathered = _forward_sp_experts_gathered


if any(os.environ.get(k) for k in ("RIG_SORT_BF16", "RIG_BF16_SORT_CHECK", "RIG_SORT_BF16_MIN", "RIG_SORT_BF16_BLOCK", "RIG_BF16_RANDOM")):
    # Trees with MuseSpark1xMoE._sorted_bf16_experts (wt-pl9q6: BF16 experts of an SP pass as one cuBLAS GEMM pair
    # per expert).
    # RIG_SORT_BF16=1: the path does not need --layernorm-sp-lend-experts (the BF16 rig models have 16 experts per
    #   rank at TP4, which that flag refuses). RIG_SORT_BF16_MIN=<rows> overrides the path's row threshold (alone:
    #   the tree's own gating, i.e. the lending flag, at the rig's smaller parts).
    # RIG_BF16_SORT_CHECK=1: rank 0 also runs stock's fused call on the same inputs and logs how far the two are
    #   apart: "rig: BF16 sort check: rows R routes N: equal F, max ulp U" (another GEMM kernel at the same
    #   precision: single bf16 roundings expected, U <= 2).
    @_after_import("sglang.srt.models.muse_spark")
    def _sort_bf16(mod):
        cls = mod.MuseSpark1xMoE
        if not hasattr(cls, "_sorted_bf16_experts"):
            return
        if os.environ.get("RIG_SORT_BF16_MIN"):
            mod._SP_SORTED_BF16_MIN_TOKENS = int(os.environ["RIG_SORT_BF16_MIN"])
        # RIG_SORT_BF16_BLOCK=<routes>: the path's block size (wt-pl9q8), for parts smaller than the judge's.
        if os.environ.get("RIG_SORT_BF16_BLOCK") and hasattr(mod, "_SP_SORTED_BF16_BLOCK"):
            mod._SP_SORTED_BF16_BLOCK = int(os.environ["RIG_SORT_BF16_BLOCK"])
        if os.environ.get("RIG_SORT_BF16"):

            def _sp_pass_sorts(self, num_rows):
                import torch

                return (isinstance(self.experts, mod.MuseSpark1xBf16Experts) and self.experts.use_triton
                        and num_rows >= mod._SP_SORTED_BF16_MIN_TOKENS and not torch.cuda.is_current_stream_capturing())

            cls._sp_pass_sorts = _sp_pass_sorts
        if os.environ.get("RIG_BF16_RANDOM"):
            # RIG_BF16_RANDOM=1: the BF16 experts' weights become N(0, 0.02) (seeded per rank and layer) at the first
            # sorted call: the rig's dummy BF16 weights give outputs the comparison cannot tell apart.
            seeded = set()
            orig_sorted = cls._sorted_bf16_experts

            def _randomized(self, expert_input, routes):
                import torch
                from sglang.srt.runtime_context import get_parallel

                if id(self) not in seeded:
                    seeded.add(id(self))
                    gen = torch.Generator(device=self.experts.gate_up_proj.device).manual_seed(1000 * get_parallel().tp_rank + len(seeded))
                    with torch.no_grad():
                        # (an expert at a time: one fp32 draw of all of them is 4 GiB at 32 experts)
                        for p_ in (self.experts.gate_up_proj, self.experts.down_proj):
                            for e_ in range(p_.shape[0]):
                                p_[e_].copy_(torch.randn(p_.shape[1:], generator=gen, device=p_.device, dtype=torch.float32).mul_(0.02).to(p_.dtype))
                return orig_sorted(self, expert_input, routes)

            cls._sorted_bf16_experts = _randomized
        if os.environ.get("RIG_BF16_SORT_CHECK"):
            orig = cls._sorted_bf16_experts
            _bf16_checks = [0]

            def _sorted_bf16_experts(self, expert_input, routes):
                import torch
                from sglang.srt.runtime_context import get_parallel

                out = orig(self, expert_input, routes)
                if get_parallel().tp_rank == 0:
                    ref = self.experts(expert_input, routes.topk_scores, routes.topk_ids, self.experts.post_expert_norm)
                    a, b = out.float(), ref.float()
                    # One bf16 ulp at the larger magnitude: 8 significand bits.
                    ulp = torch.maximum(a.abs(), b.abs()).clamp_min(1e-30).log2().floor().sub(7).exp2()
                    first, local = self.experts.local_expert_offset, self.experts.num_local_experts
                    n = int(((routes.topk_ids >= first) & (routes.topk_ids < first + local)).sum())
                    _log(f"rig: BF16 sort check: rows {out.shape[0]} routes {n}: equal {float((out == ref).float().mean()):.4f}, "
                         f"max ulp {float(((a - b).abs() / ulp).max()):.2f}, finite {bool(torch.isfinite(a).all())}, "
                         f"mean |value| {float(b.abs().mean()):.3e}")
                    # Is the comparison blind? The dummy model's expert inputs may be degenerate (pl51 read "equal
                    # 1.0000" even with random BF16 weights): describe them, and compare the two paths once more on
                    # N(0, 1) inputs with the same routes (first calls only).
                    _bf16_checks[0] += 1
                    if _bf16_checks[0] <= 6:
                        x = expert_input
                        sample = x[:: max(1, x.shape[0] // 64)].float()
                        _log(f"rig: BF16 sort check input: zero share {float((x == 0).float().mean()):.4f}, distinct values in "
                             f"64 rows {int(torch.unique(sample).numel())} of {sample.numel()}, distinct rows "
                             f"{int(torch.unique(sample, dim=0).shape[0])} of {sample.shape[0]}, mean |x| {float(x.float().abs().mean()):.3e}")
                        gen = torch.Generator(device=x.device).manual_seed(77 + _bf16_checks[0])
                        xr = torch.randn(x.shape, generator=gen, device=x.device, dtype=torch.float32).to(x.dtype)
                        a2 = orig(self, xr, routes).float()
                        b2 = self.experts(xr, routes.topk_scores, routes.topk_ids, self.experts.post_expert_norm).float()
                        ulp2 = torch.maximum(a2.abs(), b2.abs()).clamp_min(1e-30).log2().floor().sub(7).exp2()
                        _log(f"rig: BF16 sort check on N(0, 1) inputs: rows {out.shape[0]} routes {n}: equal {float((a2 == b2).float().mean()):.4f}, "
                             f"max ulp {float(((a2 - b2).abs() / ulp2).max()):.2f}, finite {bool(torch.isfinite(a2).all())}, "
                             f"mean |value| {float(b2.abs().mean()):.3e}")
                return out

            cls._sorted_bf16_experts = _sorted_bf16_experts


if os.environ.get("RIG_LOG_SORTED") == "1":
    # RIG_LOG_SORTED=1 (research/b98): rank 0 logs the rows of every by-expert BF16 call (trees with
    # MuseSpark1xMoE._sorted_bf16_experts) as "rig: BF16 by expert: rows R", without RIG_BF16_SORT_CHECK's second,
    # fused call (whose scratch a full card may not hold). Registered after RIG_BF16_RANDOM's wrapper, so it wraps it.
    @_after_import("sglang.srt.models.muse_spark")
    def _log_sorted(mod):
        cls = mod.MuseSpark1xMoE
        if not hasattr(cls, "_sorted_bf16_experts"):
            return
        orig_logged = cls._sorted_bf16_experts

        def _sorted_bf16_experts(self, expert_input, routes):
            from sglang.srt.runtime_context import get_parallel

            if get_parallel().tp_rank == 0:
                _log(f"rig: BF16 by expert: rows {routes.topk_ids.shape[0]}")
            return orig_logged(self, expert_input, routes)

        cls._sorted_bf16_experts = _sorted_bf16_experts


if os.environ.get("RIG_DEBUG_TAPS") == "1":
    # RIG_DEBUG_TAPS=1 (wt-pl9r / wt-pl9s: per-part taps and tails): rank 0 logs, per layer loop, its flags and what
    # it captured, and per pipelined pass what comes back: the taps' storage and mean |value| over each part's rows.
    # Written for pl44b's failure (draft context of a pass whose first part has no draft rows written as zeros).
    @_after_import("sglang.srt.models.muse_spark")
    def _debug_taps(mod):
        import inspect

        cls = mod.MuseSpark1xModel
        if "taps" not in inspect.signature(cls._forward_layers).parameters:
            return
        orig_layers, orig_pipe = cls._forward_layers, cls._forward_pipelined

        def _forward_layers(self, *a, **kw):
            from sglang.srt.runtime_context import get_parallel

            import torch

            out = orig_layers(self, *a, **kw)
            # (not while a graph is captured: reading a value back is not allowed there)
            if get_parallel().tp_rank == 0 and not torch.cuda.is_current_stream_capturing():
                rows = kw["hidden_states"].shape[0] if "hidden_states" in kw else -1
                aux = out[1]
                _log(f"rig: debug taps: layers over {rows} rows: taps {kw.get('taps', 'default')} tail {kw.get('tail', 'default')} -> "
                     f"captured {len(aux) if isinstance(aux, (list, tuple)) else 'tensor'}"
                     + (f", mean |x| {[round(float(x.float().abs().mean()), 4) for x in aux]}" if isinstance(aux, (list, tuple)) and aux else ""))
            return out

        def _forward_pipelined(self, *a, **kw):
            import torch
            from sglang.srt.runtime_context import get_parallel

            hidden, taps = orig_pipe(self, *a, **kw)
            # RIG_DEBUG_TAPS_QUIET=1: no read-back here (it would hide a missing wait between streams).
            if get_parallel().tp_rank == 0 and os.environ.get("RIG_DEBUG_TAPS_QUIET") != "1":
                batches, plan = kw.get("batches"), kw.get("plan")
                starts = [0]
                for b_ in (batches or [])[:-1]:
                    starts.append(starts[-1] + b_.input_ids.shape[0])
                bounds = list(zip(starts, [*starts[1:], hidden.shape[0]]))
                desc = "None" if taps is None else (f"shape {tuple(taps.shape)} strides {taps.stride()} " + " ".join(
                    f"[{s_}:{e_}] {float(taps[s_:e_].float().abs().mean()):.4f}" for s_, e_ in bounds))
                _log(f"rig: debug taps: pipelined pass of {hidden.shape[0]} rows on stream {torch.cuda.current_stream().cuda_stream:#x}, parts {bounds}, plan {plan}: taps {desc}")
            return hidden, taps

        cls._forward_layers, cls._forward_pipelined = _forward_layers, _forward_pipelined

    @_after_import("sglang.srt.speculative.dflash_worker_v2")
    def _debug_taps_worker(mod):
        # What the draft worker reads per append, in stream order: the means are queued before the append and read
        # back after it, so a value of 0 means the rows were not written yet at that point of the worker's stream.
        cls = next(c for c in vars(mod).values() if isinstance(c, type) and "_append_target_hidden_to_draft_kv_by_loc" in vars(c))
        orig = cls._append_target_hidden_to_draft_kv_by_loc

        def _append(self, **kw):
            import torch
            from sglang.srt.runtime_context import get_parallel

            th = kw.get("target_hidden")
            probe = None
            if get_parallel().tp_rank == 0 and th is not None and th.numel() and th.shape[0] >= 64 and not torch.cuda.is_current_stream_capturing():
                probe = (th.float().abs().mean(), th[:8].float().abs().mean(), th[-8:].float().abs().mean())
            ctx = []
            if probe is not None:
                # the projection's output, and the draft pool's K at the written slots afterwards (layer 0)
                model = self.draft_model
                orig_proj = model.project_target_hidden

                def project(x):
                    y = orig_proj(x)
                    ctx.append((y.float().abs().mean(), tuple(y.shape)))
                    return y

                model.project_target_hidden = project
            try:
                out = orig(self, **kw)
            finally:
                if probe is not None:
                    del model.project_target_hidden
            if probe is not None:
                pool_k = "?"
                try:
                    pool = self.draft_model_runner.token_to_kv_pool
                    loc = kw["cache_loc"].to(torch.int64)
                    kbuf = pool.get_key_buffer(0)
                    pool_k = f"{float(kbuf[loc.to(kbuf.device)].float().abs().mean()):.4f} over slots {int(loc.min())}..{int(loc.max())}"
                except Exception as e:  # rig-only probe
                    pool_k = f"unreadable ({type(e).__name__}: {str(e)[:60]})"
                _log(f"rig: debug taps: worker append of {th.shape[0]} rows on stream {torch.cuda.current_stream().cuda_stream:#x}: mean |target hidden| "
                     f"{float(probe[0]):.4f} (first 8 rows {float(probe[1]):.4f}, last 8 {float(probe[2]):.4f}), contiguous {th.is_contiguous()}, "
                     f"storage offset {th.storage_offset()}; projection {[(round(float(m), 4), shp) for m, shp in ctx]}; draft pool K of layer 0 "
                     f"at the written slots: mean {pool_k}; fused writer {getattr(self, '_use_fused_kv_materialize', None)}")
            return out

        cls._append_target_hidden_to_draft_kv_by_loc = _append


if os.environ.get("RIG_SEED_DRAFT") == "1":
    # RIG_SEED_DRAFT=1: before the drafter's first projection every rank redraws ALL drafter parameters from a
    # generator seeded by the parameter's name (N(0, 0.02); fc.weight is drawn at its whole [hidden, features] shape
    # and cut to the rank's rows if the tree holds a shard). Two trees that lay the fc out differently then hold
    # the same drafter (the dummy loader's values depend on shapes and order: pl67 compared two different ones).
    @_after_import("sglang.srt.models.dflash")
    def _seed_draft(mod):
        import zlib

        cls = mod.DFlashDraftModel
        done = set()

        def seed(model):
            if id(model) in done:
                return
            done.add(id(model))
            import torch
            from sglang.srt.distributed.utils import get_group_rank_size
            from sglang.srt.runtime_context import get_parallel

            rank, size = get_group_rank_size(get_parallel().tp_group)
            hidden = int(model.config.hidden_size)
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if not param.is_floating_point():
                        continue
                    gen = torch.Generator(device=param.device).manual_seed(zlib.crc32(name.encode()))
                    shape = tuple(param.shape)
                    whole = name.endswith("fc.weight") and shape[0] != hidden
                    if whole:
                        shape = (hidden, shape[1])
                    if param.ndim == 2 and shape[0] > 1024:
                        # 1,024 rows at a time, the same draws in every tree (one fp32 draw of the fc is 1.5 GiB)
                        lo = rank * hidden // size if whole else 0
                        for a_ in range(0, shape[0], 1024):
                            block = torch.randn((min(1024, shape[0] - a_), shape[1]), generator=gen, device=param.device, dtype=torch.float32).mul_(0.02)
                            b0, b1 = max(a_, lo), min(a_ + block.shape[0], lo + param.shape[0])
                            if b0 < b1:
                                param[b0 - lo : b1 - lo].copy_(block[b0 - a_ : b1 - a_].to(param.dtype))
                            del block
                        continue
                    draw = torch.randn(shape, generator=gen, device=param.device, dtype=torch.float32).mul_(0.02)
                    param.copy_(draw.to(param.dtype))
                    del draw
            torch.cuda.empty_cache()
            _log(f"rig: drafter parameters redrawn by name on rank {rank} of {size}")

        orig_project = cls.project_target_hidden

        def project_target_hidden(self, target_hidden):
            seed(self)
            return orig_project(self, target_hidden)

        cls.project_target_hidden = project_target_hidden
        if hasattr(cls, "shard_projection"):
            orig_shard = cls.shard_projection

            def shard_projection(self):
                inner = orig_shard(self)
                if inner is None:
                    return None

                def project(x):
                    seed(self)
                    return inner(x)

                return project

            cls.shard_projection = shard_projection


if os.environ.get("RIG_SCHED_TIME") == "1":
    # RIG_SCHED_TIME=1: host time of the scheduler's steps around every eager prefill batch of at least 2,049 rows.
    # One line per such batch: rows, requests, waiting queue; "gap" = wall time from the end of the previous
    # run_batch to the start of this one with its steps (wall / thread CPU ms); "pre" = run_batch start to the
    # model's forward, "fwd" = the forward (launches), "post" = forward end to run_batch end; "drained" = whether
    # the previous batch's GPU work had finished when this forward started (event query: the GPU sat idle).
    import time as _st_time

    _ST = {"end": None, "steps": {}, "fwd": None, "ev": None, "drained": None}

    def _st_wrap(cls, name):
        orig = getattr(cls, name)

        def timed(self, *args, **kwargs):
            w0, c0 = _st_time.perf_counter(), _st_time.thread_time()
            try:
                return orig(self, *args, **kwargs)
            finally:
                acc = _ST["steps"].setdefault(name, [0.0, 0.0])
                acc[0] += _st_time.perf_counter() - w0
                acc[1] += _st_time.thread_time() - c0

        setattr(cls, name, timed)

    @_after_import("sglang.srt.models.muse_spark")
    def _st_model(mod):
        orig = mod.MuseSpark1xModel.forward

        def forward(self, input_ids, positions, forward_batch, input_embeds=None):
            import torch

            ev = _ST["ev"]
            _ST["drained"] = None if ev is None else bool(ev.query())
            t0 = _st_time.perf_counter()
            try:
                return orig(self, input_ids, positions, forward_batch, input_embeds)
            finally:
                _ST["fwd"] = (t0, _st_time.perf_counter())

        mod.MuseSpark1xModel.forward = forward

    @_after_import("sglang.srt.managers.scheduler")
    def _st_sched(mod):
        cls = mod.Scheduler
        for name in ("ingest_requests", "get_next_batch_to_run", "process_batch_result", "launch_batch_sample_if_needed"):
            if hasattr(cls, name):
                _st_wrap(cls, name)
        orig_run = cls.run_batch

        def run_batch(self, batch, *args, **kwargs):
            import torch

            w0, c0 = _st_time.perf_counter(), _st_time.thread_time()
            steps, _ST["steps"] = _ST["steps"], {}
            _ST["fwd"] = None
            try:
                return orig_run(self, batch, *args, **kwargs)
            finally:
                w1, c1 = _st_time.perf_counter(), _st_time.thread_time()
                try:
                    extend = batch.forward_mode.is_extend()
                    rows = int(batch.extend_num_tokens or 0) if extend else 0
                except Exception:
                    extend, rows = False, 0
                if extend and rows >= 2049:
                    gap = None if _ST["end"] is None else 1e3 * (w0 - _ST["end"])
                    fwd = _ST["fwd"]
                    parts = " ".join(f"{k}={1e3 * v[0]:.2f}/{1e3 * v[1]:.2f}" for k, v in steps.items())
                    if fwd is None:
                        split = "no model forward"
                    else:
                        split = f"pre {1e3 * (fwd[0] - w0):.2f} fwd {1e3 * (fwd[1] - fwd[0]):.2f} post {1e3 * (w1 - fwd[1]):.2f}"
                    _log(
                        f"rig: sched rows {rows} reqs {len(batch.reqs)} queue {len(self.waiting_queue)} "
                        f"gap {'-' if gap is None else f'{gap:.2f}'} ms [{parts}] run {1e3 * (w1 - w0):.2f}/{1e3 * (c1 - c0):.2f} "
                        f"({split}) drained {_ST['drained']}"
                    )
                _ST["end"] = w1
                _ST["ev"] = torch.cuda.current_stream().record_event()

        cls.run_batch = run_batch


if os.environ.get("RIG_SPEC_SYNC_CHECK"):
    # RIG_SPEC_SYNC_CHECK=1 (b104, Nov 18; run with SGLANG_SPEC_TP_SYNC=all): every speculative decision that TP rank 0
    # broadcasts (SpecTpSync.sync) is checked on every other rank: the rank keeps its own value, lets the broadcast
    # overwrite it, and compares the two bitwise, per site. The drafter's proposals of every verify step are checked
    # the same way through a 4-int64 digest (count, sum t*i, sum t*t, sum t*i*i) broadcast from rank 0 for the check
    # only (site "draft-token-digest"). Every rank logs "rig: spec sync check rank R: site=calls/mismatches ..." every
    # RIG_SPEC_SYNC_LOG (500) checked calls and at every mismatch, and the first mismatch of a site in full (shapes,
    # dtype, first differing flat index, both values). Calls during a CUDA graph capture are counted, not compared.
    _SSC = {"n": 0, "stats": {}, "captured": 0, "every": int(os.environ.get("RIG_SPEC_SYNC_LOG", "500"))}

    def _ssc_note(rank, site, local, ref):
        import torch

        a, b = local.reshape(-1), ref.reshape(-1)
        same = a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        st = _SSC["stats"].setdefault(site, [0, 0])
        st[0] += 1
        _SSC["n"] += 1
        if not same:
            st[1] += 1
            if st[1] == 1:
                idx = int((a != b).nonzero()[0]) if a.shape == b.shape and bool((a != b).any()) else -1
                _log(f"rig: spec sync check rank {rank}: MISMATCH site {site} shape {tuple(local.shape)} vs "
                     f"{tuple(ref.shape)} dtype {local.dtype} first index {idx} local "
                     f"{a[idx].item() if idx >= 0 else '-'} rank0 {b[idx].item() if idx >= 0 else '-'}")
        if not same or _SSC["n"] % _SSC["every"] == 0:
            _log(f"rig: spec sync check rank {rank}: "
                 + " ".join(f"{k}={v[0]}/{v[1]}" for k, v in sorted(_SSC["stats"].items()))
                 + f" captured={_SSC['captured']}")

    @_after_import("sglang.srt.speculative.spec_tp_sync")
    def _spec_sync_check(mod):
        orig = mod.SpecTpSync.sync

        def sync(self, site, values):
            import torch

            rank = self._tp_group.rank_in_group
            if site not in self._sites or rank == 0:
                return orig(self, site, values)
            if torch.cuda.is_current_stream_capturing():
                _SSC["captured"] += 1
                return orig(self, site, values)
            local = values.clone()
            out = orig(self, site, values)
            _ssc_note(rank, site.slug, local, out)
            return out

        mod.SpecTpSync.sync = sync

    @_after_import("sglang.srt.speculative.dflash_info")
    def _spec_sync_drafts(mod):
        cls = mod.DFlashVerifyInput
        orig = cls.prepare_for_verify

        def prepare_for_verify(self, *a, **kw):
            import torch

            from sglang.srt.runtime_context import get_parallel

            tp = get_parallel().tp_group
            if tp.world_size > 1 and not torch.cuda.is_current_stream_capturing():
                t = self.draft_token.reshape(-1).to(torch.int64)
                i = torch.arange(1, t.numel() + 1, device=t.device, dtype=torch.int64)
                digest = torch.stack([
                    torch.tensor(t.numel(), device=t.device, dtype=torch.int64),
                    (t * i).sum(), (t * t).sum(), (t * i * i).sum()])
                local = digest.clone()
                tp.broadcast(digest, src=0)
                if tp.rank_in_group != 0:
                    _ssc_note(tp.rank_in_group, "draft-token-digest", local, digest)
            return orig(self, *a, **kw)

        cls.prepare_for_verify = prepare_for_verify


# Last: every shim above has registered its patches by now.
if _PATCHES or _SOURCE_PATCHES:
    sys.meta_path.insert(0, _Finder())
