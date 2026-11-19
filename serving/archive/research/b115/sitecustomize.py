"""b115 copy of rig/replay/sitecustomize.py. Added (b115): CandidateSelector.sample_path is wrapped to copy its
inputs (candidate_ids, scores = the selector lattice) into static buffers replay.LAT, allocated when the worker
builds its _SelectorDraftSampler (before the draft CUDA graph capture, so the copy is captured too).

Rig-only runtime shims for the DFLASH replay target (see replay.py). Loaded by every Python
process when rig/replay is on PYTHONPATH; inert unless RIG_REPLAY=1. Nothing in the SGLang tree is
edited. What the shims change, all for the target model only:

  1. MuseSpark1xModel is built with hollow decoder layers (no attention / MoE weights; the config
     still says 62 layers, so the KV pool, SWA layout and DFLASH layer-id checks are the real ones).
     With --load-format dummy the rest is randomly initialised; the checkpoint's embed_tokens,
     lm_head and final norm are then copied in (the drafter borrows the target's embedding and head).
  2. MuseSparkForConditionalGeneration.forward (and MuseSparkTextForCausalLM.forward) become a
     lookup into the recorded turn (replay.fake_forward).
  3. The target worker captures no decode CUDA graph (its forward does host-side lookups); the
     draft worker's graphs are captured as usual.
  4. dflash_worker_v2: one line rewritten at import so a hook sees (and may replace) the 7 drafts
     right before the verify input is built:
        verify_input_ids = draft_tokens.reshape(-1)
     -> verify_input_ids = _rig_draft_hook(self, batch, draft_tokens, prefix_lens).reshape(-1)
     and forward_batch_generation is wrapped to read the step's commit lengths for the log.
"""

import importlib.abc
import importlib.machinery
import os
import sys

_PATCHES = {}
_SOURCE_PATCHES = {}


def _log(msg):
    sys.stderr.write(f"[rig-replay-shim pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


def _after_import(modname):
    def deco(fn):
        _PATCHES[modname] = fn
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
        for old, new in self._edits:
            if src.count(old) != 1:
                raise RuntimeError(f"rig replay shim: expected exactly one {old!r} in {self.path}")
            src = src.replace(old, new)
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


class _StockExtensionFinder(importlib.abc.MetaPathFinder):
    """Serve the image's prebuilt Rust/PyO3 extensions to a git checkout run from PYTHONPATH
    (a checkout has no .so files). Only used when the module is absent from that tree.
    Same idea as rig/shim/sitecustomize.py."""

    def __init__(self, stock_python_dir):
        import glob

        self._so = {}
        for path in glob.glob(os.path.join(stock_python_dir, "sglang", "**", "*.so"), recursive=True):
            rel = os.path.relpath(path, stock_python_dir)
            self._so[rel.split(".")[0].replace(os.sep, ".")] = path

    def find_spec(self, fullname, path, target=None):
        import importlib.util

        stock = self._so.get(fullname)
        if stock is None or importlib.machinery.PathFinder.find_spec(fullname, path) is not None:
            return None
        _log(f"using stock extension {stock}")
        return importlib.util.spec_from_file_location(fullname, stock)


if os.environ.get("RIG_STOCK_EXT_DIR"):
    sys.meta_path.append(_StockExtensionFinder(os.environ["RIG_STOCK_EXT_DIR"]))

if os.environ.get("RIG_REPLAY") == "1":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    _SOURCE_PATCHES["sglang.srt.speculative.dflash_worker_v2"] = [
        (
            "        verify_input_ids = draft_tokens.reshape(-1)\n",
            "        verify_input_ids = _rig_draft_hook(self, batch, draft_tokens, prefix_lens).reshape(-1)\n",
        ),
    ]

    @_after_import("sglang.srt.speculative.dflash_worker_v2")
    def _dflash(mod):
        import replay

        mod._rig_draft_hook = replay.draft_hook
        cls = mod.DFlashWorkerV2
        orig = cls.forward_batch_generation

        def forward_batch_generation(self, batch, *args, **kwargs):
            out = orig(self, batch, *args, **kwargs)
            if replay.REG.pending:
                replay.after_step(out)
            return out

        cls.forward_batch_generation = forward_batch_generation
        _log("dflash_worker_v2: draft hook + commit logger installed")

        sampler_cls = mod._SelectorDraftSampler
        orig_sampler_init = sampler_cls.__init__

        def sampler_init(self, *, draft_model, block_size, max_bs, device, sampling_enabled):
            orig_sampler_init(self, draft_model=draft_model, block_size=block_size, max_bs=max_bs,
                              device=device, sampling_enabled=sampling_enabled)
            replay.alloc_lat(max(int(max_bs), 64), int(block_size) - 1, self.selector.top_k, device)

        sampler_cls.__init__ = sampler_init
        _log("dflash_worker_v2: _SelectorDraftSampler allocates the b115 lattice buffers")

    @_after_import("sglang.srt.models.dflash")
    def _dflash_model(mod):
        import torch

        import replay

        sel = mod.CandidateSelector
        orig_sample_path = sel.sample_path

        def sample_path(self, *, candidate_ids, scores, **kwargs):
            b = int(candidate_ids.shape[0])
            if replay.LAT is None and not torch.cuda.is_current_stream_capturing():
                replay.alloc_lat(64, int(candidate_ids.shape[1]), int(candidate_ids.shape[2]), candidate_ids.device)
            lat = replay.LAT
            if lat is not None and b <= lat["cand"].shape[0]:
                lat["cand"][:b].copy_(candidate_ids)
                lat["scores"][:b].copy_(scores)
            return orig_sample_path(self, candidate_ids=candidate_ids, scores=scores, **kwargs)

        sel.sample_path = sample_path
        _log("models.dflash: CandidateSelector.sample_path copies its lattice to replay.LAT (b115)")

    @_after_import("sglang.srt.models.muse_spark")
    def _muse(mod):
        import torch
        from torch import nn

        import replay

        class _HollowDecoderLayer(nn.Module):
            """Stands in for MuseSpark1xDecoderLayer; never called (the forward is replayed)."""

            def __init__(self, config, layer_idx, nvfp4_checkpoint, prefix, quant_config=None):
                super().__init__()
                self.layer_idx = layer_idx
                self.operator_dtype = config.dtype
                self.is_moe_layer = False
                self.post_attention_residual_gate = None
                self.post_feedforward_residual_gate = None

            def bind_next_pre_attn_norm(self, next_pre_attn_norm):
                pass

            def forward(self, *args, **kwargs):
                raise RuntimeError("replay target: hollow decoder layer called")

        cls = mod.MuseSpark1xModel
        orig_init = cls.__init__

        def __init__(self, config, quant_config, prefix):
            g = mod.__dict__
            saved = g["MuseSpark1xDecoderLayer"]
            g["MuseSpark1xDecoderLayer"] = _HollowDecoderLayer
            try:
                orig_init(self, config, quant_config, prefix)
            finally:
                g["MuseSpark1xDecoderLayer"] = saved
            _log(f"MuseSpark1xModel built with {len(self.layers)} hollow decoder layers")

        cls.__init__ = __init__
        mod.MuseSparkTextForCausalLM.forward = torch.no_grad()(replay.fake_forward)
        if hasattr(mod.MuseSparkTextForCausalLM, "prepare_before_cuda_graph_capture"):
            # b115: snap-PL9q12 pre-builds the routing / qk-norm kernels of every decoder layer before
            # capture; the hollow layers have none (the target forward is replayed).
            mod.MuseSparkTextForCausalLM.prepare_before_cuda_graph_capture = lambda self, model_runner: None
            _log("MuseSparkTextForCausalLM.prepare_before_cuda_graph_capture -> no-op (hollow layers)")

    @_after_import("sglang.srt.models.muse_spark_omni")
    def _omni(mod):
        import torch

        import replay

        mod.MuseSparkForConditionalGeneration.forward = torch.no_grad()(replay.fake_forward)
        _log("MuseSparkForConditionalGeneration.forward -> replay.fake_forward")

    @_after_import("sglang.srt.model_loader.loader")
    def _loader(mod):
        import replay

        orig = mod.DummyModelLoader.load_model

        def load_model(self, *args, **kwargs):
            model = orig(self, *args, **kwargs)
            if type(model).__name__.startswith("MuseSpark"):
                replay.load_real_target_tensors(model)
            return model

        mod.DummyModelLoader.load_model = load_model

    @_after_import("sglang.srt.model_executor.model_runner")
    def _model_runner(mod):
        import replay

        cls = mod.ModelRunner
        orig = cls.forward

        def forward(self, forward_batch, *args, **kwargs):
            out = orig(self, forward_batch, *args, **kwargs)
            if self.is_draft_worker:
                replay.REG.last_draft_graph = bool(getattr(out, "can_run_graph", False))
            return out

        cls.forward = forward

    @_after_import("sglang.srt.managers.tp_worker")
    def _tp_worker(mod):
        cls = mod.TpModelWorker
        orig = cls.init_cuda_graphs

        def init_cuda_graphs(self, capture_decode_cuda_graph: bool = True):
            if not self.model_runner.is_draft_worker:
                _log("target worker: decode CUDA graph capture skipped (replayed forward)")
                capture_decode_cuda_graph = False
            return orig(self, capture_decode_cuda_graph=capture_decode_cuda_graph)

        cls.init_cuda_graphs = init_cuda_graphs

    sys.meta_path.insert(0, _Finder())
