"""b117 SPEC variant of rig/real/sitecustomize.py: the paged real Muse Spark target WITH DFLASH speculative
decoding (real drafter), for real-model A/B runs of drafting changes. Rig-only; nothing in the tree is edited.
Differences from rig/real/sitecustomize.py (otherwise a verbatim copy):
  - pager / recorder modules come from /work/serving/rig/real (this dir only holds the shim);
  - TARGET_VERIFY forwards count as decode (GPU expert LRU kept, stats every N steps), not as prefill;
  - the load_model hook finalizes the pager only for the Muse target (the DFLASH drafter loads untouched);
  - the TARGET worker skips decode CUDA graph capture (the paged forward does host I/O); the draft worker
    captures its graphs as usual (launch WITHOUT --disable-decode-cuda-graph);
  - RIG_STOCK_EXT_DIR: the image's prebuilt .so extensions for a git checkout on PYTHONPATH (as rig/replay).

Original notes:
Rig-only runtime shims for running the real Muse Spark Open checkpoint on one H100 with
expert paging. Loaded by every Python process when rig/real is on PYTHONPATH; inert
unless RIG_PAGER_MODEL is set. Nothing in the SGLang tree is edited.

  RIG_PAGER_MODEL=<checkpoint dir>  enable the pager (see pager.py)
  RIG_PAGER_THREADS=16              read threads
  RIG_PAGER_TIMING=1                synchronize around each stage for the time breakdown
  RIG_RECORD_DIR=<dir>              record requests whose rid is rec::<run>::<conv>::<turn>
  RIG_PACK_DIR=<dir>                processed-expert store (pager.build_pack); used for complete layers
  RIG_BUILD_PACK=1                  fill the store at startup (one pass over all NVFP4 experts)
  RIG_SELFTEST=<json>               run selftest.py inside the server after load
  RIG_STATS_EVERY=16                log pager stats every N decode steps
"""

import importlib.abc
import importlib.machinery
import os
import sys
import time

_PATCHES = {}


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


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        fn = _PATCHES.get(fullname)
        if fn is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PatchingLoader(spec.loader, fn)
        return spec


def _log(msg):
    sys.stderr.write(f"[rig-real pid={os.getpid()}] {msg}\n")
    sys.stderr.flush()


BYPASS = [False]  # selftest builds stock reference modules with this set


class _StockExtensionFinder(importlib.abc.MetaPathFinder):
    """Serve the image's prebuilt Rust/PyO3 extensions to a git checkout run from PYTHONPATH
    (a checkout has no .so files). Only used when the module is absent from that tree (copied from rig/replay)."""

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


if os.environ.get("RIG_PAGER_MODEL"):
    sys.path.insert(0, "/work/serving/rig/real")  # pager.py, recorder.py, selftest.py

    @_after_import("sglang.srt.layers.muse_spark.muse_spark_fp4_moe")
    def _fp4(mod):
        import pager as P

        cls = mod.MuseSpark1xFp4Experts
        orig_init, orig_forward = cls.__init__, cls.forward

        def __init__(self, **kw):
            if BYPASS[0]:
                return orig_init(self, **kw)
            kw["num_local_experts"] = P.K
            kw["local_expert_offset"] = 0
            orig_init(self, **kw)
            P.get_pager().adopt_fp4(self)

        def forward(self, hidden_states, topk_scores, topk_ids, *args, **kwargs):
            pg = P.PAGER
            if getattr(self, "_rig_paged", None) and pg is not None and pg.finalized:
                return pg.run_layer(
                    self, "fp4", orig_forward, (hidden_states, topk_scores, topk_ids, *args), kwargs, topk_ids
                )
            return orig_forward(self, hidden_states, topk_scores, topk_ids, *args, **kwargs)

        cls.__init__, cls.forward = __init__, forward
        cls._rig_orig_forward = orig_forward
        _log("patched MuseSpark1xFp4Experts")

    @_after_import("sglang.srt.layers.muse_spark.muse_spark_bf16_moe")
    def _bf16(mod):
        import pager as P

        cls = mod.MuseSpark1xBf16Experts
        orig_init, orig_forward = cls.__init__, cls.forward

        def __init__(self, **kw):
            if BYPASS[0]:
                return orig_init(self, **kw)
            kw["num_local_experts"] = P.K
            kw["local_expert_offset"] = 0
            orig_init(self, **kw)
            P.get_pager().adopt_bf16(self)

        def forward(self, hidden_states, topk_scores, topk_ids, *args, **kwargs):
            pg = P.PAGER
            if getattr(self, "_rig_paged", None) and pg is not None and pg.finalized:
                return pg.run_layer(
                    self, "bf16", orig_forward, (hidden_states, topk_scores, topk_ids, *args), kwargs, topk_ids
                )
            return orig_forward(self, hidden_states, topk_scores, topk_ids, *args, **kwargs)

        cls.__init__, cls.forward = __init__, forward
        cls._rig_orig_forward = orig_forward
        _log("patched MuseSpark1xBf16Experts")

    @_after_import("sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe")
    def _nvfp4(mod):
        import pager as P

        cls = mod.MuseSparkNvFp4FusedMoEMethod
        orig = cls.process_weights_after_loading

        def process_weights_after_loading(self, layer):
            if getattr(layer, "_rig_paged", None) == "fp4":
                return P.get_pager().process_fp4_layer(self, layer, orig)
            return orig(self, layer)

        cls.process_weights_after_loading = process_weights_after_loading

    @_after_import("sglang.srt.model_loader.loader")
    def _loader(mod):
        import pager as P

        def filtered_iterator(hf_weights_files, *args, **kwargs):
            """Dense tensors only; the expert stacks stay on disk for the pager."""
            from collections import deque
            from concurrent.futures import ThreadPoolExecutor

            from safetensors import safe_open

            def load(path):
                out, skipped = [], 0
                with safe_open(path, framework="pt", device="cpu") as f:
                    for k in f.keys():
                        if P.is_expert_tensor(k):
                            skipped += 1
                        else:
                            out.append((k, f.get_tensor(k)))
                return out, skipped

            t0 = time.time()
            n_skip = n_keep = 0
            files = sorted(hf_weights_files)
            with ThreadPoolExecutor(8) as ex:
                window = deque()
                it = iter(files)
                for p in it:
                    window.append(ex.submit(load, p))
                    if len(window) >= 8:
                        break
                while window:
                    out, skipped = window.popleft().result()
                    nxt = next(it, None)
                    if nxt is not None:
                        window.append(ex.submit(load, nxt))
                    n_skip += skipped
                    n_keep += len(out)
                    yield from out
            _log(f"dense load: {n_keep} tensors read, {n_skip} expert tensors left on disk, {time.time() - t0:.1f}s")

        mod.buffered_multi_thread_safetensors_weights_iterator = filtered_iterator
        mod.safetensors_weights_iterator = filtered_iterator

        orig_load_model = mod.DefaultModelLoader.load_model

        def load_model(self, *args, **kwargs):
            t0 = time.time()
            model = orig_load_model(self, *args, **kwargs)
            if not type(model).__name__.startswith("MuseSpark"):
                _log(f"load_model: {type(model).__name__} loaded without the pager (draft model)")
                return model
            pg = P.get_pager()
            pg.finalize(model)
            if pg.pack_dir and os.environ.get("RIG_BUILD_PACK") == "1":
                tb = time.time()
                pg.build_pack()
                pg.stats.reset()
                _log(f"pack built in {time.time() - tb:.0f}s")
            _setup_recording(model, pg)
            _log(f"model loaded + pager finalized in {time.time() - t0:.1f}s")
            if os.environ.get("RIG_SELFTEST"):
                import selftest

                selftest.run(model, pg, os.environ["RIG_SELFTEST"])
            if pg.gpu_cache is not None:  # KV sizing happens after load; decode re-allocates it
                pg.gpu_cache.release()
            return model

        mod.DefaultModelLoader.load_model = load_model

    def _setup_recording(model, pg):
        import pager as P

        lm = model.model.language_model
        if os.environ.get("RIG_RECORD_DIR"):
            import recorder as R

            pg.recorder = R.Recorder(os.environ["RIG_RECORD_DIR"], R.build_meta())
            lm.layers_to_capture = list(R.TAP_LAYERS)
            lm._rig_strip_aux = True
            pg.forward_hook = pg.recorder.add_routing
            P.log(f"recording enabled -> {os.environ['RIG_RECORD_DIR']} taps {R.TAP_LAYERS}")

    @_after_import("sglang.srt.models.muse_spark")
    def _muse(mod):
        import pager as P

        cls = mod.MuseSpark1xModel
        orig_forward = cls.forward
        every = int(os.environ.get("RIG_STATS_EVERY", "16"))
        state = {"decode_steps": 0}

        def forward(self, input_ids, positions, forward_batch, input_embeds=None):
            pg = P.PAGER
            if pg is None or not pg.finalized:
                return orig_forward(self, input_ids, positions, forward_batch, input_embeds)
            rec = pg.recorder
            if rec is not None:
                rec.begin_forward(forward_batch)
            mode = forward_batch.forward_mode
            is_decode = mode.is_decode() or mode.is_target_verify()  # b117: a verify step is a decode step
            if not is_decode and pg.gpu_cache is not None:
                pg.gpu_cache.release()  # prefill activations need that memory from layer 0 on
            if not is_decode or state["decode_steps"] % every == 0:
                pg.stats.reset()
            t0 = time.perf_counter()
            res = orig_forward(self, input_ids, positions, forward_batch, input_embeds)
            aux = None
            if isinstance(res, tuple) and getattr(self, "_rig_strip_aux", False):
                res, aux = res
            if rec is not None and aux is not None:
                rec.end_forward(aux)
            T = int(forward_batch.input_ids.shape[0]) if forward_batch.input_ids is not None else -1
            if is_decode:
                state["decode_steps"] += 1
                if state["decode_steps"] % every == 0:
                    torch_sync()
                    P.log(f"decode x{every} (last T={T}): {pg.stats.snapshot()}")
            else:
                torch_sync()
                state["decode_steps"] = 0
                P.log(f"extend T={T} forward {time.perf_counter() - t0:.1f}s: {pg.stats.snapshot()}")
            return res

        cls.forward = forward

    def torch_sync():
        import torch

        torch.cuda.synchronize()

    @_after_import("sglang.srt.managers.scheduler_components.batch_result_processor")
    def _brp(mod):
        import pager as P

        orig = mod.release_kv_cache

        def release_kv_cache(req, tree_cache, *, checkpoint):
            pg = P.PAGER
            if pg is not None and pg.recorder is not None and req.finished():
                try:
                    pg.recorder.finish(req)
                except Exception as e:  # noqa: BLE001
                    P.log(f"recorder.finish failed for {req.rid}: {e!r}")
            return orig(req, tree_cache, checkpoint=checkpoint)

        mod.release_kv_cache = release_kv_cache

    @_after_import("sglang.srt.managers.tp_worker")
    def _tp_worker(mod):
        cls = mod.TpModelWorker
        orig = cls.init_cuda_graphs

        def init_cuda_graphs(self, capture_decode_cuda_graph: bool = True):
            if not self.model_runner.is_draft_worker:
                _log("target worker: decode/verify CUDA graph capture skipped (paged forward does host I/O)")
                capture_decode_cuda_graph = False
            else:
                _log(f"draft worker: init_cuda_graphs(capture_decode_cuda_graph={capture_decode_cuda_graph})")
            return orig(self, capture_decode_cuda_graph=capture_decode_cuda_graph)

        cls.init_cuda_graphs = init_cuda_graphs

    if os.environ.get("RIG_DUMP_ACCEPT"):
        # main thread, Nov 19: per-verify-step dump (candidates, the target's top-3 per block row, accept / commit /
        # bonus / out tokens, prefix lens) as JSON lines. Rig-only debugging of an ON-v-OFF reply difference.
        @_after_import("sglang.srt.speculative.dflash_worker_v2")
        def _dflash_dump(mod):
            import json

            import torch

            path = os.environ["RIG_DUMP_ACCEPT"]
            cls = mod.DFlashWorkerV2
            orig = cls._accept_block
            state = {"n": 0}

            def _accept_block(self, **kw):
                res = orig(self, **kw)
                try:
                    accept_len, commit_lens, bonus, out_tokens, _ = res
                    bs = int(kw["bs"])
                    block = int(self.block_size)
                    rec = {
                        "step": state["n"],
                        "t": round(time.time(), 3),
                        "bs": bs,
                        "rows": kw_rows(self),
                        "prefix": kw["prefix_lens"].view(-1)[:bs].tolist(),
                        "cand": kw["candidates"].view(bs, block).tolist(),
                        "accept": accept_len.view(-1)[:bs].tolist(),
                        "commit": commit_lens.view(-1)[:bs].tolist(),
                        "bonus": bonus.view(-1)[:bs].tolist(),
                        "out": out_tokens.view(bs, -1)[:, :block].tolist(),
                    }
                    lg = kw.get("next_token_logits")
                    if lg is not None:
                        lg = lg.view(bs, block, -1).float()
                        top = torch.topk(lg, 3, dim=-1)
                        lz = torch.logsumexp(lg, dim=-1, keepdim=True)
                        rec["top_ids"] = top.indices.tolist()
                        rec["top_lp"] = [[[round(v, 4) for v in r] for r in b] for b in (top.values - lz).tolist()]
                        cand_next = kw["candidates"].view(bs, block)[:, 1:].long()
                        cl = torch.gather(lg[:, :-1, :], 2, cand_next.unsqueeze(-1)).squeeze(-1) - lz[:, :-1, 0]
                        rec["cand_lp"] = [[round(v, 4) for v in r] for r in cl.tolist()]
                    sc = getattr(getattr(self, "_draft_sampler", None), "lookup_scores", None)
                    if sc is not None:
                        rec["scores_shape"] = list(sc.shape)
                    with open(path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                except Exception as e:  # never disturb the run
                    _log(f"RIG_DUMP_ACCEPT failed at step {state['n']}: {e!r}")
                state["n"] += 1
                return res

            def kw_rows(self):
                return None

            cls._accept_block = _accept_block
            _log(f"RIG_DUMP_ACCEPT: dumping verify steps to {path}")

    sys.meta_path.insert(0, _Finder())
