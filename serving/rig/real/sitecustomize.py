"""Rig-only runtime shims for running the real Muse Spark Open checkpoint on one H100 with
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


if os.environ.get("RIG_PAGER_MODEL"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
            is_decode = forward_batch.forward_mode.is_decode()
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

    sys.meta_path.insert(0, _Finder())
