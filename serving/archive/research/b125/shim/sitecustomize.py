"""b125 rig-only wrapper shim (main thread, Nov 19): runs research/b119/shim/sitecustomize.py unchanged (per-rank draft
dumps, B119_DRAFTS), then adds one opt-in hook:

  B125_SCORES=<dir>  EVERY TP rank records, at every verify step, a digest of every draft graph's lattice buffer (the
                     float scores the lookup's confidence gates read; one buffer per captured graph key) to
                     <dir>/rank<r>.txt, one line per step: "<step> <bs> <n buffers> <blake2b-16 of all buffers' raw
                     bytes> <blake2b-16 of the rows [:bs] of the smallest buffer that fits bs>". Two ranks whose
                     lines are equal read bit-identical scores. Question answered: are the lattice scores
                     bit-identical across TP ranks (audit finding R1 of research/b126/AUDIT-PL9q26-full.md)?
"""
import os

_B119_SHIM = "/work/serving/research/b119/shim/sitecustomize.py"
exec(compile(open(_B119_SHIM).read(), _B119_SHIM, "exec"))

if os.environ.get("B125_SCORES"):
    _B125_DIR = os.environ["B125_SCORES"]
    _b125_state = {"n": 0, "bufs": []}

    @_after_import("sglang.srt.speculative.dflash_worker_v2")  # noqa: F821 (defined by the rig shim)
    def _b125_scores(mod):
        import hashlib

        cls = mod.DFlashWorkerV2
        orig_capture = cls._capture_lookup
        orig_accept = cls._accept_block

        def _capture_lookup(self, runner, output, batch, num_tokens):
            res = orig_capture(self, runner, output, batch, num_tokens)
            _b125_state["bufs"].append(output._dflash_lookup_scores)
            return res

        def _accept_block(self, **kw):
            res = orig_accept(self, **kw)
            try:
                f = _b125_state.get("f")
                if f is None:
                    from sglang.srt.runtime_context import get_parallel

                    os.makedirs(_B125_DIR, exist_ok=True)
                    f = open(os.path.join(_B125_DIR, f"rank{get_parallel().tp_rank}.txt"), "a")
                    _b125_state["f"] = f
                bs = int(kw["bs"])
                bufs = _b125_state["bufs"]
                h_all = hashlib.blake2b(digest_size=8)
                fit = None
                for t in bufs:
                    h_all.update(t.detach().contiguous().cpu().numpy().tobytes())
                    if t.shape[0] >= bs and (fit is None or t.shape[0] < fit.shape[0]):
                        fit = t
                h_fit = hashlib.blake2b(digest_size=8)
                if fit is not None:
                    h_fit.update(fit[:bs].detach().contiguous().cpu().numpy().tobytes())
                f.write(f"{_b125_state['n']} {bs} {len(bufs)} {h_all.hexdigest()} {h_fit.hexdigest()}\n")
                f.flush()
            except Exception as e:  # never disturb the run
                _log(f"B125_SCORES failed at step {_b125_state['n']}: {e!r}")  # noqa: F821
            _b125_state["n"] += 1
            return res

        cls._capture_lookup = _capture_lookup
        cls._accept_block = _accept_block
        _log(f"B125_SCORES: recording lattice digests to {_B125_DIR}")  # noqa: F821

    if not any(isinstance(f, _Finder) for f in sys.meta_path):  # noqa: F821
        sys.meta_path.insert(0, _Finder())  # noqa: F821
