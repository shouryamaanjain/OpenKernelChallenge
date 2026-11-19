"""b125 rig-only wrapper shim, version 2 (main thread, Nov 19 21:55): like research/b125/shim/sitecustomize.py, but the
B125_SCORES hook records ONE DIGEST PER captured lattice buffer at every verify step (version 1 hashed all buffers
together and a "fit" buffer that turned out not to be the replayed one). The buffer a step's graph replay rewrote is
the one whose digest changed since the previous step: cmp_scores2.py compares exactly those across ranks.
  <dir>/rank<r>.txt   one line per step: "<step> <bs> <n> <d0> <d1> ... <d(n-1)>" (blake2b-8 of each buffer's bytes)
  <dir>/rank<r>.meta  one line per buffer: "<index> <captured bs> <num_tokens> <shape> <data_ptr>"
"""
import os

_B119_SHIM = "/work/serving/research/b119/shim/sitecustomize.py"
exec(compile(open(_B119_SHIM).read(), _B119_SHIM, "exec"))

if os.environ.get("B125_SCORES"):
    _B125_DIR = os.environ["B125_SCORES"]
    _b125_state = {"n": 0, "bufs": [], "meta": []}

    @_after_import("sglang.srt.speculative.dflash_worker_v2")  # noqa: F821 (defined by the rig shim)
    def _b125_scores(mod):
        import hashlib

        cls = mod.DFlashWorkerV2
        orig_capture = cls._capture_lookup
        orig_accept = cls._accept_block

        def _capture_lookup(self, runner, output, batch, num_tokens):
            res = orig_capture(self, runner, output, batch, num_tokens)
            t = output._dflash_lookup_scores
            _b125_state["meta"].append(f"{len(_b125_state['bufs'])} {len(batch.req_pool_indices)} {int(num_tokens)} {tuple(t.shape)} {t.data_ptr()}")
            _b125_state["bufs"].append(t)
            return res

        def _accept_block(self, **kw):
            res = orig_accept(self, **kw)
            try:
                f = _b125_state.get("f")
                if f is None:
                    from sglang.srt.runtime_context import get_parallel

                    os.makedirs(_B125_DIR, exist_ok=True)
                    rank = get_parallel().tp_rank
                    f = open(os.path.join(_B125_DIR, f"rank{rank}.txt"), "a")
                    _b125_state["f"] = f
                    with open(os.path.join(_B125_DIR, f"rank{rank}.meta"), "w") as m:
                        m.write("\n".join(_b125_state["meta"]) + "\n")
                bs = int(kw["bs"])
                ds = [hashlib.blake2b(t.detach().contiguous().cpu().numpy().tobytes(), digest_size=8).hexdigest() for t in _b125_state["bufs"]]
                f.write(f"{_b125_state['n']} {bs} {len(ds)} {' '.join(ds)}\n")
                f.flush()
            except Exception as e:  # never disturb the run
                _log(f"B125_SCORES failed at step {_b125_state['n']}: {e!r}")  # noqa: F821
            _b125_state["n"] += 1
            return res

        cls._capture_lookup = _capture_lookup
        cls._accept_block = _accept_block
        _log(f"B125_SCORES: recording per-buffer lattice digests to {_B125_DIR}")  # noqa: F821

    if not any(isinstance(f, _Finder) for f in sys.meta_path):  # noqa: F821
        sys.meta_path.insert(0, _Finder())  # noqa: F821
