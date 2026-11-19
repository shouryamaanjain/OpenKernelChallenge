"""b119 rig-only wrapper shim: runs rig/shim/sitecustomize.py unchanged, then adds one opt-in hook.

Put first on PYTHONPATH through launch.sh's EXTRA_ENV (it is exported after launch.sh sets PYTHONPATH), e.g.
  EXTRA_ENV="PYTHONPATH=/work/serving/research/b119/shim:<tree>/python B119_DRAFTS=<dir> ..."

  B119_DRAFTS=<dir>  EVERY TP rank appends the draft block of every verify step (DFlashVerifyInput.draft_token at
                     prepare_for_verify: per request the anchor then the proposed tokens, flattened) to
                     <dir>/rank<r>.bin as records (int32 numel, numel x int64), flushed at once, so a client can
                     count the steps so far and two ranks can be compared step by step (research/b119/drafts_bin.py).
"""
import os

_RIG_SHIM = "/work/serving/rig/shim/sitecustomize.py"
exec(compile(open(_RIG_SHIM).read(), _RIG_SHIM, "exec"))

if os.environ.get("B119_DRAFTS"):
    _B119_DIR = os.environ["B119_DRAFTS"]
    _b119_state = {}

    @_after_import("sglang.srt.speculative.dflash_info")  # noqa: F821 (defined by the rig shim above)
    def _b119_dump_drafts(mod):
        cls = mod.DFlashVerifyInput
        orig = cls.prepare_for_verify

        def prepare_for_verify(self, *a, **kw):
            import struct

            import torch

            if self.draft_token.numel() and not torch.cuda.is_current_stream_capturing():
                f = _b119_state.get("f")
                if f is None:
                    from sglang.srt.runtime_context import get_parallel

                    os.makedirs(_B119_DIR, exist_ok=True)
                    f = open(os.path.join(_B119_DIR, f"rank{get_parallel().tp_rank}.bin"), "ab")
                    _b119_state["f"] = f
                t = self.draft_token.detach().to("cpu", torch.int64).contiguous()
                f.write(struct.pack("<i", t.numel()))
                f.write(t.numpy().tobytes())
                f.flush()
            return orig(self, *a, **kw)

        cls.prepare_for_verify = prepare_for_verify

    # The rig shim installs its import finder only if it registered a patch itself.
    if not any(isinstance(f, _Finder) for f in sys.meta_path):  # noqa: F821
        sys.meta_path.insert(0, _Finder())  # noqa: F821
