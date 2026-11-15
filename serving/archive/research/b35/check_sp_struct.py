"""Batch 35: diff 05 at runtime, on the container's msgspec. Executes the applied _SPModelConfig, _sp_config and
configure_sp source (extracted by AST) and checks defaults, configure_sp's rebinding, and that the struct is frozen.
Run in okc-serve: python -I check_sp_struct.py"""
import ast
import pathlib
from typing import Optional

import msgspec

SRC = pathlib.Path(__file__).resolve().parent / "applied/python/sglang/srt/layers/layernorm_sp.py"
text = SRC.read_text()
want = {"_SPModelConfig", "_sp_config", "configure_sp"}
parts = [ast.get_source_segment(text, n) for n in ast.parse(text).body
         if getattr(n, "name", None) in want
         or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in want for t in n.targets))]
ns = {"msgspec": msgspec, "Optional": Optional}
exec("\n\n".join(parts), ns)
c = ns["_sp_config"]
assert (c.min_tokens, c.fused_collectives, c.eager_collectives) == (0, True, False), c
ns["configure_sp"](min_tokens=4096, fused_collectives=False, eager_collectives=True)
c2 = ns["_sp_config"]
assert c2 is not c and (c2.min_tokens, c2.fused_collectives, c2.eager_collectives) == (4096, False, True), c2
ns["configure_sp"](min_tokens=0, fused_collectives=True)
assert ns["_sp_config"].eager_collectives is False
try:
    c2.min_tokens = 1
    raise SystemExit("not frozen")
except AttributeError:
    pass
print(f"msgspec {msgspec.__version__}: defaults (0, True, False); configure_sp rebinds; eager_collectives defaults "
      "to False; frozen. RESULT: ok")
