"""Parse and resolve the judge's launch line plus conf flag words with a tree's ServerArgs, CPU only.

usage: python parse_flags.py MODEL DRAFT [--flag k[=v] ...] [-- extra argv]
Translates each "--flag k=v" to "--k v" and "--flag k" to "--k", appends them after the judge's line (RULES.md),
then runs prepare_server_args and resolve_once, printing the fields that matter for the review.
"""
import sys, traceback

model, draft, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
extra = []
if "--" in rest:
    i = rest.index("--"); extra = rest[i + 1:]; rest = rest[:i]
judge = ("--model-path %s --speculative-draft-model-path %s --tp-size 8 --ep-size 8 "
         "--quantization modelopt_fp4 --moe-runner-backend marlin --mem-fraction-static 0.85 "
         "--speculative-algorithm DFLASH --speculative-num-draft-tokens 8 "
         "--speculative-draft-attention-backend fa4 --mm-feature-transport cpu "
         "--enable-hierarchical-cache --hicache-size 160 --chunked-prefill-size 16384 "
         "--context-length 131072 --enable-cache-report --incremental-streaming-output "
         "--random-seed 1234 --max-running-requests 32 --cuda-graph-max-bs-decode 32" % (model, draft)).split()
words = []
it = iter(rest)
for w in it:
    assert w == "--flag", w
    kv = next(it)
    k, eq, v = kv.partition("=")
    words += ["--" + k] + ([v] if eq else [])
argv = judge + words + extra
print("argv tail:", " ".join(words + extra))
import sglang, os
print("sglang from:", os.path.dirname(sglang.__file__))
from sglang.srt.server_args import prepare_server_args
try:
    sa = prepare_server_args(argv)
    print("PARSE OK")
except SystemExit as e:
    print("PARSE FAILED (argparse exit", e.code, ")"); sys.exit(1)
for f in ("swa_full_tokens_ratio", "hicache_size", "enable_layernorm_sp", "cuda_graph_max_bs_prefill",
          "mem_fraction_static", "min_free_slots_delay", "layernorm_sp_lend_experts", "chunked_prefill_size"):
    print(f"  {f} = {getattr(sa, f, '<no such field>')!r}")
try:
    sa.resolve_once()
    print("RESOLVE OK")
except Exception as e:
    print("RESOLVE FAILED:", type(e).__name__, str(e)[:600])
    traceback.print_exc(limit=6)
