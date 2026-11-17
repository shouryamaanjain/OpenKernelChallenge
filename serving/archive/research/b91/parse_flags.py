"""Parse the judge's launch line with tonight's flags and the host tier dropped (no server is started). CPU only."""
import sys
sys.path.insert(0, "/work/serving/snap-PL9p/python")
from sglang.srt.server_args import prepare_server_args

base = ("--model-path /work/serving/rig/models/muse-L5-e128h64 --speculative-draft-model-path /work/serving/rig/models/dflash-L5 "
        "--tp-size 8 --ep-size 8 --quantization modelopt_fp4 --moe-runner-backend marlin --mem-fraction-static 0.725 "
        "--speculative-algorithm DFLASH --speculative-num-draft-tokens 8 --speculative-draft-attention-backend fa4 "
        "--mm-feature-transport cpu --hicache-size 160 --chunked-prefill-size 32768 --context-length 131072 "
        "--enable-cache-report --incremental-streaming-output --random-seed 1234 --max-running-requests 32 "
        "--cuda-graph-max-bs-decode 32 --swa-full-tokens-ratio 0.15 --enable-layernorm-sp --cuda-graph-max-bs-prefill 2048 "
        "--min-free-slots-delay 12 --layernorm-sp-lend-experts --layernorm-sp-pipeline-pull "
        "--layernorm-sp-pipeline-part-tokens 16384 --max-prefill-tokens 32768").split()
for name, argv in (("tier dropped, --hicache-size 160 left", base), ("tier on (as audited)", base + ["--enable-hierarchical-cache"])):
    try:
        a = prepare_server_args(argv)
        print(f"{name}: parsed; enable_hierarchical_cache={a.enable_hierarchical_cache} hicache_size={a.hicache_size} "
              f"hicache_ratio={a.hicache_ratio} chunked_prefill_size={a.chunked_prefill_size} max_prefill_tokens={a.max_prefill_tokens}")
    except SystemExit as e:
        print(f"{name}: argparse exit {e.code}")
    except Exception as e:
        print(f"{name}: {type(e).__name__}: {str(e)[:300]}")
