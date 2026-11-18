import os, sys, time, json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from sglang.srt.utils.hf_transformers_utils import get_processor
P = "/work/serving/rig/hf/target"
t0 = time.time()
proc = get_processor(P, tokenizer_mode="auto", trust_remote_code=False, revision=None)
print("processor", type(proc).__name__, "load s", round(time.time() - t0, 1))
tok = getattr(proc, "tokenizer", proc)
print("tokenizer", type(tok).__mro__[:4], "is_fast", getattr(tok, "is_fast", None))
print("encode in vars", "encode" in vars(tok), "_encode_plus in vars", "_encode_plus" in vars(tok))
print("encode('')", tok.encode(""))
from sglang.srt.entrypoints.openai import parallel_prompt_encode as ppe
plan = ppe._build_plan(tok)
print("plan", None if plan is None else (plan[1], bool(plan[2]), bool(plan[3]), plan[4]))
cfg = json.loads(tok._tokenizer.to_str())
print("normalizer", cfg.get("normalizer"))
print("pre_tokenizer", json.dumps(cfg.get("pre_tokenizer"))[:600])
print("post_processor", json.dumps(cfg.get("post_processor"))[:400])
print("decoder", json.dumps(cfg.get("decoder"))[:200])
added = tok._tokenizer.get_added_tokens_decoder()
print("n added", len(added), "lstrip/rstrip/single", sum(1 for t in added.values() if t.lstrip or t.rstrip or t.single_word), "normalized", sum(1 for t in added.values() if t.normalized), "special", sum(1 for t in added.values() if t.special))
print("chat_template len", len(tok.chat_template or ""))
print("TOKENIZERS_PARALLELISM", os.environ.get("TOKENIZERS_PARALLELISM"))
