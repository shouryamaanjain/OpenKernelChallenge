"""CPU cost of a first turn before the scheduler sees it: chat template + tokenization of a ~74K-token prompt,
with the target's tokenizer as SGLang loads it (AutoTokenizer). CPU only."""
import random, sys, time
sys.path.insert(0, "/work/serving/rig")
import agentic_load as al
from transformers import AutoTokenizer

d = "/work/serving/rig/models/muse-L5-rank32"
t0 = time.perf_counter(); tok = AutoTokenizer.from_pretrained(d); print(f"load tokenizer {time.perf_counter() - t0:.2f} s, fast={tok.is_fast}")
rng = random.Random(0)
sizer = al.Sizer("/work/serving/rig/hf/target/tokenizer.json")
for target in (74160, 20000, 753):
    text = al.make_text(rng, sizer, target)
    msgs = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": text}]
    for rep in range(3):
        t0 = time.perf_counter(); s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True); t1 = time.perf_counter()
        ids = tok.encode(s, add_special_tokens=False); t2 = time.perf_counter()
        ids2 = tok(s, add_special_tokens=False)["input_ids"]; t3 = time.perf_counter()
    print(f"{len(ids):6d} tokens, {len(s) / 1024:6.0f} KB: template {1e3 * (t1 - t0):6.1f} ms, encode {1e3 * (t2 - t1):7.1f} ms, __call__ {1e3 * (t3 - t2):7.1f} ms "
          f"({len(ids) / (t2 - t1) / 1e3:.0f}K tokens/s)")
