"""Embed D8K (dev/d8k/d8k.py, non-watchdog build) into a hybrid submission: kernel_fn routes 2 <= M <= D8MAX tokens
(local_count 32) to D8K; prepare() compiles it in a background thread next to the other builds and allocates its
state. usage: python tools/mkd8k_sub.py base.py out.py [D8MAX]"""
import sys
base, out = sys.argv[1], sys.argv[2]
d8max = int(sys.argv[3]) if len(sys.argv) > 3 else 4
full = open(base).read()
d8 = open('/home/ubuntu/okc-work/muse_moe_w4a16/dev/d8k/d8k.py').read()
body = d8.split('"""', 2)[2]  # everything after the module docstring
body = body.replace('def d8k_module(', 'def _d8k_module(').replace('def d8k_state(', 'def _d8k_state(').replace('def d8k_run(', 'def _d8k_run(')
body = body.replace('_D8K_MODS', '_D8K_MODS_').replace('D8K_FLAGS if flags', '_D8K_FLAGS_ if flags').replace('D8K_FLAGS = [', '_D8K_FLAGS_ = [')
section = '''

# ============================== D8K: the bs-1 kernel generalized to 2..8 tokens (dev/d8k/d8k.py) ==============================
# D1K's m16n8k16 MMA computes 8 token columns and uses one at bs 1; D8K makes every column a token. Phase 0 (W13)
# computes all M tokens for every routed expert (B = x of all tokens, in registers from kernel entry, never reloaded);
# phase 1 (W2) takes the expert's routed tokens as compacted columns, their inter rows polled by the aux warp into a
# shared 8-row ring. H200 lab d8ab1: 1.6% faster than the A path at bs 4, 1.1% slower at bs 8 -> used for M <= _D8_MAX.
_D8_MAX = ''' + str(d8max) + '\n' + body
k = full.index("\ndef prepare(weights):")
full = full[:k] + section + "\n" + full[k:]
old_prep = '''    th = threading.Thread(target=lambda: _X__ext(tuple(_X__main_defines(sfx)) + sfx), daemon=True)
    th.start()'''
assert full.count(old_prep) == 1
full = full.replace(old_prep, old_prep + '''
    th8 = threading.Thread(target=_d8k_module, daemon=True)  # D8K compiles next to the other builds
    th8.start()''')
old_end = '''    _d1k_module()
    st["d1k"] = _d1k_state(own["w1"].device)
    torch.cuda.synchronize()
    return st'''
assert full.count(old_end) == 1
full = full.replace(old_end, '''    _d1k_module()
    st["d1k"] = _d1k_state(own["w1"].device)
    th8.join()
    _d8k_module()
    st["d8k"] = _d8k_state(own["w1"].device)
    torch.cuda.synchronize()
    return st''')
old_k = '''    if M <= _HYB_THRESH or (_HYB_HI and M > _HYB_HI):'''
assert full.count(old_k) == 1
full = full.replace(old_k, '''    if 2 <= M <= _D8_MAX and data["config"]["local_count"] == LOCAL:
        out = torch.empty((M, 4096), dtype=torch.bfloat16, device=data["hidden_states"].device)
        return _d8k_run(_d8k_module(), {"hidden_states": data["hidden_states"].contiguous(),
                                         "topk_ids": data["topk_ids"].contiguous(),
                                         "topk_weights": data["topk_weights"].contiguous(),
                                         "config": data["config"]}, state["own"], state["d8k"], out)
''' + old_k)
open(out, 'w').write(full)
print('wrote', out, 'D8MAX', d8max)
