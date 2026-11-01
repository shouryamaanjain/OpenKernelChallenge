"""v338 = v336 + LV8: verify-1 sliding attention (B 1, q_len 8, window 2048, page 1) on the attention session's lean8s
kernel (dev/lv_src.cu from dev/build_lv.py: self-contained module, in-layer PDL split), knob _LV8 / MUSE_LV8."""
SRC, OUT = "sub_v336.py", "sub_v338.py"
s = open(SRC).read()
lv = open("dev/lv_src.cu").read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


assert '"""' not in lv
rep("def _attn_mod():\n", 'LV_SRC = r"""\n' + lv + '"""\n'
    'LV_CPP = """\nvoid run_lean8s(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,\n'
    '                torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,\n'
    '                torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, double qk_scale, int64_t var);\n"""\n'
    '_lv = None\n_LV8 = int(os.environ.get("MUSE_LV8", "1"))   # v338: verify-1 sliding on lean8s\n\n\n'
    'def _lv_mod():\n    global _lv\n    if _lv is None:\n        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"\n'
    '        _lv = load_inline("muse_layer_v338_lv", cpp_sources=LV_CPP, cuda_sources=LV_SRC, functions=["run_lean8s"],\n'
    '                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)\n    return _lv\n\n\n'
    "def _attn_mod():\n")
rep("for f in (_load, _attn_mod, _A7__att7, _moe_mod,", "for f in (_load, _attn_mod, _A7__att7, _lv_mod, _moe_mod,")
rep("""    else:
     _attn_mod().attn_run(qkv_bf, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],""",
    """    elif (_LV8 and L == 8 and window == 2048 and B == 1 and ps == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
          and cfg["rope_theta"] == 500000.0 and qkv_bf.dtype == torch.bfloat16):   # v338: lean8s (the attention session's)
        _lv_mod().run_lean8s(qkv_bf, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
                             data["k_scale"], data["v_scale"], st["inv_freq"], og, B, 16, 2, cfg["sm_scale"] * cfg["qk_scale_factor"], 3)
    else:
     _attn_mod().attn_run(qkv_bf, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],""")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
