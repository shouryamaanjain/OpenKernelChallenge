# Kernels

The CUDA / C++ sources embedded as strings in `final/submission_clean.py`, extracted verbatim. They are compiled at `prepare()` time with `torch.utils.cpp_extension.load_inline` (sm_90a). The release tooling stripped comments and dead `#ifdef` branches to keep the submission under 1 MB; commented versions of the same kernels are in earlier iterations in `../archive/`.

| file | variable in submission | bytes | origin / contents |
|---|---|---|---|
| `layer_core.cu` | `CUDA_SRC` | 96899 | ours: dense GEMVs (wgemm / wgemmc 12-bit), o-proj (incl. OFK ring), boundaries (bnd4/5/7, bnd4z), moeprep, z-mode unpooler |
| `layer_core_bindings.cpp` | `CPP_SRC` | 3067 | ours: C++ declarations / pybind list for layer_core.cu |
| `px_large_t.cu` | `PX_SRC` | 34374 | team (muse_bf16_proj work): T >= 128 projection kernels |
| `attention.cu` | `ATTN_SRC` | 186372 | team (muse_attention_decode work): split-KV decode / verify attention |
| `lean_attention.cu` | `LV_SRC` | 21626 | team (muse_attention_decode work): lean q_len-8 attention |
| `moe_apath_t2_16.cu` | `MOE_SRC` | 87884 | team (muse_moe_w4a16 work): T 2-16 MoE "A path" |
| `moe8_t1_moe.cu` | `MOE8_SRC` | 67989 | ours: T = 1 fused MoE (in-kernel routing, NVFP4 W13 + SwiGLU + W2, cluster-pair exchange) |
| `pj_gemv.cu` | `PJ_SRC` | 32975 | team (muse_bf16_proj work): projection GEMVs |
| `third_party_a7_attention.cu` | `_A7_ATT7_CUDA_SRC` | 120762 | THIRD PARTY (Apache-2.0), alygg77/okc-muse-spark-kernels decode attention (A7), embedded with its notices; SPEC modes not instantiated in this final |
| `uk_12bit_gemv.cu` | `UK_SRC` | 133898 | ours / team (muse_bf16_proj work): 12-bit lossless BF16 row / wq GEMVs |
| `third_party_xmoe.cu` | `_X_CUDA_SRC` | 92573 | THIRD PARTY (Apache-2.0), alygg77/okc-muse-spark-kernels T >= 17 MoE (XMOE), embedded with its notices; our patches (cost tables, finisher) on top |

"team" = written by this team's other workstreams (the sibling problem folders of this repo) and integrated here.
