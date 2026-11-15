"""Batch 34 diffs 03-06 against wt-b (Python, no behaviour change), each independent. Writes diffs/0N_*.diff and
variants/0N/<path> copies of the edited files. Run: python3 -I make_py_diffs.py"""
import difflib
import pathlib
import py_compile
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
TREE = HERE.parent.parent / "wt-b"
P = "python/sglang/"
# the version pinned in wt-b/.pre-commit-config.yaml (ruff-format, defaults); the base files are already clean
RUFF = "/home/ubuntu/.cache/uv/archive-v0/79FqZcbtA8cx42bH/bin/ruff"


def ruff_format(text: str, rel: str) -> str:
    return subprocess.run([RUFF, "format", "--no-cache", "--stdin-filename", rel, "-"], input=text,
                          capture_output=True, text=True, check=True).stdout

DIFFS = {
    "03_help_texts_and_comments": {
        P + "srt/arg_groups/fields/exec_.py": [(
            '    eplb_algorithm: A[str, "Chosen EPLB algorithm"] = "auto"\n',
            '    eplb_algorithm: A[\n'
            '        str,\n'
            '        "EPLB algorithm: auto, deepseek, deepseek_hierarchical, deepseek_vec, "\n'
            '        "deepseek_vec_hierarchical, elasticity_aware, elasticity_aware_hierarchical, or swap. "\n'
            '        "swap moves single experts from the placement in force, places no redundant experts, "\n'
            '        "does not support DP attention, and records only prefill passes of "\n'
            '        "--expert-distribution-recorder-min-tokens rows or more.",\n'
            '    ] = "auto"\n')],
        # the first sentence still named only FlashInfer A2A / MegaMoE; Marlin needs --moe-a2a-backend none
        P + "srt/arg_groups/fields/parallel.py": [(
            '        "Prefill only; supports Qwen3 dense and Muse Spark ModelOpt NVFP4 with "\n'
            '        "TP4/EP4 or TP8/EP8 with FlashInfer A2A or MegaMoE. "\n'
            '        "Muse Spark requires NVLink/NVSwitch and either the FlashInfer TRT-LLM MoE "\n'
            '        "runner, or the Marlin runner, whose experts stay rank-local and whose "\n'
            '        "prefill forwards below --layernorm-sp-min-tokens rows keep the replicated layout.",\n',
            '        "Prefill only; supports Qwen3 dense and Muse Spark ModelOpt NVFP4 with "\n'
            '        "TP4/EP4 or TP8/EP8 on NVLink/NVSwitch, with the FlashInfer TRT-LLM MoE "\n'
            '        "runner and FlashInfer A2A or MegaMoE, or with the Marlin runner and "\n'
            '        "--moe-a2a-backend none: Marlin experts stay rank-local, and prefill "\n'
            '        "forwards below --layernorm-sp-min-tokens rows keep the replicated layout.",\n')],
        # with MegaMoE the Marlin runner is rejected, but the message offered marlin
        P + "srt/arg_groups/layernorm_sp_hook.py": [(
            '                "Muse Spark --enable-layernorm-sp requires "\n'
            '                "--moe-runner-backend flashinfer_trtllm or marlin."\n',
            '                "Muse Spark --enable-layernorm-sp requires --moe-runner-backend "\n'
            '                "flashinfer_trtllm, or marlin without "\n'
            '                "--enable-megamoe-for-layernorm-sp."\n')],
        P + "srt/environ.py": [(
            "    # Muse Spark NVFP4 experts on Hopper: one persistent kernel per EP rank in place of\n"
            "    # the Marlin chain (align, gate/up GEMM, SiLU, down GEMM, post-expert finalize).\n",
            "    # Muse Spark NVFP4 experts on Hopper: one persistent kernel per EP rank of 32 experts in\n"
            "    # place of the Marlin chain; other shapes, or False, run the Marlin chain.\n"), (
            "    # Muse Spark on Hopper: one kernel for a target-verify attention block (QK-norm, FP8 KV\n"
            "    # write, attention, output gate) in place of the FlashAttention-3 chain.\n",
            "    # Muse Spark on Hopper: one kernel for an 8-token target-verify attention block (QK-norm,\n"
            "    # FP8 KV write, attention, output gate); other layouts, or False, run the FA3 chain.\n")],
        P + "kernels/ops/communication/muse_spark_all_gather.py": [(
            "# SM90 pays the [M, N] gather inline (no cluster boundary to defer it into);\n"
            "# measured on H200 TP8, the 8192-wide gather outgrows the GEMM saving past 64 rows.\n",
            "# SM90 pays the [M, N] gather inline (no cluster boundary to defer it into). Measured on\n"
            "# H200 at TP8 (8192 wide: the gather outgrows the GEMM saving past 64 rows); TP4 not measured.\n")],
        P + "srt/models/muse_spark.py": [(
            "# Default of --layernorm-sp-min-tokens: prefill row count from which rank-local\n"
            "# experts run sequence-parallel. Smaller forwards keep the custom all-reduce, which\n"
            "# takes up to 16 MB (2048 rows of the 4096-wide expert output); the value above that\n"
            "# cap is arbitrary, not swept.\n",
            "# Default of --layernorm-sp-min-tokens with rank-local experts: above the custom all-reduce's\n"
            "# 16 MB (2048 rows of 4096); the value beyond that cap is arbitrary, not swept.\n")],
    },
    "04_keyword_arguments": {
        P + "kernels/ops/attention/muse_spark_verify_attention.py": [
            ("    if window == _LEAN_WINDOW and _max_active_clusters(_LEAN8, 16, device) >= (",
             "    if window == _LEAN_WINDOW and _max_active_clusters(\n"
             "        kernel=_LEAN8, cluster_size=16, device=device\n"
             "    ) >= ("),
            ("        if _max_active_clusters(_ATTN8, cluster_size, device) >= num_launched:",
             "        if (\n"
             "            _max_active_clusters(kernel=_ATTN8, cluster_size=cluster_size, device=device)\n"
             "            >= num_launched\n"
             "        ):"),
            ("            _max_active_clusters(_ATTN8, cluster_size, device) // num_launched,",
             "            _max_active_clusters(kernel=_ATTN8, cluster_size=cluster_size, device=device)\n"
             "            // num_launched,"),
            ("    norm_lanes = _qk_norm_lanes(num_requests, num_kv_heads)",
             "    norm_lanes = _qk_norm_lanes(num_requests=num_requests, num_kv_heads=num_kv_heads)"),
            ("        kernel, num_clusters, cluster_size = _sliding_plan(\n"
             "            num_requests, window, num_kv_heads, device\n"
             "        )",
             "        kernel, num_clusters, cluster_size = _sliding_plan(\n"
             "            num_requests=num_requests,\n"
             "            window=window,\n"
             "            num_kv_heads=num_kv_heads,\n"
             "            device=device,\n"
             "        )"),
            ("        kernel, num_clusters, cluster_size = _full_plan(\n"
             "            num_requests, num_kv_heads, max_context, device\n"
             "        )",
             "        kernel, num_clusters, cluster_size = _full_plan(\n"
             "            num_requests=num_requests,\n"
             "            num_kv_heads=num_kv_heads,\n"
             "            max_context=max_context,\n"
             "            device=device,\n"
             "        )"),
            ("    if _max_active_clusters(kernel, cluster_size, device) == 0:",
             "    if _max_active_clusters(kernel=kernel, cluster_size=cluster_size, device=device) == 0:"),
        ],
        P + "srt/models/muse_spark.py": [
            ("        plan = verify_attention.verify_attention_plan(\n"
             "            num_requests,\n"
             "            self._verify_attention_window,\n"
             "            self.num_kv_heads,\n"
             "            1 << (page_table.shape[1] - 1).bit_length(),\n"
             "            qkv.device,\n"
             "        )",
             "        plan = verify_attention.verify_attention_plan(\n"
             "            num_requests=num_requests,\n"
             "            window=self._verify_attention_window,\n"
             "            num_kv_heads=self.num_kv_heads,\n"
             "            max_context=1 << (page_table.shape[1] - 1).bit_length(),\n"
             "            device=qkv.device,\n"
             "        )"),
            ("        verify_inputs = self._verify_attention_inputs(qkv, positions, forward_batch)",
             "        verify_inputs = self._verify_attention_inputs(\n"
             "            qkv=qkv, positions=positions, forward_batch=forward_batch\n"
             "        )"),
            ("            return self._forward_sp_experts_gathered(\n"
             "                expert_input, topk_scores, topk_ids\n"
             "            )",
             "            return self._forward_sp_experts_gathered(\n"
             "                expert_input=expert_input, topk_scores=topk_scores, topk_ids=topk_ids\n"
             "            )"),
            ("        sp_active = layernorm_sp.runs_sp(\n"
             "            forward_batch.forward_mode, hidden_states.shape[0]\n"
             "        )",
             "        sp_active = layernorm_sp.runs_sp(\n"
             "            forward_batch.forward_mode, num_tokens=hidden_states.shape[0]\n"
             "        )"),
            ("        runs_sp = layernorm_sp.runs_sp(forward_batch.forward_mode, num_tokens)",
             "        runs_sp = layernorm_sp.runs_sp(forward_batch.forward_mode, num_tokens=num_tokens)"),
        ],
        P + "srt/layers/layernorm_sp.py": [
            ("    if input_ids is None or not runs_sp(forward_mode, input_ids.shape[0]):",
             "    if input_ids is None or not runs_sp(forward_mode, num_tokens=input_ids.shape[0]):"),
        ],
        P + "srt/layers/muse_spark/muse_spark_fp4_moe.py": [
            ("            return self._forward_experts_kernel(hidden_states, topk_scores, topk_ids)",
             "            return self._forward_experts_kernel(\n"
             "                hidden_states=hidden_states, topk_scores=topk_scores, topk_ids=topk_ids\n"
             "            )"),
        ],
        P + "kernels/ops/communication/muse_spark_all_gather.py": [
            ("        1 <= m <= projection_max_tokens(comm.world_size, n, x.device)",
             "        1 <= m <= projection_max_tokens(world_size=comm.world_size, n=n, device=x.device)"),
        ],
        P + "srt/layers/communication/muse_spark_gemm_ag.py": [
            ("            projection_max_tokens(comm.world_size, n, comm.device) * n * 2",
             "            projection_max_tokens(world_size=comm.world_size, n=n, device=comm.device)\n"
             "            * n\n"
             "            * 2"),
        ],
        P + "kernels/ops/moe/muse_spark_nvfp4_experts.py": [
            ("        packed13[e] = _pack_matrix(w13[e], w13_scale[e], rows13)\n"
             "        packed2[e] = _pack_matrix(w2[e], w2_scale[e], rows2)",
             "        packed13[e] = _pack_matrix(w=w13[e], sf=w13_scale[e], rows=rows13)\n"
             "        packed2[e] = _pack_matrix(w=w2[e], sf=w2_scale[e], rows=rows2)"),
        ],
    },
    "05_sp_config_struct": {
        P + "srt/layers/layernorm_sp.py": [
            ("from typing import Optional\n\nimport torch\n",
             "from typing import Optional\n\nimport msgspec\nimport torch\n"),
            ("class _SPModelConfig:\n"
             '    """Per-model SP choices, bound once at model construction."""\n',
             "class _SPModelConfig(msgspec.Struct, frozen=True):\n"
             '    """Per-model SP choices, bound once at model construction."""\n'),
            ("def configure_sp(\n"
             "    *, min_tokens: int, fused_collectives: bool, eager_collectives: bool = False\n"
             ") -> None:\n"
             "    _sp_config.min_tokens = min_tokens\n"
             "    _sp_config.fused_collectives = fused_collectives\n"
             "    _sp_config.eager_collectives = eager_collectives\n",
             "def configure_sp(\n"
             "    *, min_tokens: int, fused_collectives: bool, eager_collectives: bool = False\n"
             ") -> None:\n"
             "    global _sp_config\n"
             "    _sp_config = _SPModelConfig(\n"
             "        min_tokens=min_tokens,\n"
             "        fused_collectives=fused_collectives,\n"
             "        eager_collectives=eager_collectives,\n"
             "    )\n"),
        ],
    },
    "06_public_triton_config": {
        P + "kernels/ops/attention/muse_spark_qk_norm_rope_store.py": [
            ("def _triton_config(n_rows: int) -> tuple[int, int]:",
             "def qk_norm_triton_config(n_rows: int) -> tuple[int, int]:"),
            ("        block_m, num_warps = _triton_config(n_rows)",
             "        block_m, num_warps = qk_norm_triton_config(n_rows)"),
        ],
        P + "kernels/ops/attention/muse_spark_verify_attention.py": [
            ("from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import _triton_config",
             "from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import (\n"
             "    qk_norm_triton_config,\n"
             ")"),
            ("    block_m, num_warps = _triton_config(BLOCK_TOKENS * num_requests * heads)",
             "    block_m, num_warps = qk_norm_triton_config(BLOCK_TOKENS * num_requests * heads)"),
        ],
    },
}

for name, files in DIFFS.items():
    out = []
    for rel, edits in files.items():
        src = (TREE / rel).read_text()
        new = src
        for old, rep in edits:
            assert new.count(old) == 1, (name, rel, new.count(old), old[:70])
            new = new.replace(old, rep)
        assert ruff_format(src, rel) == src, rel
        new = ruff_format(new, rel)
        dst = HERE / "variants" / name / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(new)
        py_compile.compile(str(dst), doraise=True, cfile=str(dst) + "c")
        (pathlib.Path(str(dst) + "c")).unlink()
        out += difflib.unified_diff(src.splitlines(True), new.splitlines(True), f"a/{rel}", f"b/{rel}", n=3)
    (HERE / "diffs" / f"{name}.diff").write_text("".join(out))
    print(f"{name}: {len(files)} files, +{sum(l.startswith('+') and not l.startswith('+++') for l in out)} "
          f"-{sum(l.startswith('-') and not l.startswith('---') for l in out)}")
