"""Attribute every byte of patch-PL9q12.diff to a feature (read-only; run from wt-codex-q12).

New files: ranges in FILE lines (diff line = file line + 6). Modified files: ranges in the
file's own `git diff -- <file>` line numbers. Every byte of a file's diff (headers, context,
removed lines included) goes to its default feature unless a range says otherwise.
"""
import re, subprocess, sys, collections

P = "python/sglang/"
K = P + "kernels/jit/csrc/muse_spark/"

# feature, (start, end) inclusive
def R(feat, *ranges):
    return [(feat, a, b) for a, b in ranges]

# kernel #ifdef branches of the A-only (rows8 / rows32) builds, computed below
SPEC = {
    K + "expert_lending.cuh": ("LEND", [], True),
    K + "nvfp4_experts.cuh": ("K0",
        R("K4", (161, 170), (220, 228), (236, 238), (240, 331), (1940, 1942), (1962, 1981),
          (2023, 2043), (2050, 2050), (2067, 2067), (2070, 2076), (2087, 2098), (2103, 2109))
        + R("K2", (928, 943), (1013, 1029), (1034, 1036), (1535, 1540), (1582, 1583), (1588, 1589),
            (1594, 1595), (1600, 1601), (1700, 1704), (1729, 1733), (1752, 1753), (1756, 1764),
            (1768, 1776), (1918, 1918))
        + R("K3", (70, 70), (76, 76), (1416, 1491), (1584, 1585), (1590, 1591), (1596, 1597),
            (1602, 1603)), True),
    K + "nvfp4_experts_launch.cuh": ("K0", R("K2", (5, 7), (113, 186)) + R("K4", (15, 15), (192, 192), (215, 215), (239, 239)), True),
    K + "nvfp4_experts_ptx.cuh": ("K0", [], True),
    K + "nvfp4_experts_routes.cuh": ("K2", [], True),
    K + "rms_norm_torch_order.cuh": ("F1", [], True),
    K + "verify_attention.cuh": ("VA0", R("VA1", (939, 1383)) + R("VA2", (1384, 1784)), True),
    P + "kernels/ops/attention/__init__.py": ("VA0", [], False),
    P + "kernels/ops/attention/muse_spark_qk_norm_rope_store.py": ("WARM", [], False),
    P + "kernels/ops/attention/muse_spark_verify_attention.py": ("VA0", [], True),
    P + "kernels/ops/communication/muse_spark_all_gather.py": ("C5", [], False),
    P + "kernels/ops/layernorm/__init__.py": ("F1", [], False),
    P + "kernels/ops/layernorm/muse_spark_rms_norm.py": ("F1", [], True),
    P + "kernels/ops/moe/__init__.py": ("K0", R("LEND", (9, 18)), False),
    P + "kernels/ops/moe/muse_spark_expert_lending.py": ("LEND", [], True),
    P + "kernels/ops/moe/muse_spark_nvfp4_experts.py": ("K0",
        R("K1", (51, 56), (111, 115))
        + R("K2", (31, 32), (35, 37), (118, 118), (123, 123), (136, 139), (263, 274), (324, 331))
        + R("K4", (58, 64), (78, 78), (103, 103), (229, 229), (236, 236), (288, 288), (297, 301), (337, 337)), True),
    P + "kernels/ops/moe/muse_spark_routing_jit.py": ("WARM", [], False),
    P + "srt/arg_groups/field_order.py": ("SP", [], False),  # split below by content
    P + "srt/arg_groups/fields/parallel.py": ("SP", R("PIPE", (21, 36)) + R("LEND", (37, 47)) + R("K4", (48, 55)), False),
    P + "srt/arg_groups/layernorm_sp_hook.py": ("SP",
        R("K4", (9, 15)) + R("LEND", (21, 24), (67, 103)) + R("PIPE", (25, 66)), False),
    P + "srt/entrypoints/api_contract.py": ("GEN", [], False),
    P + "srt/entrypoints/engine.py": ("EAGER", [], False),
    P + "srt/environ.py": ("K0", R("VA0", (15, 21)) + R("FC", (22, 25)) + R("SYNC", (26, 39)), False),
    P + "srt/layers/communication/muse_spark_gemm_ag.py": ("C5", [], False),
    P + "srt/layers/layernorm_sp.py": ("SP",
        R("PIPE", (9, 12), (18, 19), (31, 32), (88, 215), (219, 226), (232, 244), (277, 325), (370, 374),
          (397, 402), (427, 433), (448, 452), (474, 480))
        + R("BOUND", (27, 27), (218, 218), (328, 368))
        + R("WARM", (405, 425)), False),
    P + "srt/layers/layernorm_sp_pipeline.py": ("PIPE", R("STAG", (44, 46), (56, 56), (85, 87), (91, 91)), True),
    P + "srt/layers/muse_spark/muse_spark_expert_lending.py": ("LEND", [], True),
    P + "srt/layers/muse_spark/muse_spark_expert_replicas.py": ("K4", [], True),
    P + "srt/layers/muse_spark/muse_spark_fp4_moe.py": ("K0", R("K4", (21, 21), (86, 87), (127, 127), (132, 140)) + R("LEND", (78, 85)), False),
    P + "srt/layers/muse_spark/muse_spark_layers.py": ("F1", [], False),
    P + "srt/layers/muse_spark/muse_spark_nvfp4_moe.py": ("K0", R("LEND", (14, 14), (64, 65)) + R("K4", (15, 15), (34, 34), (40, 40), (46, 54)), False),
    P + "srt/model_executor/runner/base_cuda_graph_runner.py": ("GRAPH", [], False),
    P + "srt/model_executor/runner_backend/full_cuda_graph_backend.py": ("GRAPH", [], False),
    P + "srt/models/dflash.py": ("FC", R("6B", (23, 23), (63, 65), (86, 92)) + R("GC", (46, 48)), False),
    P + "srt/models/muse_spark.py": ("SP",
        R("BF16", (14, 14), (23, 25), (94, 97), (393, 402), (431, 500), (515, 516))
        + R("VA0", (15, 15), (33, 33), (59, 59), (74, 74), (110, 240))
        + R("PIPE", (41, 41), (65, 73), (77, 78), (584, 584), (599, 663), (669, 771), (829, 844))
        + R("LEND", (50, 50), (92, 93), (291, 297), (339, 347), (357, 365), (381, 392), (420, 430),
            (517, 520), (528, 544), (570, 575))
        + R("K4", (51, 51), (521, 527))
        + R("C5", (86, 88), (241, 256), (301, 310))
        + R("K0", (257, 264))
        + R("C4", (274, 290), (311, 338), (348, 356))
        + R("6B", (583, 583), (664, 668), (749, 749), (772, 781))
        + R("BOUND", (596, 598))
        + R("WARM", (782, 818), (827, 828))
        + R("F1", (819, 826)), False),
    P + "srt/speculative/dflash_worker_v2.py": ("6B", [], False),
}

def ifdef_lines(path):
    """File lines inside A-only / MPASS / EARLYARR preprocessor branches."""
    out, stack = set(), []
    for i, l in enumerate(open(path).read().split("\n"), 1):
        s = l.strip()
        m = re.match(r"#\s*(ifdef|ifndef|if)\s+(.*)", s)
        if m:
            kind, expr = m.groups()
            stack.append([kind, expr.split("//")[0].strip(), True])
            continue
        if s.startswith("#else"):
            stack[-1][2] = False; continue
        if s.startswith("#endif"):
            stack.pop(); continue
        for kind, expr, br in stack:
            aonly = (("A_PATH_ONLY" in expr or "MPASS" in expr or "EARLYARR" in expr)
                     and ((kind != "ifndef") == br))
            if aonly:
                out.add(i)
    return out

files = subprocess.run(["git", "diff", "--name-only"], capture_output=True, text=True).stdout.split()
tot = collections.Counter(); com = collections.Counter(); indoc = {}
grand = 0
for f in files:
    d = subprocess.run(["git", "diff", "--", f], capture_output=True).stdout
    dl = d.split(b"\n")
    if dl and dl[-1] == b"": dl.pop()
    default, ranges, newfile = SPEC[f]
    k1 = ifdef_lines(f) if f.endswith("nvfp4_experts.cuh") else set()
    for n, line in enumerate(dl, 1):
        b = len(line) + 1
        grand += b
        fl = n - 6 if newfile else n
        feat = default
        hit = None
        for ft, a, c in ranges:
            if a <= fl <= c:
                hit = ft; break
        if hit is None and fl in k1:
            hit = "K1"
        if f.endswith("field_order.py"):
            s = line.decode()
            hit = ("PIPE" if "pipeline" in s else "LEND" if "lend" in s else
                   "K4" if "replicas" in s else None)
        feat = hit or default
        tot[feat] += b
        s = line[1:].strip() if line.startswith(b"+") and not line.startswith(b"+++") else None
        if s is not None:
            if f.endswith(".py"):
                q = s.count(b'"""')
                if indoc.get(f) or q:
                    com[feat] += b
                    if q % 2: indoc[f] = not indoc.get(f)
                    continue
            if s.startswith(b"#") or s.startswith(b"//"):
                com[feat] += b
print("total", grand)
for k, v in sorted(tot.items(), key=lambda x: -x[1]):
    print(f"{k:6s} {v:8d}  comments/docstrings {com[k]:7d}")
print("all comments", sum(com.values()))
