"""Batch 34 diff 07: docs for patch-M's server-argument and H200 SP changes (docs only, no runtime change).
Writes diffs/07_docs_sp_eplb.diff and variants/07_docs_sp_eplb/<path>, then runs the row and flag checks of
test/registered/unit/server_args/test_server_args_docs_coverage.py on the edited page (its regexes, copied; the
ServerArgs side is replaced by the field names in arg_groups/fields, since no torch is installed on the host).
Run: python3 -I make_d07.py"""
import difflib
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
TREE = HERE.parent.parent / "wt-b"
NAME = "07_docs_sp_eplb"
DOC = "docs/docs/advanced_features/server_arguments.mdx"
JSX = "docs/src/snippets/configs/meta-models/muse-spark.jsx"
PAGE = "docs/cookbook/autoregressive/Meta/MuseSparkOpen.mdx"

ARG = '      <td style={{padding: "9px 12px", fontWeight: 500, backgroundColor: "rgba(255,255,255,0.02)"}}>'
DESC = '      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>'
DEF = '      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>'


def row(indent, flag, desc, default, kind):
    return (f"{indent}<tr>\n{ARG}`{flag}`</td>\n{DESC}{desc}</td>\n{DEF}{default}</td>\n"
            f"{DESC}{kind}</td>\n    </tr>\n")


OLD_SP = ("Enable sequence parallelism for prefill LayerNorm and residual regions under pure tensor parallelism. "
          "Supports Qwen3 dense and Muse Spark. Muse Spark requires TP4/EP4 or TP8/EP8, NVLink/NVSwitch, and "
          "<code>--moe-runner-backend flashinfer_trtllm</code>. Use ModelOpt NVFP4 with "
          "<code>--moe-a2a-backend flashinfer</code>, or enable MegaMoE for NVFP4 or BF16.")
NEW_SP = ("Enable sequence parallelism for prefill LayerNorm and residual regions under pure tensor parallelism. "
          "Supports Qwen3 dense and Muse Spark. Muse Spark requires TP4/EP4 or TP8/EP8 and NVLink/NVSwitch, with "
          "<code>--moe-runner-backend flashinfer_trtllm</code> and either ModelOpt NVFP4 with "
          "<code>--moe-a2a-backend flashinfer</code> or MegaMoE for NVFP4 or BF16; or with ModelOpt NVFP4, "
          "<code>--moe-runner-backend marlin</code> and <code>--moe-a2a-backend none</code>, where "
          "experts stay rank-local, prefill forwards below <code>--layernorm-sp-min-tokens</code> rows keep the "
          "replicated layout, and the prefill CUDA graph backend must be breakable.")
EPLB_OLD = f"{DESC}Chosen EPLB algorithm</td>"
EPLB_NEW = (f"{DESC}EPLB algorithm: auto, deepseek, deepseek_hierarchical, deepseek_vec, deepseek_vec_hierarchical, "
            "elasticity_aware, elasticity_aware_hierarchical, or swap. swap moves single experts from the placement "
            "in force, places no redundant experts, does not support DP attention, and records only prefill passes "
            "of <code>--expert-distribution-recorder-min-tokens</code> rows or more.</td>")
MIN_TOKENS_ROW = row(
    "    ", "--layernorm-sp-min-tokens",
    "Prefill forwards with fewer rows than this stay replicated under <code>--enable-layernorm-sp</code>. "
    "Default: the model's choice (0, or 4096 for Muse Spark with the Marlin runner, where smaller forwards keep "
    "the custom all-reduce).", "<code>None</code>", "Type: int")
RECORDER_ROW = row(
    "        ", "--expert-distribution-recorder-min-tokens",
    "Record only prefill passes of at least this many tokens, and count only those towards "
    "<code>--eplb-rebalance-num-iterations</code>. Default: the EPLB algorithm's choice (4096 for swap, which "
    "balances large prefill passes; every pass otherwise).", "<code>None</code>", "Type: int")
SP_ROW_END = ("only for Muse Spark DFLASH.</td>\n" + DEF + "`False`</td>\n" + DESC
              + "bool flag (set to enable)</td>\n    </tr>\n")
BUF_ROW_END = ("Set to -1 to denote infinite buffer.</td>\n" + DEF + "<code>None</code></td>\n" + DESC
               + "Type: int</td>\n    </tr>\n")

EDITS = {
    DOC: [(EPLB_OLD, EPLB_NEW), (OLD_SP, NEW_SP),
          ("If disabled (default), GC is frozen during capture to speed up the process.",
           "If disabled (default), GC is frozen and paused during capture, which speeds it up and keeps a "
           "collection from invalidating the graph."), (SP_ROW_END, SP_ROW_END + MIN_TOKENS_ROW),
          (BUF_ROW_END, BUF_ROW_END + RECORDER_ROW)],
    JSX: [("// Marlin W4A16 experts and BF16 at TP16 across two nodes; it has no\n"
           "// SP/MegaMoE (SM100-only kernels).\n",
           "// Marlin W4A16 experts and BF16 at TP16 across two nodes; it runs prefill SP\n"
           "// only with the Marlin experts and has no MegaMoE (SM100-only kernels).\n"),
          ('            disable: { hw: ["h200"] },\n'
           '            disableReason: "Layernorm SP needs SM100 collective GEMM kernels; unavailable on H200.",\n',
           '            disable: { hw: ["h200"], quant: ["bf16"] },\n'
           '            disableReason: "On H200, layernorm SP runs only with the NVFP4 Marlin experts; BF16 needs '
           'MegaMoE (SM100 kernels).",\n')],
    PAGE: [("These prefill options are unavailable on H200 and are omitted for a PD decode worker.",
            "On H200 NVFP4, **Prefill Sequence Parallel** runs with the Marlin experts and **Prefill MegaMoE** is "
            "unavailable. Both are omitted for a PD decode worker.")],
}

out = []
edited = {}
for rel, edits in EDITS.items():
    src = (TREE / rel).read_text(encoding="utf-8")
    new = src
    for old, rep in edits:
        assert new.count(old) == 1, (rel, new.count(old), old[:80])
        new = new.replace(old, rep)
    edited[rel] = new
    dst = HERE / "variants" / NAME / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(new, encoding="utf-8")
    out += difflib.unified_diff(src.splitlines(True), new.splitlines(True), f"a/{rel}", f"b/{rel}", n=3)
(HERE / "diffs" / f"{NAME}.diff").write_text("".join(out), encoding="utf-8")

# the coverage test's parsing, copied
ROW_FLAG_RE = re.compile(r"`(--[a-zA-Z0-9][\w-]*)`|<code>(--[a-zA-Z0-9][\w-]*)</code>")


def doc_rows(text):
    rows = [re.findall(r"<td[^>]*>(.*?)</td>", r, re.S) for r in re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.S)]
    return [c for c in rows if c]


def flags_in(cells):
    return {m.group(1) or m.group(2) for c in cells for m in ROW_FLAG_RE.finditer(c)}


fields = set()
for f in (TREE / "python/sglang/srt/arg_groups/fields").glob("*.py"):
    fields |= {"--" + n.replace("_", "-") for n in re.findall(r"^    (\w+): A\[", f.read_text(), re.M)}
before, after = doc_rows((TREE / DOC).read_text(encoding="utf-8-sig")), doc_rows(edited[DOC])
assert all(len(c) == 4 for c in after), "a row without four cells"
new_args = flags_in(c[0] for c in after) - flags_in(c[0] for c in before)
mentioned = flags_in(x for c in after for x in c) - flags_in(x for c in before for x in c)
assert new_args == {"--layernorm-sp-min-tokens", "--expert-distribution-recorder-min-tokens"}, new_args
assert mentioned <= fields, mentioned - fields
missing = sorted(f for f in ("--layernorm-sp-min-tokens", "--expert-distribution-recorder-min-tokens")
                 if f not in flags_in(c[0] for c in before))
print(f"rows {len(before)} -> {len(after)}, all four cells; rows added for {sorted(new_args)}; newly mentioned "
      f"flags all fields: {sorted(mentioned)}")
print(f"wt-b's page has no row for {missing}: test_no_new_undocumented_flags fails on patch-M as it stands")
print("diff 07:", sum(l.startswith("+") and not l.startswith("+++") for l in out), "added,",
      sum(l.startswith("-") and not l.startswith("---") for l in out), "removed")
