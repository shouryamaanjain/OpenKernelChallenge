"""Batch 35: what dropping each patch-M leftover would shrink the patch by. A measuring tool, not a proposed diff:
for each variant it edits copies of the wt-b files (scratch/, minimal removal as leftovers.md describes), formats
them with the pinned ruff, byte-compiles them, regenerates each file's section of the patch against base 297e54fd
with git diff, and compares bytes and lines with the section patch-M has for that file (checked to be identical to
the regenerated one first). Run: python3 -I measure_leftovers.py"""
import pathlib
import py_compile
import re
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
SERVING = HERE.parent.parent
TREE = SERVING / "wt-b"
PATCH = SERVING / "patch-M.diff"
BASE_REV = "297e54fd"
RUFF = "/home/ubuntu/.cache/uv/archive-v0/79FqZcbtA8cx42bH/bin/ruff"
SCRATCH = HERE / "scratch"
MS = "python/sglang/srt/models/muse_spark.py"
LSP = "python/sglang/srt/layers/layernorm_sp.py"
HOOK = "python/sglang/srt/arg_groups/layernorm_sp_hook.py"


def between(text: str, start: str, end: str, *, include_end: bool = True) -> str:
    i = text.index(start)
    j = text.index(end, i) + (len(end) if include_end else 0)
    assert text.count(start) == 1, start
    return text[i:j]


def static_placement(files: dict[str, str]) -> None:
    t = files[MS]
    t = t.replace("import logging\nimport re\nfrom typing", "import logging\nfrom typing")
    old = between(t, '_LAYER_INDEX = re.compile(', "return None if torch.equal(placement, trivial) else placement\n")
    t = t.replace(old, '''def _check_expert_location(config: MuseSparkTextConfig) -> None:
    """Muse Spark keeps one copy of every expert and starts from the trivial placement."""
    metadata = get_global_expert_location_metadata()
    if metadata is None:
        return
    if metadata.num_physical_experts != config.num_local_experts:
        raise ValueError(
            "Muse Spark keeps one copy of every expert: "
            "--ep-num-redundant-experts is not supported."
        )
    placement = metadata.physical_to_logical_map_cpu
    trivial = torch.arange(config.num_local_experts, device=placement.device).expand_as(
        placement
    )
    if not torch.equal(placement, trivial):
        raise ValueError("Muse Spark does not support --init-expert-location.")
''')
    for old, new in (
        ("def _logical_to_physical_experts(\n    *, config: MuseSparkTextConfig, layer_idx: int\n)",
         "def _logical_to_physical_experts(*, layer_idx: int)"),
        ("    if _static_expert_placement(config) is None and not get_exec().moe.enable_eplb:\n",
         "    if not get_exec().moe.enable_eplb:\n"),
        ('"created at startup, which elastic EP replaces: use neither "\n'
         '            "--init-expert-location nor --enable-eplb with an elastic EP backend."',
         '"created at startup, which elastic EP replaces: do not use --enable-eplb "\n'
         '            "with an elastic EP backend."'),
        ("_logical_to_physical_experts(\n            config=config, layer_idx=layer_idx\n        )",
         "_logical_to_physical_experts(layer_idx=layer_idx)"),
    ):
        assert t.count(old) == 1, old
        t = t.replace(old, new)
    old = between(t, "        self.expert_placement = _static_expert_placement(config)\n",
                  '"checkpoints only, whose expert weights are stacked per layer."\n            )\n')
    t = t.replace(old, "        _check_expert_location(config)\n")
    old = between(t, "        if (\n            self.expert_placement is not None\n",
                  "0, logical_ids.to(loaded_weight.device)\n            )\n")
    t = t.replace(old, "")
    assert "expert_placement" not in t and "_LAYER_INDEX" not in t and "--init-expert-location" in t
    files[MS] = t


def sp_in_graphs(files: dict[str, str], *, drop_full_rejection: bool) -> None:
    t = files[LSP]
    for old, new in (
        ("from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (\n"
         "    eager_on_graph,\n)\n", ""),
        ("    # Run the plain collectives between the segments of a breakable prefill\n"
         "    # graph instead of capturing them.\n    eager_collectives: bool = False\n", ""),
        ("    *, min_tokens: int, fused_collectives: bool, eager_collectives: bool = False\n",
         "    *, min_tokens: int, fused_collectives: bool\n"),
        ("    _sp_config.eager_collectives = eager_collectives\n", ""),
        # sp_exit_gather back to the base text
        ("    tp_size = get_parallel().tp_group.world_size\n    if tp_size == 1:\n        return hidden_states[:num_tokens]",
         "    tp_group = get_parallel().tp_group\n    tp_size = tp_group.world_size\n    if tp_size == 1:\n"
         "        return hidden_states[:num_tokens]"),
        ("    if _sp_config.eager_collectives:\n        _eager_all_gather_into(output, hidden_states)\n"
         "    else:\n        _all_gather_into(output, hidden_states)\n",
         "    tp_group.all_gather_into_tensor(output, hidden_states)\n"),
        ("    if _sp_config.eager_collectives:\n        _eager_reduce_scatter_into(output, partial)\n"
         "    else:\n        _reduce_scatter_into(output, partial)\n",
         "    get_parallel().tp_group.reduce_scatter_tensor(output, partial)\n"),
    ):
        assert t.count(old) == 1, old
        t = t.replace(old, new)
    t = t.replace(between(t, "def _all_gather_into(", "def sp_exit_gather(", include_end=False), "")
    assert "eager" not in t, [l for l in t.splitlines() if "eager" in l]
    files[LSP] = t
    old = "                eager_collectives=True,\n"
    assert files[MS].count(old) == 1
    files[MS] = files[MS].replace(old, "")
    if drop_full_rejection:
        h = files[HOOK]
        old = between(h, '        if cfg.moe_runner_backend == "marlin":\n', "            return\n")
        h = h.replace(old, '        if cfg.moe_runner_backend == "marlin":\n            return\n')
        files[HOOK] = h


VARIANTS = {
    "A_static_placement": lambda f: static_placement(f),
    "B1_sp_in_graphs": lambda f: sp_in_graphs(f, drop_full_rejection=False),
    "B2_sp_in_graphs_and_full_rejection": lambda f: sp_in_graphs(f, drop_full_rejection=True),
}


def patch_sections() -> dict[str, str]:
    text = PATCH.read_text()
    out = {}
    for part in re.split(r"(?=^diff --git )", text, flags=re.M):
        if part.startswith("diff --git"):
            out[part.split(" b/", 1)[1].split("\n", 1)[0]] = part
    return out


def body(diff: str) -> str:
    return diff[diff.index("\n@@") + 1:]


def git_diff(rel: str, a: pathlib.Path, b: pathlib.Path) -> str:
    r = subprocess.run(["git", "diff", "--no-index", "--no-color", "-U3", str(a), str(b)], capture_output=True,
                       text=True)
    assert r.returncode in (0, 1), r.stderr
    return r.stdout


def stats(s: str) -> tuple[int, int, int, int]:
    lines = s.splitlines()
    return (len(s.encode()), len(lines), sum(l.startswith("+") and not l.startswith("+++") for l in lines),
            sum(l.startswith("-") and not l.startswith("---") for l in lines))


sections = patch_sections()
total_bytes, total_lines = len(PATCH.read_bytes()), len(PATCH.read_text().splitlines())
shutil.rmtree(SCRATCH, ignore_errors=True)
for rel in (MS, LSP, HOOK):
    for kind, text in (("base", subprocess.run(["git", "-C", str(TREE), "show", f"{BASE_REV}:{rel}"],
                                               capture_output=True, text=True, check=True).stdout),
                       ("current", (TREE / rel).read_text())):
        p = SCRATCH / kind / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    regen = git_diff(rel, SCRATCH / "base" / rel, SCRATCH / "current" / rel)
    assert body(regen) == body(sections[rel]), f"regenerated section of {rel} differs from patch-M's"
print(f"patch-M: {total_bytes} bytes, {total_lines} lines; regenerated sections of the 3 files match patch-M's")

for name, apply in VARIANTS.items():
    files = {rel: (TREE / rel).read_text() for rel in (MS, LSP, HOOK)}
    before = dict(files)
    apply(files)
    db = dl = 0
    print(f"\n{name}:")
    for rel, text in files.items():
        if text == before[rel]:
            continue
        p = SCRATCH / name / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        text = subprocess.run([RUFF, "format", "--no-cache", "--stdin-filename", rel, "-"], input=text,
                              capture_output=True, text=True, check=True).stdout
        p.write_text(text)
        py_compile.compile(str(p), doraise=True, cfile=str(p) + "c")
        pathlib.Path(str(p) + "c").unlink()
        old = body(sections[rel])
        new_diff = git_diff(rel, SCRATCH / "base" / rel, p)
        new = body(new_diff) if new_diff else ""
        (ob, ol, oa, orm), (nb, nl, na, nr) = stats(old), stats(new)
        # a section that vanishes also drops its 4 header lines
        hdr = stats(sections[rel][:len(sections[rel]) - len(old)]) if not new else (0, 0, 0, 0)
        db += ob - nb + hdr[0]
        dl += ol - nl + hdr[1]
        print(f"  {rel}: patch section {ob} B / {ol} lines (+{oa} -{orm}) -> {nb} B / {nl} lines (+{na} -{nr})"
              f"{' (section gone)' if not new else ''}; the file itself {len(before[rel].splitlines())} -> "
              f"{len(text.splitlines())} lines")
    print(f"  patch shrinks by {db} bytes and {dl} lines ({100 * db / total_bytes:.2f}% of the bytes)")
