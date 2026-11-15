"""Batch 57 job 1: size diet for patch-W, measured as Batch 35 did (CPU only).

For each diet item it edits copies of snap-W1's files, formats edited Python with the pinned ruff (0.15.1, repo
defaults), byte-compiles them, regenerates each file's section of the patch against base 297e54fd with `git diff`
(after first checking that every regenerated section equals patch-W's byte for byte), and reports the bytes and lines
the patch loses. It writes each item as a diff against snap-W1 (`diet/<item>.diff`, apply with `patch -p1` or
`git apply` in the snap-W1 tree) and checks that the diff applies to a copy and reproduces the edited files.
Run: python3 -I measure.py
"""
import pathlib
import py_compile
import re
import shutil
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
SERVING = HERE.parent.parent.parent
TREE = SERVING / "snap-W1"
REPO = SERVING / "sglang"
PATCH = SERVING / "patch-W.diff"
BASE_REV = "297e54fd"
RUFF = "/home/ubuntu/.cache/uv/archive-v0/79FqZcbtA8cx42bH/bin/ruff"
WORK = HERE / "work"
P = "python/sglang/"
MS = P + "srt/models/muse_spark.py"
OMNI = P + "srt/models/muse_spark_omni.py"
FP4 = P + "srt/layers/muse_spark/muse_spark_fp4_moe.py"
LOC = P + "srt/eplb/expert_location.py"
DIST = P + "srt/eplb/expert_distribution.py"
MGR = P + "srt/eplb/eplb_manager.py"
ALGS = P + "srt/eplb/eplb_algorithms/__init__.py"
SWAP = P + "srt/eplb/eplb_algorithms/swap.py"
EXEC = P + "srt/arg_groups/fields/exec_.py"
ORDER = P + "srt/arg_groups/field_order.py"
PHOOK = P + "srt/arg_groups/parallel_hook.py"
PAR = P + "srt/arg_groups/fields/parallel.py"
STAGED = P + "kernels/jit/csrc/kvcacheio/staged_write_back.cuh"
ENV = P + "srt/environ.py"
GCR = P + "srt/model_executor/runner/base_cuda_graph_runner.py"
DFL = P + "srt/models/dflash.py"


def sub(t: str, old: str, new: str) -> str:
    assert t.count(old) == 1, (t.count(old), old[:200])
    return t.replace(old, new)


def cut(t: str, start: str, end: str, new: str = "") -> str:
    """Replace the unique span from `start` through `end` (inclusive) with `new`."""
    assert t.count(start) == 1, start[:200]
    i = t.index(start)
    j = t.index(end, i) + len(end)
    return t[:i] + new + t[j:]


def base_text(rel: str) -> str:
    r = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_REV}:{rel}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


# ---------------------------------------------------------------- (a) static placement
CHECK = '''def _check_expert_location(config: MuseSparkTextConfig) -> None:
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
'''


def static_placement(f: dict) -> None:
    t = f[MS]
    t = sub(t, "import logging\nimport re\nfrom typing", "import logging\nfrom typing")
    t = cut(t, "_LAYER_INDEX = re.compile(", "return None if torch.equal(placement, trivial) else placement\n", CHECK)
    t = sub(t, "def _logical_to_physical_experts(\n    *, config: MuseSparkTextConfig, layer_idx: int\n)",
            "def _logical_to_physical_experts(*, layer_idx: int)")
    t = sub(t, "    if _static_expert_placement(config) is None and not get_exec().moe.enable_eplb:\n",
            "    if not get_exec().moe.enable_eplb:\n")
    t = sub(t, '"created at startup, which elastic EP replaces: use neither "\n'
               '            "--init-expert-location nor --enable-eplb with an elastic EP backend."',
            '"created at startup, which elastic EP replaces: do not use --enable-eplb "\n'
            '            "with an elastic EP backend."')
    t = sub(t, "_logical_to_physical_experts(\n            config=config, layer_idx=layer_idx\n        )",
            "_logical_to_physical_experts(layer_idx=layer_idx)")
    t = cut(t, "        self.expert_placement = _static_expert_placement(config)\n",
            '"checkpoints only, whose expert weights are stacked per layer."\n            )\n',
            "        _check_expert_location(config)\n")
    t = cut(t, "        if (\n            self.expert_placement is not None\n",
            "0, logical_ids.to(loaded_weight.device)\n            )\n")
    assert "expert_placement" not in t and "_LAYER_INDEX" not in t
    f[MS] = t


# ---------------------------------------------------------------- (b) online rebalancer on Muse
def rebalancer(f: dict) -> None:
    t = f[MS]
    t = sub(t, "import logging\nimport re\nfrom typing", "import logging\nfrom typing")
    t = cut(t, "from sglang.srt.eplb.expert_distribution import (\n",
            "    get_global_expert_location_metadata,\n)\n")
    t = sub(t, "from sglang.srt.runtime_context import get_exec, get_forward, get_memory, get_parallel\n",
            "from sglang.srt.runtime_context import get_forward, get_memory, get_parallel\n")
    t = cut(t, '_LAYER_INDEX = re.compile(r"\\.layers\\.(\\d+)\\.")\n\n\n',
            "        layer_idx\n    ]\n\n\n")
    t = cut(t, "        self.logical_to_physical_expert = _logical_to_physical_experts(\n",
            "config=config, layer_idx=layer_idx\n        )\n")
    t = sub(t, "            op.set_local_expert_mapping(self.logical_to_physical_expert)\n", "")
    t = cut(t, "            if self.logical_to_physical_expert is not None:\n",
            "                    ][capture_topk_ids]\n                )\n")
    t = sub(t, "        self._record_expert_load(topk_ids)\n", "")
    t = sub(t, "        self._record_expert_load(routes.topk_ids)\n", "")
    t = cut(t, "    def _record_expert_load(self, topk_ids: torch.Tensor) -> None:\n",
            "            recorder.on_select_experts(topk_ids=topk_ids)\n\n")
    t = cut(t, "        self.expert_placement = _static_expert_placement(config)\n",
            '"checkpoints only, whose expert weights are stacked per layer."\n            )\n')
    t = cut(t, "    @classmethod\n    def get_model_config_for_expert_location(cls, config):\n",
            "            and layer.mlp.experts.use_experts_kernel\n        }\n\n")
    t = cut(t, "        if (\n            self.expert_placement is not None\n",
            "0, logical_ids.to(loaded_weight.device)\n            )\n")
    for gone in ("expert_placement", "_LAYER_INDEX", "logical_to_physical_expert", "_record_expert_load",
                 "recorder", "expert_location", "get_exec"):
        assert gone not in t, gone
    f[MS] = t
    f[OMNI] = cut(f[OMNI], "    @classmethod\n    def get_model_config_for_expert_location(cls, config):\n",
                  "config.text_config)\n\n")
    f[FP4] = cut(f[FP4], "    def expert_weights(self) -> list[torch.Tensor]:\n", "            self.down_proj_input_scale,\n        ]\n\n")
    for rel in (LOC, DIST, MGR, ALGS, PHOOK):
        f[rel] = base_text(rel)
    f[SWAP] = None
    t = f[EXEC]
    t = cut(t, "    eplb_algorithm: A[\n        str,\n        \"EPLB algorithm: auto,", '    ] = "auto"\n',
            '    eplb_algorithm: A[str, "Chosen EPLB algorithm"] = "auto"\n')
    t = cut(t, "    expert_distribution_recorder_min_tokens: A[\n", "    ] = None\n")
    f[EXEC] = t
    f[ORDER] = sub(f[ORDER], '    "expert_distribution_recorder_min_tokens",\n', "")


# ---------------------------------------------------------------- (c) help text
HELP_SP = '''        "Prefill only; supports Qwen3 dense and Muse Spark ModelOpt NVFP4 with "
        "TP4/EP4 or TP8/EP8 on NVLink/NVSwitch, with the FlashInfer TRT-LLM MoE "
        "runner and FlashInfer A2A or MegaMoE, or with the Marlin runner.",
    ] = False
    layernorm_sp_min_tokens: A[
        Optional[int],
        "Prefill forwards with fewer rows stay replicated under --enable-layernorm-sp. "
        "Default: 4096 for Muse Spark with the Marlin runner, else 0.",
    ] = None
    layernorm_sp_replicate_o_proj: A[
        bool,
        "Muse Spark, --enable-layernorm-sp, Marlin runner: hold the full o_proj on "
        "every rank and send head outputs to the rows' owners in place of the "
        "reduce-scatter.",
    ] = False
    layernorm_sp_lend_experts: A[
        bool,
        "Muse Spark, --enable-layernorm-sp, Marlin runner: in large prefill passes the "
        "busiest ranks lend experts to the idlest (CUDA IPC). Not with EPLB or "
        "deterministic inference.",
    ] = False
'''


def help_text(f: dict) -> None:
    f[PAR] = cut(f[PAR], '        "Prefill only; supports Qwen3 dense and Muse Spark ModelOpt NVFP4 with "\n',
                 '        "reads the owner\'s weights through CUDA IPC. Not with EPLB or deterministic "\n'
                 '        "inference.",\n    ] = False\n', HELP_SP)


# ---------------------------------------------------------------- (c2) env kill switches the judge cannot set
def env_switches(f: dict) -> None:
    f[ENV] = base_text(ENV)
    f[FP4] = sub(f[FP4], "from sglang.srt.environ import envs\n", "")
    f[FP4] = sub(f[FP4], "            and envs.SGLANG_OPT_MUSE_SPARK_NVFP4_EXPERTS_KERNEL.get()\n", "")
    f[MS] = sub(f[MS], "            envs.SGLANG_OPT_MUSE_SPARK_VERIFY_ATTENTION.get()\n            and torch.cuda",
                "            torch.cuda")
    f[DFL] = sub(f[DFL], "from sglang.srt.environ import envs\n", "")
    f[DFL] = sub(f[DFL], "            envs.SGLANG_OPT_DFLASH_SPLIT_FC.get()\n            and get_parallel()",
                 "            get_parallel()")
    assert "envs." not in f[FP4] and "envs." not in f[DFL]


# ---------------------------------------------------------------- (c3) EPLB help text (only without item b)
def eplb_help(f: dict) -> None:
    t = f[EXEC]
    t = cut(t, '        "EPLB algorithm: auto,', '    ] = "auto"\n',
            '        "EPLB algorithm: auto, deepseek[_hierarchical], deepseek_vec[_hierarchical], "\n'
            '        "elasticity_aware[_hierarchical], or swap (moves single experts; no redundant "\n'
            '        "experts, no DP attention).",\n    ] = "auto"\n')
    t = cut(t, '        "Record only prefill passes of at least this many tokens, and count only those "\n',
            '    ] = None\n',
            '        "Record and count only prefill passes of at least this many tokens. "\n'
            '        "Default: 4096 with --eplb-algorithm swap, else every pass.",\n    ] = None\n')
    f[EXEC] = t


# ---------------------------------------------------------------- (c4) GC help and docstring back to base wording
def gc_text(f: dict) -> None:
    base_exec = base_text(EXEC)
    old_help = [l for l in f[EXEC].splitlines(True) if "Enable garbage collection during CUDA graph capture" in l]
    new_help = [l for l in base_exec.splitlines(True) if "Enable garbage collection during CUDA graph capture" in l]
    assert len(old_help) == 1 and len(new_help) == 1
    f[EXEC] = sub(f[EXEC], old_help[0], new_help[0])
    f[GCR] = sub(f[GCR], "    Clean up first. If GC is disabled during capture, freeze the remaining\n"
                         "    objects and pause automatic collection until capture ends.\n",
                 "    Clean up first, then freeze remaining objects from being included in\n"
                 "    future collections if GC is disabled during capture.\n")


# ---------------------------------------------------------------- (e) HiCache run-copy backport (only with the tier off)
def staged_backport(f: dict) -> None:
    f[STAGED] = base_text(STAGED)


ITEMS = {
    "a_static_placement": static_placement,
    "b_rebalancer_on_muse": rebalancer,
    "c_help_text": help_text,
    "c2_env_switches": env_switches,
    "c3_eplb_help": eplb_help,
    "c4_gc_text": gc_text,
    "e_hicache_run_copy": staged_backport,
}


# ---------------------------------------------------------------- measuring
def sections() -> dict:
    out = {}
    for part in re.split(r"(?=^diff --git )", PATCH.read_text(), flags=re.M):
        if part.startswith("diff --git"):
            out[part.split(" b/", 1)[1].split("\n", 1)[0]] = part
    return out


def body(d: str) -> str:
    return d[d.index("\n@@") + 1:] if "\n@@" in d else ""


def git_diff(a: str, b: str) -> str:
    r = subprocess.run(["git", "diff", "--no-index", "--no-color", "-U3", a, b], capture_output=True, text=True)
    assert r.returncode in (0, 1), r.stderr
    return r.stdout


def write(p: pathlib.Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def fmt_check(rel: str, text: str) -> str:
    if not rel.endswith(".py"):
        return text
    out = subprocess.run([RUFF, "format", "--no-cache", "--stdin-filename", rel, "-"], input=text,
                         capture_output=True, text=True, check=True, cwd=str(REPO)).stdout
    return out


def main() -> None:
    secs = sections()
    total = len(PATCH.read_bytes())
    shutil.rmtree(WORK, ignore_errors=True)
    touched = sorted({MS, OMNI, FP4, LOC, DIST, MGR, ALGS, SWAP, EXEC, ORDER, PHOOK, PAR, STAGED, ENV, DFL, GCR})
    for rel in touched:
        write(WORK / "base" / rel, base_text(rel))
        cur = (TREE / rel).read_text()
        write(WORK / "cur" / rel, cur)
        if rel.endswith(".py"):
            assert fmt_check(rel, cur) == cur, f"{rel}: snap-W1 is not ruff-clean"
        a = str(WORK / "base" / rel) if base_text(rel) else "/dev/null"
        assert body(git_diff(a, str(WORK / "cur" / rel))) == body(secs[rel]), f"{rel}: section differs"
    print(f"patch-W: {total} bytes; regenerated sections of the {len(touched)} files equal patch-W's; snap-W1's touched "
          "Python files are ruff-clean")
    combined = {}
    for name, fn in ITEMS.items():
        files = {rel: (TREE / rel).read_text() for rel in touched}
        before = dict(files)
        fn(files)
        saved = lines = 0
        out_diff = []
        print(f"\n{name}:")
        for rel in touched:
            new = files[rel]
            if new == before[rel]:
                continue
            p = WORK / name / rel
            if new is None:
                db, dl = len(secs[rel].encode()), len(secs[rel].splitlines())
                print(f"  {rel}: section gone ({db} B, {dl} lines); file deleted")
                d = git_diff(str(WORK / "cur" / rel), "/dev/null")
            else:
                new = fmt_check(rel, new)
                write(p, new)
                if rel.endswith(".py"):
                    py_compile.compile(str(p), doraise=True, cfile=str(p) + "c")
                    pathlib.Path(str(p) + "c").unlink()
                a = str(WORK / "base" / rel) if base_text(rel) else "/dev/null"
                regen = git_diff(a, str(p))
                old_b, new_b = body(secs[rel]), body(regen)
                if not new_b:
                    db, dl = len(secs[rel].encode()), len(secs[rel].splitlines())
                    print(f"  {rel}: section gone ({db} B, {dl} lines)")
                else:
                    db = len(old_b.encode()) - len(new_b.encode())
                    dl = len(old_b.splitlines()) - len(new_b.splitlines())
                    print(f"  {rel}: section {len(old_b.encode())} -> {len(new_b.encode())} B ({db:+d} saved), "
                          f"{len(old_b.splitlines())} -> {len(new_b.splitlines())} lines")
                d = git_diff(str(WORK / "cur" / rel), str(p))
            saved += db
            lines += dl
            d = re.sub(r"^diff --git a/\S+ b/\S+", f"diff --git a/{rel} b/{rel}", d, count=1, flags=re.M)
            d = re.sub(r"^--- a/\S+", f"--- a/{rel}", d, count=1, flags=re.M)
            d = re.sub(r"^\+\+\+ b/\S+", f"+++ b/{rel}", d, count=1, flags=re.M)
            d = re.sub(r"^\+\+\+ /dev/null", "+++ /dev/null", d, count=1, flags=re.M)
            out_diff.append(d)
            combined.setdefault(name, {})[rel] = new
        (HERE / f"{name}.diff").write_text("".join(out_diff))
        print(f"  patch shrinks by {saved} bytes and {lines} lines -> {total - saved} bytes "
              f"({400000 - (total - saved)} B of headroom)")
        # the diff applies to a copy of snap-W1's files and reproduces the edited ones
        chk = WORK / f"apply-{name}"
        for rel in combined[name]:
            write(chk / rel, (TREE / rel).read_text())
        r = subprocess.run(["git", "apply", str(HERE / f"{name}.diff")], cwd=str(chk), capture_output=True,
                           text=True)
        assert r.returncode == 0, r.stderr + r.stdout
        for rel, new in combined[name].items():
            if new is None:
                assert not (chk / rel).exists(), rel
            else:
                assert (chk / rel).read_text() == (WORK / name / rel).read_text(), rel
        print(f"  {name}.diff applies to snap-W1 and reproduces the edited files")


COMBOS = {
    "unconditional (a + c + c2 + c3 + c4)": ("a_static_placement", "c_help_text", "c2_env_switches", "c3_eplb_help",
                                             "c4_gc_text"),
    "with lending adopted (b + c + c2 + c4)": ("b_rebalancer_on_muse", "c_help_text", "c2_env_switches", "c4_gc_text"),
    "with lending and the host tier off (b + c + c2 + c4 + e)": ("b_rebalancer_on_muse", "c_help_text",
                                                                "c2_env_switches", "c4_gc_text", "e_hicache_run_copy"),
}


def combos() -> None:
    """Apply the items' diffs one after the other to a copy of snap-W1's files, then regenerate the whole patch
    section by section and measure it."""
    secs = sections()
    total = len(PATCH.read_bytes())
    touched = sorted({MS, OMNI, FP4, LOC, DIST, MGR, ALGS, SWAP, EXEC, ORDER, PHOOK, PAR, STAGED, ENV, DFL, GCR})
    for label, names in COMBOS.items():
        chk = WORK / ("combo-" + "-".join(n.split("_")[0] for n in names))
        shutil.rmtree(chk, ignore_errors=True)
        for rel in touched:
            write(chk / rel, (TREE / rel).read_text())
        for n in names:
            r = subprocess.run(["git", "apply", str(HERE / f"{n}.diff")], cwd=str(chk), capture_output=True, text=True)
            assert r.returncode == 0, (label, n, r.stderr)
        new_total = total
        for rel in touched:
            p = chk / rel
            if not p.exists():
                new_total -= len(secs[rel].encode())
                continue
            text = p.read_text()
            if rel.endswith(".py"):
                assert fmt_check(rel, text) == text, (label, rel, "not ruff-clean after stacking")
                py_compile.compile(str(p), doraise=True, cfile=str(p) + "c")
                pathlib.Path(str(p) + "c").unlink()
            a = str(WORK / "base" / rel) if base_text(rel) else "/dev/null"
            new_b = body(git_diff(a, str(p)))
            old_b = body(secs[rel])
            new_total -= len(secs[rel].encode()) if not new_b else len(old_b.encode()) - len(new_b.encode())
        print(f"\n{label}: diffs stack cleanly (git apply in order), stacked files ruff-clean and byte-compiled; "
              f"patch {total} -> {new_total} bytes, {total - new_total} saved, headroom {400000 - new_total} B")


if __name__ == "__main__":
    main()
    combos()
