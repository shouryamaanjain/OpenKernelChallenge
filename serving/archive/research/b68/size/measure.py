"""Batch 68 job 4: size of the decode-replica feature in wt-m (base patch-V5) and the cuts that make room for it.
Freezes wt-m's index (== patch-V5) and working tree, and snap-V5 / snap-W3; measures V5 / W3 + wt-m's kernel change with
items b and c2 and Batch 62's comment trim (edit 7 rebased onto the current stage_token comment). Full patches as
rig/build_patch.sh writes them. CPU only; the real trees are read only.
"""
import hashlib
import importlib.util
import json
import os
import pathlib
import py_compile
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
SERVING = HERE.parent.parent.parent
WORK = HERE / "work"
SRC = WORK / "src"
GITDIR = WORK / "scratch.git"
REPO = SERVING / "sglang"
BASE_REV = "297e54fd"
RUFF = "/home/ubuntu/.cache/uv/archive-v0/79FqZcbtA8cx42bH/bin/ruff"
ISORT = "/home/ubuntu/.cache/uv/archive-v0/F2f4-Uqn_vCFsNC1/bin/isort"
CLANG_FORMAT = "/home/ubuntu/.cache/uv/archive-v0/LyBwF2rht2peIYoj/bin/clang-format"  # 20.1.7, the pre-commit pin
ISORT_CFG = SERVING / "wt-i" / ".isort.cfg"
ENV = dict(os.environ, GIT_OPTIONAL_LOCKS="0", LC_ALL="C")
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
ENVF = P + "srt/environ.py"
GCR = P + "srt/model_executor/runner/base_cuda_graph_runner.py"
DFL = P + "srt/models/dflash.py"
VARIANTS = {"snap-V5": SERVING / "patch-V5.diff", "snap-W3": SERVING / "patch-W3.diff",
            "wt-m-index": SERVING / "patch-V5.diff", "wt-m-full": None}
KERNEL_FILES = (
    "python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts.cuh",
    "python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts_launch.cuh",
    "python/sglang/kernels/jit/csrc/muse_spark/nvfp4_experts_routes.cuh",
    "python/sglang/kernels/ops/moe/muse_spark_nvfp4_experts.py",
)


def run(cmd, **kw):
    kw.setdefault("env", ENV)
    r = subprocess.run(cmd, capture_output=True, **kw)
    return r


def git(*args, index=None, input=None):
    env = dict(ENV)
    if index is not None:
        env["GIT_INDEX_FILE"] = str(index)
    r = subprocess.run(["git", f"--git-dir={GITDIR}", *args], capture_output=True, env=env, input=input)
    assert r.returncode == 0, (args, r.stderr.decode())
    return r.stdout


def base_text(rel: str) -> str:
    r = run(["git", "-C", str(REPO), "show", f"{BASE_REV}:{rel}"])
    return r.stdout.decode() if r.returncode == 0 else ""


# ---------------------------------------------------------------- frozen sources
def wtj_uncommitted() -> bytes:
    r = run(["git", "-C", str(SERVING / "wt-j"), "diff", "--", "python/sglang"])
    assert r.returncode == 0, r.stderr
    return r.stdout


def collect_dir(name: str, root: pathlib.Path) -> dict:
    """Files under root/python/sglang that differ from base (content, symlink target or mode), copied to SRC/name."""
    base = {}
    for line in git("ls-tree", "-r", BASE_REV, "python/sglang").decode().splitlines():
        meta_, path = line.split("\t", 1)
        mode, _, sha = meta_.split()
        base[path] = (mode, sha)
    here = {}
    for f in (root / "python/sglang").rglob("*"):
        rel = str(f.relative_to(root))
        if "__pycache__" in rel or rel.endswith(".pyc") or (f.is_dir() and not f.is_symlink()):
            continue
        here[rel] = f
    regular = sorted(rel for rel, f in here.items() if not f.is_symlink())
    shas = git("hash-object", "--no-filters", "--stdin-paths",
               input="".join(str(here[rel]) + "\n" for rel in regular).encode()).decode().split()
    files = {}
    for rel, sha in zip(regular, shas):
        mode = "100755" if os.access(here[rel], os.X_OK) else "100644"
        if base.get(rel) != (mode, sha):
            data = here[rel].read_bytes()
            p = SRC / name / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            files[rel] = {"mode": mode, "sha256": hashlib.sha256(data).hexdigest()[:16],
                          "status": "M" if rel in base else "A"}
    for rel, f in here.items():
        if f.is_symlink():
            target = os.readlink(f).encode()
            assert base.get(rel, ("",))[0] == "120000", f"{rel}: symlink not in base"
            assert git("cat-file", "-p", base[rel][1]) == target, f"{rel}: symlink target changed"
    for rel in base:
        if rel not in here:
            files[rel] = None
    return files


def collect_git(tree: pathlib.Path, name: str, cached: bool) -> dict:
    args = ["git", "-C", str(tree), "diff", "--name-status", "--no-renames"] + (["--cached"] if cached else [])
    r = run(args + [BASE_REV, "--", "python/sglang"])
    assert r.returncode == 0, r.stderr
    files = {}
    for line in r.stdout.decode().splitlines():
        st, rel = line.split("\t")
        if st == "D":
            files[rel] = None
            continue
        if cached:
            data = run(["git", "-C", str(tree), "show", f":{rel}"]).stdout
            mode = run(["git", "-C", str(tree), "ls-files", "-s", "--", rel]).stdout.decode().split()[0]
        else:
            data = (tree / rel).read_bytes()
            mode = "100755" if os.access(tree / rel, os.X_OK) else "100644"
        p = SRC / name / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        files[rel] = {"mode": mode, "sha256": hashlib.sha256(data).hexdigest()[:16], "status": st}
    return files


def wtm_uncommitted() -> bytes:
    r = run(["git", "-C", str(SERVING / "wt-m"), "diff", "--", "python/sglang"])
    assert r.returncode == 0, r.stderr
    return r.stdout


def snapshot() -> None:
    shutil.rmtree(SRC, ignore_errors=True)
    wtm = SERVING / "wt-m"
    untracked = run(["git", "-C", str(wtm), "ls-files", "--others", "--exclude-standard", "--", "python/sglang"])
    assert not untracked.stdout.split(), untracked.stdout
    raw = wtm_uncommitted()
    meta = {name: collect_dir(name, SERVING / name) for name in ("snap-V5", "snap-W3")}
    meta["wt-m-index"] = collect_git(wtm, "wt-m-index", True)
    meta["wt-m-full"] = collect_git(wtm, "wt-m-full", False)
    meta["taken"] = run(["date", "-u", "+%FT%TZ"]).stdout.decode().strip()
    assert wtm_uncommitted() == raw, "wt-m changed while it was being copied: run again"
    (HERE / "wt-m.uncommitted.frozen.diff").write_bytes(raw)
    meta["wt-m-uncommitted-diff"] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    meta["wt-m-mtimes"] = {rel: run(["stat", "-c", "%y", str(wtm / rel)]).stdout.decode().strip()
                           for rel, m in meta["wt-m-full"].items() if m and meta["wt-m-index"].get(rel) != m}
    (SRC / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    print(f"snapshot taken {meta['taken']}; wt-m `git diff -- python/sglang`: {len(raw)} B, sha256 "
          f"{meta['wt-m-uncommitted-diff']['sha256']}")
    for rel, tm in meta["wt-m-mtimes"].items():
        print(f"  {rel}: mtime {tm}, sha256 {meta['wt-m-full'][rel]['sha256']}")


def load(name: str) -> tuple[dict, dict]:
    meta = json.loads((SRC / "meta.json").read_text())[name]
    files = {rel: (None if m is None else (SRC / name / rel).read_text()) for rel, m in meta.items()}
    modes = {rel: m["mode"] for rel, m in meta.items() if m is not None}
    return files, modes


# ---------------------------------------------------------------- whole-patch generation (as rig/build_patch.sh)
def build_index(tag: str, files: dict, modes: dict) -> pathlib.Path:
    """An index of base 297e54fd with `files` (rel -> text, or None = absent) applied."""
    idx = WORK / f"index.{tag}"
    idx.unlink(missing_ok=True)
    git("read-tree", BASE_REV, index=idx)
    lines = []
    for rel, text in sorted(files.items()):
        if text is None:
            if base_text(rel):
                git("update-index", "--force-remove", "--", rel, index=idx)
            continue
        sha = git("hash-object", "-w", "--stdin", input=text.encode()).decode().strip()
        lines.append(f"{modes.get(rel, '100644')} {sha}\t{rel}")
    git("update-index", "--add", "--index-info", index=idx, input=("\n".join(lines) + "\n").encode())
    return idx


def patch_of(tag: str, files: dict, modes: dict) -> bytes:
    idx = build_index(tag, files, modes)
    return git("diff", "--cached", BASE_REV, "--", "python/sglang", index=idx)


def tree_of(tag: str, files: dict, modes: dict) -> str:
    return git("write-tree", index=build_index(tag, files, modes)).decode().strip()


# ---------------------------------------------------------------- edit helpers
def sub(t: str, old: str, new: str) -> str:
    assert t.count(old) == 1, (t.count(old), old[:200])
    return t.replace(old, new)


def cut(t: str, start: str, end: str, new: str = "") -> str:
    """Replace the unique span from `start` through `end` (inclusive) with `new`."""
    assert t.count(start) == 1, (t.count(start), start[:200])
    i = t.index(start)
    j = t.index(end, i) + len(end)
    return t[:i] + new + t[j:]


# ---------------------------------------------------------------- (a) static placement -> identity check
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
    if "import logging\nimport re\nfrom typing" in t:  # V4 (W1-like); W2 dropped it with item a
        t = sub(t, "import logging\nimport re\nfrom typing", "import logging\nfrom typing")
    t = cut(t, "from sglang.srt.eplb.expert_distribution import (\n",
            "    get_global_expert_location_metadata,\n)\n")
    # helpers: V4 has the static placement, W2 the identity check (item a)
    start = "_LAYER_INDEX = re.compile(" if "_LAYER_INDEX = re.compile(" in t else "def _check_expert_location("
    t = cut(t, start, "        layer_idx\n    ]\n\n\n")
    t = cut(t, "        self.logical_to_physical_expert = _logical_to_physical_experts(\n",
            "layer_idx=layer_idx\n        )\n")
    t = sub(t, "            op.set_local_expert_mapping(self.logical_to_physical_expert)\n", "")
    t = cut(t, "            if self.logical_to_physical_expert is not None:\n",
            "                    ][capture_topk_ids]\n                )\n")
    t = sub(t, "        self._record_expert_load(topk_ids)\n", "")
    t = sub(t, "        self._record_expert_load(routes.topk_ids)\n", "")
    t = cut(t, "    def _record_expert_load(self, topk_ids: torch.Tensor) -> None:\n",
            "            recorder.on_select_experts(topk_ids=topk_ids)\n\n")
    if "        _check_expert_location(config)\n" in t:
        t = sub(t, "        _check_expert_location(config)\n", "")
    else:
        t = cut(t, "        self.expert_placement = _static_expert_placement(config)\n",
                '"checkpoints only, whose expert weights are stacked per layer."\n            )\n')
    t = cut(t, "    @classmethod\n    def get_model_config_for_expert_location(cls, config):\n",
            "            and layer.mlp.experts.use_experts_kernel\n        }\n\n")
    if "            self.expert_placement is not None\n" in t:
        t = cut(t, "        if (\n            self.expert_placement is not None\n",
                "0, logical_ids.to(loaded_weight.device)\n            )\n")
    if "get_exec(" not in t:
        t = sub(t, "from sglang.srt.runtime_context import get_exec, get_forward, get_memory, get_parallel\n",
                "from sglang.srt.runtime_context import get_forward, get_memory, get_parallel\n")
    for gone in ("expert_placement", "_LAYER_INDEX", "logical_to_physical_expert", "_record_expert_load",
                 "recorder", "expert_location", "get_exec", "_check_expert_location"):
        assert gone not in t, gone
    f[MS] = t
    f[OMNI] = cut(f[OMNI], "    @classmethod\n    def get_model_config_for_expert_location(cls, config):\n",
                  "config.text_config)\n\n")
    f[FP4] = cut(f[FP4], "    def expert_weights(self) -> list[torch.Tensor]:\n",
                 "            self.down_proj_input_scale,\n        ]\n\n")
    for rel in (LOC, DIST, MGR, ALGS, PHOOK):
        f[rel] = base_text(rel)
    f[SWAP] = None
    t = f[EXEC]
    t = cut(t, "    eplb_algorithm: A[\n        str,\n        \"EPLB algorithm: auto,", '    ] = "auto"\n',
            '    eplb_algorithm: A[str, "Chosen EPLB algorithm"] = "auto"\n')
    t = cut(t, "    expert_distribution_recorder_min_tokens: A[\n", "    ] = None\n")
    f[EXEC] = t
    f[ORDER] = sub(f[ORDER], '    "expert_distribution_recorder_min_tokens",\n', "")


# ---------------------------------------------------------------- (c) help text of the SP flags (W2's wording)
def help_text(f: dict) -> None:
    t = f[PAR]
    reps = [
        ('        "runner and FlashInfer A2A or MegaMoE, or with the Marlin runner and "\n'
         '        "--moe-a2a-backend none: Marlin experts stay rank-local, and prefill "\n'
         '        "forwards below --layernorm-sp-min-tokens rows keep the replicated layout.",\n',
         '        "runner and FlashInfer A2A or MegaMoE, or with the Marlin runner.",\n'),
        ('        "Prefill forwards with fewer rows than this stay replicated under "\n'
         '        "--enable-layernorm-sp. Default: the model\'s choice (0, or 4096 for Muse Spark "\n'
         '        "with the Marlin runner, where smaller forwards keep the custom all-reduce).",\n',
         '        "Prefill forwards with fewer rows stay replicated under --enable-layernorm-sp. "\n'
         '        "Default: 4096 for Muse Spark with the Marlin runner, else 0.",\n'),
    ]
    done = 0
    for old, new in reps:
        if old in t:
            t, done = sub(t, old, new), done + 1
    if "    layernorm_sp_replicate_o_proj: A[\n" in t:
        t, done = cut(t, '        "Hold the full attention output projection on every rank under "\n',
                      '        "per layer and rank.",\n',
                      '        "Muse Spark, --enable-layernorm-sp, Marlin runner: hold the full o_proj on "\n'
                      '        "every rank and send head outputs to the rows\' owners in place of the "\n'
                      '        "reduce-scatter.",\n'), done + 1
    if "    layernorm_sp_lend_experts: A[\n" in t:
        t, done = cut(t, '        "Per-pass expert lending under --enable-layernorm-sp with the Marlin runner "\n',
                      '        "inference.",\n',
                      '        "Muse Spark, --enable-layernorm-sp, Marlin runner: in large prefill passes the "\n'
                      '        "busiest ranks lend experts to the idlest (CUDA IPC). Not with EPLB or "\n'
                      '        "deterministic inference.",\n'), done + 1
    assert done, "no SP help text found"
    f[PAR] = t


# ---------------------------------------------------------------- (c2) env kill switches the judge cannot set
def env_switches(f: dict) -> None:
    f[ENVF] = base_text(ENVF)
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
    "a": static_placement,
    "b": rebalancer,
    "c": help_text,
    "c2": env_switches,
    "c3": eplb_help,
    "c4": gc_text,
    "e": staged_backport,
}


# ---------------------------------------------------------------- checks
def ruff_format(rel: str, text: str) -> str:
    r = run([RUFF, "format", "--no-cache", "--stdin-filename", rel, "-"], input=text.encode(), cwd=str(REPO))
    assert r.returncode == 0, r.stderr.decode()
    return r.stdout.decode()


def ruff_check(rel: str, text: str, select: bool) -> list:
    args = [RUFF, "check", "--no-cache", "--output-format", "concise", "--stdin-filename", rel]
    if select:
        args.append("--select=F401,F821,F823,UP037")
    r = run(args + ["-"], input=text.encode(), cwd=str(REPO))
    out = [l.split(":", 3)[-1].strip() for l in r.stdout.decode().splitlines() if l.startswith(rel)]
    return sorted(out)


def clang_format_clean(rel: str, text: str) -> bool:
    """--style=file resolved from the assumed path inside wt-i (read only): python/sglang/kernels/jit/.clang-format."""
    r = run([CLANG_FORMAT, "--style=file", f"--assume-filename={SERVING / 'wt-i' / rel}"], input=text.encode())
    assert r.returncode == 0, r.stderr.decode()
    return r.stdout.decode() == text


def isort_ok(path: pathlib.Path) -> bool:
    r = run([ISORT, "--settings-path", str(ISORT_CFG), "--check-only", "--diff", str(path)], cwd=str(WORK))
    assert b"skipped" not in r.stdout + r.stderr, (r.stdout + r.stderr).decode()
    return r.returncode == 0


def check_python(rel: str, before: str, after: str, where: pathlib.Path) -> str:
    if not rel.endswith(".py"):
        return ""
    assert ruff_format(rel, after) == after, f"{rel}: not ruff-format clean"
    p = where / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(after)
    py_compile.compile(str(p), doraise=True, cfile=str(p) + "c")
    pathlib.Path(str(p) + "c").unlink()
    notes = []
    if not rel.endswith("__init__.py"):
        sel = ruff_check(rel, after, True)
        assert not sel, (rel, sel)
        notes.append("ruff F401/F821/F823/UP037 clean")
    new = sorted(set(ruff_check(rel, after, False)) - set(ruff_check(rel, before, False)))
    assert not new, (rel, new)
    notes.append("no new default-rule findings")
    assert isort_ok(p), f"{rel}: isort"
    notes.append("isort clean")
    return ", ".join(notes)


def item_diff(tag: str, before: dict, after: dict, modes: dict) -> bytes:
    """The edit as a diff between the variant's tree and the edited tree (paths from the tree root)."""
    ta = tree_of(tag + ".before", before, modes)
    tb = tree_of(tag + ".after", after, modes)
    changed = sorted(rel for rel in after if after[rel] != before.get(rel))
    return git("diff", "--no-renames", ta, tb, "--", *changed)


def apply_checks(tag: str, diff_path: pathlib.Path, before: dict, after: dict, modes: dict) -> None:
    changed = sorted(rel for rel in after if after[rel] != before.get(rel))
    chk = WORK / f"apply-{tag}"
    shutil.rmtree(chk, ignore_errors=True)
    chk.mkdir(parents=True)
    run(["git", "init", "-q", str(chk)])
    for rel in changed:
        if before.get(rel) is not None:
            (chk / rel).parent.mkdir(parents=True, exist_ok=True)
            (chk / rel).write_text(before[rel])
    for args in (["--check"], []):
        r = run(["git", "apply", *args, str(diff_path)], cwd=str(chk))
        assert r.returncode == 0, (tag, args, r.stderr.decode())
    for rel in changed:
        if after[rel] is None:
            assert not (chk / rel).exists(), rel
        else:
            assert (chk / rel).read_text() == after[rel], rel
    # and against the variant's whole index
    idx = build_index(tag + ".before", before, modes)
    env = dict(ENV, GIT_INDEX_FILE=str(idx))
    r = subprocess.run(["git", f"--git-dir={GITDIR}", "apply", "--cached", "--check", str(diff_path)],
                       capture_output=True, env=env)
    assert r.returncode == 0, (tag, "cached", r.stderr.decode())


def routes() -> dict:
    """wt-j's uncommitted change (frozen): path -> working-tree text, for the paths where it differs from the index."""
    full, _ = load("wt-j-full")
    idx, _ = load("wt-j-index")
    return {rel: t for rel, t in full.items() if t != idx.get(rel)}


TRIMMED = HERE / "trimmed"  # trimmed copies of the change's files (comment/whitespace edits only)


def trimmed_change() -> dict:
    """The frozen change with the trimmed files: path -> text, for the change's paths."""
    ch = routes()
    for f in TRIMMED.rglob("*"):
        if f.is_file():
            rel = str(f.relative_to(TRIMMED))
            assert rel in ch, f"{rel} is not part of the change"
            ch[rel] = f.read_text()
    return ch


def replica() -> dict:
    """wt-m's uncommitted kernel change (phase A): its files where they differ from wt-m's index."""
    full, _ = load("wt-m-full")
    idx, _ = load("wt-m-index")
    return {rel: x for rel, x in full.items() if x != idx.get(rel)}


def trim_edits() -> list:
    """Batch 62's 14 comment edits; edit 7 rebased: the stage buffer is now [route][2][32 lanes]."""
    spec = importlib.util.spec_from_file_location("b62_trim", SERVING / "research/b62/diet/trim_edits.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    edits = []
    for n, (rel, tier, old, new) in enumerate(mod.EDITS, 1):
        if n == 7:
            old, new = old.replace("[route][32 lanes][2]", "[route][2][32 lanes]"), new.replace(
                "[route][32 lanes][2]", "[route][2][32 lanes]")
        edits.append((rel, old, new))
    return edits


def apply_trim(files: dict) -> None:
    for rel, old, new in trim_edits():
        assert files[rel].count(old) == 1, (rel, old[:80])
        files[rel] = files[rel].replace(old, new)


def load_start(variant: str, start: str | None) -> dict:
    files, _ = load(variant)
    parts = start.split("+") if start else []
    if "replica" in parts:  # wt-m's kernel change on the variant's tree; its base must be wt-m's index
        idx, _ = load("wt-m-index")
        for rel, text in replica().items():
            assert files[rel] == idx[rel], f"{rel}: {variant} differs from wt-m's index"
            files[rel] = text
    if "trim" in parts:
        apply_trim(files)
    return files


def measure(variant: str, names: tuple, write_as: str | None = None, start: str | None = None) -> int:
    files, modes = load(variant)
    before = dict(files)
    files = load_start(variant, start)
    for n in names:
        ITEMS[n](files)
    for rel in files:
        if files[rel] is not None and files[rel] != before[rel] and rel.endswith(".py"):
            files[rel] = ruff_format(rel, files[rel])
    tag = variant + ("+" + start if start else "") + ("+" + "-".join(names) if names else "")
    notes = {}
    for rel in sorted(files):
        if files[rel] != before[rel] and files[rel] is not None:
            notes[rel] = check_python(rel, before[rel], files[rel], WORK / "edited" / tag)
            if rel.endswith((".cuh", ".cu", ".h", ".cpp")):
                notes[rel] = ("clang-format 20.1.7 clean" if clang_format_clean(rel, files[rel])
                              else "NOT clang-format clean (wt-m work in progress)")
    d = item_diff(tag, before, files, modes)
    out = HERE / (write_as or f"{tag}.diff")
    out.write_bytes(d)
    apply_checks(tag, out, before, files, modes)
    full_patch = patch_of(tag, files, modes)
    size = len(full_patch)
    (WORK / "patches").mkdir(parents=True, exist_ok=True)
    (WORK / "patches" / f"{tag}.patch").write_bytes(full_patch)
    print(f"    full patch: {size} B, sha256 {hashlib.sha256(full_patch).hexdigest()[:16]}")
    base_size = len(patch_of(variant, before, modes))
    extra = ""
    if start:
        start_size = len(patch_of(tag + ".start", load_start(variant, start), modes))
        extra = f" ({start_size} B with {start} alone; items save {start_size - size} B)"
    print(f"  {variant}{' + ' + start if start else ''} + {'+'.join(names) or '-'}: patch {base_size} -> {size} B"
          f"{extra}, change {size - base_size:+d} B, headroom {400000 - size} B; diff {out.name} ({len(d)} B) passes "
          f"git apply --check/apply on a scratch copy and --cached --check on the index")
    for rel in sorted(files):
        if files[rel] is None and before[rel] is not None:
            print(f"    {rel}: deleted")
        elif files[rel] != before[rel] and rel.endswith(".py"):
            print(f"    {rel}: py_compile ok, ruff format clean, {notes[rel]}")
        elif files[rel] != before[rel]:
            what = "reverted to base" if files[rel] == base_text(rel) else "changed (wt-m kernel change)"
            print(f"    {rel}: {what}; {notes[rel]}")
    return size


def sections(patch: bytes) -> dict:
    import re
    out = {}
    for part in re.split(rb"(?=^diff --git )", patch, flags=re.M):
        if part.startswith(b"diff --git"):
            out[part.split(b" b/", 1)[1].split(b"\n", 1)[0].decode()] = len(part)
    return out


def strip_c_comments(text: str) -> str:
    """Drop // and /* */ comments outside string and char literals (each comment becomes one space)."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == "\\" else 1
            out.append(text[i:j + 1])
            i = j + 1
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            out.append(" ")
        elif text.startswith("/*", i):
            i = text.index("*/", i) + 2
            out.append(" ")
        else:
            out.append(c)
            i += 1
    return "".join(out)


def c_tokens(text: str) -> list:
    """Code tokens of a C++/CUDA file: comments stripped, then split on whitespace. Directives are kept apart from
    the code around them by a newline marker on each '#' line, so a moved line break inside a directive shows."""
    lines = strip_c_comments(text).split("\n")
    toks = []
    for line in lines:
        if line.lstrip().startswith("#"):
            toks.append("<directive>")
            toks.extend(line.split())
            toks.append("</directive>")
        else:
            toks.extend(line.split())
    return toks


def gcc_strip(rel: str, text: str) -> list:
    """Second opinion: gcc's own comment removal (-fpreprocessed -dD -E -P), whitespace-split."""
    r = run(["gcc", "-fpreprocessed", "-dD", "-E", "-P", "-x", "c++", "-"], input=text.encode())
    assert r.returncode == 0, r.stderr.decode()
    return r.stdout.decode().split()


def py_code(text: str) -> tuple:
    import ast
    import io
    import tokenize
    toks = [(tok.type, tok.string) for tok in tokenize.generate_tokens(io.StringIO(text).readline)
            if tok.type not in (tokenize.COMMENT, tokenize.NL)]
    return ast.dump(ast.parse(text)), toks


def verify_trim() -> dict:
    """Every trimmed file differs from the frozen one in comments and whitespace only; it is format-clean."""
    full, _ = load("wt-j-full")
    saved = {}
    for rel, text in trimmed_change().items():
        old = full[rel]
        if text == old:
            continue
        if rel.endswith(".py"):
            assert py_code(old) == py_code(text), f"{rel}: code differs"
            assert ruff_format(rel, text) == text and not ruff_check(rel, text, True), rel
            q = WORK / "trim-check" / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text(text)
            py_compile.compile(str(q), doraise=True, cfile=str(q) + "c")
            pathlib.Path(str(q) + "c").unlink()
            assert isort_ok(q), rel
            how = "AST and non-comment token stream identical; ruff format/check, isort, py_compile clean"
        else:
            assert c_tokens(old) == c_tokens(text), f"{rel}: code tokens differ"
            assert gcc_strip(rel, old) == gcc_strip(rel, text), f"{rel}: gcc -fpreprocessed output differs"
            assert clang_format_clean(rel, text), f"{rel}: not clang-format clean"
            how = ("comment-stripped token streams identical (own stripper, and gcc -fpreprocessed -dD -E -P); "
                   "clang-format 20.1.7 clean")
        saved[rel] = how
    return saved


def stacked() -> None:
    """wt-i (patch-W2) + wt-j's frozen uncommitted change, alone, + b, + c2 (W2 already has a, c, c3, c4, so c2 is
    what is left of the unconditional set), + b + c2."""
    idx, modes = load("wt-j-index")
    full, _ = load("wt-j-full")
    ch = routes()
    d = item_diff("routes", idx, full, modes)
    (HERE / "routes.frozen.diff").write_bytes(d)
    raw = (HERE / "wt-j.uncommitted.frozen.diff").read_bytes()
    same = "identical to" if d == raw else "DIFFERENT FROM"
    wti, _ = load("wt-i")
    after = load_start("wt-i", "routes")
    apply_checks("routes-on-wt-i", HERE / "routes.frozen.diff", wti, after, modes)
    raw_chk = WORK / "apply-raw-on-wt-i"
    shutil.rmtree(raw_chk, ignore_errors=True)
    raw_chk.mkdir(parents=True)
    run(["git", "init", "-q", str(raw_chk)])
    for rel in ch:
        (raw_chk / rel).parent.mkdir(parents=True, exist_ok=True)
        (raw_chk / rel).write_text(wti[rel])
    r = run(["git", "apply", "--check", str(HERE / "wt-j.uncommitted.frozen.diff")], cwd=str(raw_chk))
    assert r.returncode == 0, r.stderr.decode()
    print(f"routes.frozen.diff ({len(d)} B, wt-j index -> frozen working tree, {len(ch)} files; {same} the raw "
          "`git diff -- python/sglang`) applies to a scratch copy of wt-i's files (git apply --check/apply) and to "
          "wt-i's index (--cached --check); the raw diff passes git apply --check on wt-i's files too")
    measure("wt-i", (), "wt-i+routes.diff", start="routes")
    measure("wt-i", ("b",), "wt-i+routes+b.diff", start="routes")
    measure("wt-i", ("c2",), "wt-i+routes+c2.diff", start="routes")
    measure("wt-i", ("b", "c2"), "wt-i+routes+b-c2.diff", start="routes")


B62_TRIM = SERVING / "research/b62/diet/trim.diff"


def derive_trimmed() -> None:
    """trimmed/ = the frozen change's files with Batch 62's trim.diff applied (git apply on a scratch copy)."""
    full, _ = load("wt-j-full")
    chk = WORK / "apply-b62-trim"
    shutil.rmtree(chk, ignore_errors=True)
    chk.mkdir(parents=True)
    run(["git", "init", "-q", str(chk)])
    ch = routes()
    for rel in ch:
        (chk / rel).parent.mkdir(parents=True, exist_ok=True)
        (chk / rel).write_text(full[rel])
    for args in (["--check"], []):
        r = run(["git", "apply", *args, str(B62_TRIM)], cwd=str(chk))
        assert r.returncode == 0, r.stderr.decode()
    shutil.rmtree(TRIMMED, ignore_errors=True)
    for rel in ch:
        text = (chk / rel).read_text()
        if text != full[rel]:
            (TRIMMED / rel).parent.mkdir(parents=True, exist_ok=True)
            (TRIMMED / rel).write_text(text)
    print(f"Batch 62's trim.diff applies to the frozen change (git apply --check/apply on a scratch copy)")


def trim_status() -> None:
    """Does Batch 62's trim.diff still apply to the frozen change? (git apply --check, then --reject to name hunks)"""
    full, _ = load("wt-j-full")
    chk = WORK / "apply-b62-trim"
    shutil.rmtree(chk, ignore_errors=True)
    chk.mkdir(parents=True)
    run(["git", "init", "-q", str(chk)])
    for rel in routes():
        (chk / rel).parent.mkdir(parents=True, exist_ok=True)
        (chk / rel).write_text(full[rel])
    r = run(["git", "apply", "--check", str(B62_TRIM)], cwd=str(chk))
    if r.returncode == 0:
        print("Batch 62's trim.diff applies to the frozen change")
        return
    r = run(["git", "apply", "--reject", "-v", str(B62_TRIM)], cwd=str(chk))
    lines = [l for l in (r.stdout + r.stderr).decode().splitlines() if "Rejected hunk" in l or "Applied hunk" in l
             or "cleanly" in l or l.startswith("Checking patch")]
    print("Batch 62's trim.diff does NOT apply to the frozen change (git apply --check fails); per hunk:")
    for l in lines:
        print("  " + l)


def verify_trim_on(variant: str, start: str) -> None:
    """The trim changes comments and whitespace only (token streams with comments stripped, gcc as second opinion)."""
    before = load_start(variant, start.replace("+trim", "") or None)
    after = load_start(variant, start)
    for rel in sorted(after):
        if after[rel] != before[rel]:
            assert c_tokens(before[rel]) == c_tokens(after[rel]), rel
            assert gcc_strip(rel, before[rel]) == gcc_strip(rel, after[rel]), rel
            if clang_format_clean(rel, before[rel]):
                assert clang_format_clean(rel, after[rel]), rel
                fmt = "clang-format clean"
            else:
                fmt = "clang-format: the untrimmed file is not clean either (work in progress)"
            print(f"  trim on {variant}+{start}: {rel.rsplit('/', 1)[1]}: code tokens identical; {fmt}")


def main() -> None:
    if "snapshot" in sys.argv[1:] or not (SRC / "meta.json").exists():
        snapshot()
    meta = json.loads((SRC / "meta.json").read_text())
    print(f"sources frozen {meta['taken']}; wt-m diff {meta['wt-m-uncommitted-diff']}")
    sizes = {}
    for variant, ref in VARIANTS.items():
        files, modes = load(variant)
        p = patch_of(variant, files, modes)
        sizes[variant] = p
        sha = hashlib.sha256(p).hexdigest()[:16]
        if ref is not None:
            assert p == ref.read_bytes(), f"{variant}: regenerated patch differs from {ref.name}"
            print(f"{variant}: regenerated patch == {ref.name} byte for byte ({len(p)} B, sha256 {sha})")
        else:
            print(f"{variant}: regenerated patch {len(p)} B, sha256 {sha}")
    v5, _ = load("snap-V5")
    wi, _ = load("wt-m-index")
    w3, _ = load("snap-W3")
    print(f"snap-V5 == wt-m's index: {v5 == wi}")
    a, b = sections(sizes["wt-m-index"]), sections(sizes["wt-m-full"])
    print(f"wt-m kernel change: {len(sizes['wt-m-full']) - len(sizes['wt-m-index']):+d} B")
    for rel in sorted(set(a) | set(b)):
        if a.get(rel) != b.get(rel):
            print(f"  {rel}: section {a.get(rel)} -> {b.get(rel)} B ({b.get(rel, 0) - a.get(rel, 0):+d})")
    for rel in replica():
        print(f"  snap-W3 {rel.rsplit('/', 1)[1]} {'==' if w3[rel] == wi[rel] else '!='} wt-m's index")
        if rel.endswith(".py"):
            text = load("wt-m-full")[0][rel]
            q = WORK / "fmt-check" / rel
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text(text)
            py_compile.compile(str(q), doraise=True, cfile=str(q) + "c")
            pathlib.Path(str(q) + "c").unlink()
            ok = ruff_format(rel, text) == text and not ruff_check(rel, text, True) and isort_ok(q)
        else:
            ok = clang_format_clean(rel, load("wt-m-full")[0][rel])
        print(f"    wt-m's version lint-clean: {ok}")
    verify_trim_on("snap-V5", "trim")
    verify_trim_on("snap-V5", "replica+trim")
    print("\nV5 (no replica):")
    for names in (("b",), ("c2",), ("b", "c2")):
        measure("snap-V5", names, f"V5+{'-'.join(names)}.diff")
    measure("snap-V5", (), "V5+trim.diff", start="trim")
    print("\nV5 + wt-m's kernel change:")
    for names, start in (((), "replica"), (("b",), "replica"), (("c2",), "replica"), (("b", "c2"), "replica"),
                         ((), "replica+trim"), (("c2",), "replica+trim"), (("b",), "replica+trim"),
                         (("b", "c2"), "replica+trim")):
        tag = "V5+" + start + ("+" + "-".join(names) if names else "")
        measure("snap-V5", names, f"{tag}.diff", start=start)
    print("\nW3 + wt-m's kernel change:")
    for names, start in (((), "replica"), (("c2",), "replica"), ((), "replica+trim"), (("c2",), "replica+trim")):
        tag = "W3+" + start + ("+" + "-".join(names) if names else "")
        measure("snap-W3", names, f"{tag}.diff", start=start)
    now = wtm_uncommitted()
    same = hashlib.sha256(now).hexdigest() == meta["wt-m-uncommitted-diff"]["sha256"]
    print(f"\nstability: at {run(['date', '-u', '+%FT%TZ']).stdout.decode().strip()} wt-m's diff "
          f"{'unchanged' if same else 'CHANGED'} since the freeze")


if __name__ == "__main__":
    main()
