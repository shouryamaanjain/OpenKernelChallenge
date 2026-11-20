#!/usr/bin/env python3
"""Builds the serving-track folder of the team repository from the working directory.

    python3 build_serving_export.py [--dest DIR] [--rebuild]

Source: the serving track's working directory (S below), the notes kept between sessions (MEM), and the judge's API data
saved as jobs.json (`okc serve jobs --json`) plus the per-job status JSONs in rig/logs/judge-<id8>.json.
Writes notes/, rig/, tools/, final/, milestones/, results/, licenses/ and archive/ as plain text files; README.md and
final/FINAL.md are hand-written and copied in. Every copied file keeps its modification time, also when its content is
filtered.

Left out on purpose (counted in archive/skipped_categories.txt):
- the SGLang checkout and every tree that contains python/sglang, wt-* / snap-* / tmp-* / tree-* directories and the scratch work
  trees of the patch-trimming passes (our changes are the patches); a single-file copy of an SGLang module that carries our
  changes is exported as a diff against the pinned commit instead;
- model weights, checkpoints, expert packs, hidden-state and KV dumps, datasets, recorded turns;
- the organisers' RULES.md and flags and copies of their pages;
- third-party clones, downloaded sources, fetched web pages, upstream pull-request dumps, and copies of any of these;
- compiled code, build output, disassembly and other compiler listings (.so, .o, .cubin, .sass, .ptx, SASS tables, ELF dumps,
  Triton IR), marker files, empty files, and every binary file: profiler reports (ncu / nsys, sqlite) and binary measurement
  data (.npy, .npz, .pkl, .pt, .gz), the recorded routing arrays included;
- leaderboard snapshots; other teams' scores and placings are replaced in the files that are exported (the deep-research
  report on public solutions, four lines elsewhere) and three handles in two lines;
- token ids and reply excerpts of recorded turns (stripped from result files and logs, four data files left out whole);
- the files that only served to plan or send judge runs (scripts, their settings, their dry runs with made-up judge results,
  their logs), and spot-recovery scripts.

The notes also had lines about the logistics of the judge runs (runs left, queue waits, when a run was sent, the submission
scripts). Those lines were taken out by hand. The cleaned copies are an input of this script (CLEANED below, keyed by the path
in this folder): where one exists it replaces the file's content, and tools/export/CONTENT_CHANGES.txt lists it.
The judge's result JSONs lose their start and finish times and the refund flag (together with the creation time they gave
each run's wait for a node); the co-researcher's transcripts lose the tool-log lines of its runner; the fact sheets'
line references to the research log are renumbered to the exported log (logref.py, beside this script).

The build records a problem, and does not copy the file, when a file contains an email address or a token-like string.
"""
import collections, csv, hashlib, json, os, re, shutil, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deep1_rules          # redaction rules for the deep-research report on public kernel-track solutions
import logref               # line references into the research log, mapped to the exported log

S = "/home/ubuntu/okc-work/serving"
MEM = "/home/ubuntu/.claude/projects/-home-ubuntu-okc-work-serving/memory"
DEST = sys.argv[sys.argv.index("--dest") + 1] if "--dest" in sys.argv else "/home/ubuntu/okc-history/src/serving"
JOBS = "/tmp/serving-export/jobs.json"
MAXB = 50 * 1024 * 1024
CLEANED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cleaned")   # hand-cleaned copies, by path in the export

SKIP_DIR_NAME = re.compile(r"^(tree-.*|wt-.*|snap-.*|tmp-.*|__pycache__|\.git|node_modules|upstream|models|hid|kv|traces|hf|exp-tree|keep|sglang|backup|"
                           r"\.pytest_cache|\.ruff_cache|\.venv|venv|site-packages|ext|ext_.*|ext14|pr15|pr20|sweep20|fa3_scan|audit16|web|work|CMakeFiles|torch_sass|.*\.git)$")
SKIP_EXT = {".so", ".o", ".a", ".pyc", ".pt", ".pth", ".bin", ".safetensors", ".npy", ".npz", ".pkl", ".pickle", ".sqlite", ".db", ".nsys-rep", ".ncu-rep",
            ".qdstrm", ".gz", ".zst", ".xz", ".tar", ".zip", ".whl", ".cubin", ".ptx", ".sass", ".lsass", ".nvdisasm", ".fatbin", ".png", ".jpg", ".jpeg", ".gif",
            ".pdf", ".mp4", ".ninja", ".lock", ".pid", ".sock", ".arrow", ".parquet", ".h5", ".html", ".htm", ".before", ".after", ".start", ".bak", ".orig", ".rej",
            ".dis", ".d", ".rsp", ".res", ".flat", ".ttir", ".ttgir", ".llir", ".key", ".events", ".consts", ".done", ".taken"}
INT_ARRAY = re.compile(rb"\[\s*\d{1,6}(?:\s*,\s*\d{1,6}){59,}\s*\]")
TURN_ID = re.compile(rb'"t\d{5}/\d{3}"')            # the name of a recorded workload turn
ORG_ID = re.compile(rb"\borg-[A-Za-z0-9]{16,}\b")
REPLY = re.compile(rb"(reply: )[\"'][^\n]*$", re.M)
JUDGE_PROGRESS = re.compile(rb"^(?:\xe2\x80\xba |next  okc )[^\n]*\n", re.M)                  # progress, queue and hint lines of the judge's CLI
JUDGE_QUEUED = re.compile(rb"^(ran for [0-9:]+) \xc2\xb7 queued [0-9:]+[ \t]*$", re.M)
JUDGE_TIMES = re.compile(rb'^  "(?:started_at|finished_at|refunded)": [^\n]*\n', re.M)        # top-level keys of a judge result JSON
CODEX_LOG = re.compile(rb"^\[codex\] [^\n]*(?:\n|$)", re.M)                                  # tool log of the co-researcher's runner
STEP_ID_KEYS = ("prefix", "cand", "out", "bonus", "top_ids")


def chat_arrays(b):
    """Bytes held by integer arrays (60+ values) whose largest value is a chat-template token id (199,990..200,999): token ids of
    real prompts or replies. Seeded random test prompts stay below 150,000 and are not counted."""
    n = 0
    for m in INT_ARRAY.finditer(b):
        if 199_990 <= max(int(x) for x in re.findall(rb"\d+", m.group(0))) < 201_000:
            n += len(m.group(0))
    return n


def lp_only(v):
    """[logprob, token id, text] triples -> logprob (nested lists keep their shape)."""
    if isinstance(v, list):
        if len(v) == 3 and not isinstance(v[0], list) and isinstance(v[1], int) and not isinstance(v[1], bool) and (v[2] is None or isinstance(v[2], str)):
            return v[0]
        return [lp_only(e) for e in v]
    return v


def strip_ids(x, extra=()):
    """A result record without the token ids of a recorded turn: `*_ids` lists go, logprob triples keep the logprob."""
    if isinstance(x, dict):
        out, removed = {}, []
        for k, v in x.items():
            if isinstance(v, list) and (re.search(r"(^|_)ids$", k) or k in extra):
                removed.append(k)
            elif k.endswith("logprobs") and isinstance(v, list):
                out[k] = lp_only(v)
            else:
                out[k] = strip_ids(v, extra)
        if removed:
            out["_token_ids_removed"] = removed
        return out
    if isinstance(x, list):
        return [strip_ids(v, extra) for v in x]
    return x


content_changes = {}        # exported path -> [(what, count)]


def scrub(rel, b, src=None):
    """The content filters for one exported file. Returns the bytes to write and what was changed."""
    changes = []
    total = 0
    for rx, rep_ in REDACT.get(rel, []):
        b, n = rx.subn(rep_, b)
        redactions.append((rel, n))
        total += n
    if total:
        changes.append((REDACT_LABEL.get(rel, "other teams' scores or handles replaced"), total))
    b, n = ORG_ID.subn(b"org-[removed]", b)
    if n:
        changes.append(("account identifier replaced", n))
    name = os.path.basename(rel)
    if name.endswith(".log"):
        b, n = REPLY.subn(rb"\1[text removed]", b)
        if n:
            changes.append(("reply excerpts of recorded turns removed", n))
    if re.match(r"judge-[0-9a-f]{8}\.(txt|fulllog\.txt|startup\.log)$", name):
        b, n = JUDGE_PROGRESS.subn(b"", b)
        b, m = JUDGE_QUEUED.subn(rb"\1", b)
        if n + m:
            changes.append(("queue, progress and hint lines of the judge's command line removed", n + m))
    if re.match(r"judge-[0-9a-f]{8}\.json$", name):
        new, n = JUDGE_TIMES.subn(b"", b)
        if n:
            json.loads(new)                 # still one JSON object
            b = new
            changes.append(("start and finish times and the refund flag removed from the judge's result (lines)", n))
    if rel.startswith("research/astra/"):
        b, n = CODEX_LOG.subn(b"", b)
        if n:
            changes.append(("tool-log lines of the co-researcher's runner removed", n))
    if name.endswith(".jsonl"):
        is_steps = name == "steps.jsonl" and src is not None and os.path.exists(os.path.join(os.path.dirname(src), "runs.jsonl"))
        if is_steps or TURN_ID.search(b):
            out, n = [], 0
            for line in b.decode(errors="replace").split("\n"):
                try:
                    rec = json.loads(line) if line.strip() else None
                except ValueError:
                    rec = None
                new = strip_ids(rec, STEP_ID_KEYS if is_steps else ()) if rec is not None else None
                if rec is not None and new != rec:
                    n += 1
                    out.append(json.dumps(new))
                else:
                    out.append(line)
            if n:
                b = "\n".join(out).encode()
                changes.append(("token ids of recorded turns removed from records", n))
    return b, [c for c in changes if c[1]]


BUILD_JUNK = re.compile(r"^(\.ninja.*|lock|CMakeCache\.txt|cmake_install\.cmake|compile_commands\.json|Makefile)$")
# Files that only served to plan or send judge runs, and spot recovery.
OPS = re.compile(r"(^|/)(auto[-_]nov[^/]*|arm[-_]nov[^/]*|fallback[-_]nov[^/]*|decide_scored[^/]*|submit_pl5_early\.sh|judge_run\.sh|judge-submissions\.txt|"
                 r"queue[-_]weather[^/]*|RUNBOOK[^/]*|n20\.[^/]*|auto-nov[^/]*|verdict_view\.py[^/]*|prerun_check\.sh|expected-armed\.txt|arm31\.sh|recheck\.sh|part8\.py|"
                 r"night_report\.py[^/]*|restore\.sh[^/]*|backup\.sh|gpu-slot\.log|n20_[^/]*|decide_matrix[^/]*|fab[A-Z]?\.py|run_tier_[^/]*|scen_[^/]*\.txt|"
                 r"auto_dry[^/]*|decide[-_]nov[^/]*|job[0-9]+_status\.md|vv_sandbox\.py|stats_fn\.sh|stats_test\.sh|jobs_test\.sh|bisect_nov[^/]*|"
                 r"make_nov[0-9]+_conf\.py|s1_from_tonight\.py|REPORT-nov20-automation\.md|automation_review\.md|scripts-conf\.md|preflight_nov[^/]*|"
                 r"manual-(scored|check)-[^/]*|restamp_check\.sh|"
                 r".*\.conf(\.[^/]*)?)$")
OPS_DIR = re.compile(r"(^|/)(research/b[0-9]+/(dry|auto|automation|auto_dry|stamped)|research/b106|research/b123|research/b127/premortem|research/b127/night-reader|"
                     r"research/b110/(live|out|scenB)|research/b75/conf|research/b120/r15/vlogs|research/b120/t)(/|$)")
KEEP_NOTES_FROM_SKIPPED = ["research/pr15/NOTES.txt", "research/pr20/NOTES.md", "research/sweep20/SWEEP.md", "research/audit16/candidate.diff"]
EMAIL = re.compile(rb"(?<![A-Za-z0-9._%+@-])[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![A-Za-z0-9])")
EMAIL_OK = re.compile(rb"^(git@github\.com|noreply@anthropic\.com)$")
TOKEN = re.compile(rb"(hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|xox[bap]-[A-Za-z0-9-]{10,}|"
                   rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|okc_[A-Za-z0-9]{16,}|Bearer [A-Za-z0-9._-]{20,})")

THIRD_PARTY_HEADER = re.compile(rb"(Licensed under the Apache License|Apache License, Version 2\.0|SPDX-License-Identifier|MIT License|BSD 3-Clause|Copyright \(c\)|Copyright 20[0-9][0-9])")
# Left out whole (found in the cleanup of Nov 20): notes that were only about planning or sending judge runs, the log of a
# co-researcher turn that failed before any answer, and four status files that hold nothing but "done" / "exit 0" lines.
LEFT_OUT_FILES = {"research/astra/T4-astra.md", "research/astra/T4-astra.raw", "research/astra/T4-claude.md", "research/astra/T4-prompt.md",
                  "research/astra/T7-astra.md", "research/astra/T7-astra.raw", "research/astra/T7-prompt.md", "research/astra/U8.raw",
                  "rig/logs/twin.status", "rig/logs/marlin-cfg/real.status", "rig/logs/marlin-cfg/sweep2.status", "rig/logs/marlin-cfg/sweep3.status"}
# Binary data of ours (profiler reports, measurement arrays, tensors, pickles, compressed traces): left out of the plain-file export.
DATA_EXT = {".nsys-rep", ".sqlite", ".ncu-rep", ".npy", ".npz", ".pt", ".pkl", ".gz"}
DATA_NOTE = "binary data: profiler reports (ncu / nsys, sqlite) and measurement data (.npy, .npz, .pkl, .pt, .gz), routing arrays included"
REDACT = {
    "rig/RESEARCH_LOG.md": [(re.compile(rb"\([A-Za-z0-9]+, [A-Za-z0-9]+, [A-Za-z0-9]+ lineage\) [0-9]\.[0-9]+ / [0-9]\.[0-9]+ / [0-9]\.[0-9]+ / [0-9]\.[0-9]+\."),
                             b"(public repositories of other participants) [their scores removed]."),
                            (re.compile(rb"Best board results [0-9.]+x MoE / [0-9.]+x decode layer / [0-9.]+x attention / [0-9.]+x projections"),
                             b"Best board results [other teams' scores removed]")],
    "research/deep/4-grouped-fp4-gemm-power-cap.md": [(re.compile(rb": decode layer [0-9.]+x, NVFP4 MoE [0-9.]+x, BF16 proj [0-9.]+x, prefill [0-9.]+x, attention [0-9.]+x vs SGLang;"),
                                                       b": [reported speedups removed];")],
    "research/deep/6-prefill-memory-cap-upstream.md": [(re.compile(rb" Best judged speedup: [0-9.]+x over SGLang\."), b" [reported speedup removed].")],
    "research/deep/1-public-solutions.md": deep1_rules.DEEP1,
    # The owner's edit of the two instruction files for publication: the reference to another participant's public method (three
    # lines and the blank line after them) is taken out; the three bullets that follow stay.
    "AGENTS.md": [(re.compile(rb"^Method, from [^\n]+\. See\nhttps://github\.com/[^\n]+\nhttps://github\.com/[^\n]+\n\n", re.M), b"")],
    "CLAUDE.md": [(re.compile(rb"^Method, from [^\n]+\. See\nhttps://github\.com/[^\n]+\nhttps://github\.com/[^\n]+\n\n", re.M), b"")],
    "research/intel-nov18b.md": [(re.compile(rb"placeholders \([A-Za-z0-9_-]+/open-kernel-challenge[A-Za-z0-9_-]*,\s+[A-Za-z0-9_-]+/open-kernel-challenge[A-Za-z0-9_-]*, both size 0\)"),
                                  b"placeholders (two public repositories, both size 0)"),
                                 (re.compile(rb"One repo \([A-Za-z0-9_-]+, Nov 7, per the helper\)"), b"One repo (Nov 7, per the helper)")],
}
REDACT_LABEL = {
    "research/deep/1-public-solutions.md": "other teams' scores and placings replaced",
    "AGENTS.md": "reference to another participant's public method removed (owner's edit: 3 lines and a blank line)",
    "CLAUDE.md": "reference to another participant's public method removed (owner's edit: 3 lines and a blank line)",
}
redactions = []
skipped = collections.Counter()          # leave-out reason -> files
skipped_dirs = collections.defaultdict(lambda: [0, 0])   # leave-out reason -> [directories, files inside]
copied = []          # (dest relative, source absolute)
problems = []


BASE_TREE = S + "/rig/upstream/base-wt"      # SGLang at the pinned commit 297e54fd
# Third-party material kept beside the work (public repositories of other participants, MIT clones, downloaded sources, fetched
# pages, upstream pull-request dumps). None of it is exported; a file elsewhere that is a copy of one of these is left out too.
THIRD_PARTY_TOPS = ["/home/ubuntu/okc-work/ext_repos", S + "/rig/ext", S + "/research/ext14", S + "/research/fa3_scan", S + "/research/b78/web", S + "/research/b80/web",
                    S + "/research/b45/ext_nccl", S + "/research/b48/ext_nccl", S + "/research/b41/attn/ext_fa3", S + "/research/b40/ext_torch", S + "/research/b45/ext_torch",
                    S + "/research/b46/ext_torch", S + "/research/pr15", S + "/research/pr20"]
module_copies = {}                             # absolute path -> (relative path, upstream module it is a variant of)


def module_base(name, head):
    """The upstream module a single-file copy is a variant of, or None."""
    if b"_dflash_accept_bonus_contig_kernel" in head:
        return "python/sglang/kernels/ops/speculative/dflash.py"
    if name.startswith("layernorm_sp"):
        return "python/sglang/srt/layers/layernorm_sp.py"
    return None


def sig_lines(b):
    """Hashes of the lines of a file that are long enough to mean something (30+ characters after stripping)."""
    return [hashlib.blake2b(s, digest_size=8).digest() for s in (ln.strip() for ln in b.split(b"\n")) if len(s) >= 30]


class LineIndex:
    """Which file of a reference tree shares the most lines with a given file."""
    def __init__(self, tops, skip=()):
        self.idx, self.names, self.sha = collections.defaultdict(set), [], set()
        for top in tops:
            for root, dirs, files in os.walk(top):
                dirs[:] = [d for d in dirs if d not in (".git", "node_modules", "target")]
                for f in files:
                    p = os.path.join(root, f)
                    if p in skip or os.path.islink(p):
                        continue
                    try:
                        b = open(p, "rb").read()
                    except OSError:
                        continue
                    if b"\0" in b[:8192] or len(b) > 3_000_000:
                        continue
                    if len(b) > 200:
                        self.sha.add(hashlib.sha256(b).digest())
                    i = len(self.names)
                    self.names.append(os.path.relpath(p, top))
                    for h in set(sig_lines(b)):
                        if len(self.idx[h]) < 60:
                            self.idx[h].add(i)

    def best(self, b):
        sl = sig_lines(b)
        if len(sl) < 12:
            return None
        c = collections.Counter()
        for h in sl:
            for i in self.idx.get(h, ()):
                c[i] += 1
        if not c:
            return None
        i, n = c.most_common(1)[0]
        return (self.names[i], n, len(sl)) if n >= 12 and n / len(sl) >= 0.6 else None


_index = {}
_scan_cache = {}


def content_scan(path):
    """None, ("third", source) for a copy of third-party material, or ("module", upstream path) for a copy of an SGLang module.
    A copy = at least 12 meaningful lines and 60% of the file's meaningful lines found in one reference file. Diffs are only
    compared whole (their context lines are upstream lines by nature; our changes are the patches)."""
    if path in _scan_cache:
        return _scan_cache[path]
    if not _index:
        _index["tp"] = LineIndex(THIRD_PARTY_TOPS, skip={os.path.join(S, x) for x in KEEP_NOTES_FROM_SKIPPED})
        _index["base"] = LineIndex([BASE_TREE])
    res = None
    try:
        b = open(path, "rb").read()
    except OSError:
        b = b""
    if len(b) > 200 and hashlib.sha256(b).digest() in _index["tp"].sha:
        res = ("third", "identical file")
    elif len(b) > 200 and hashlib.sha256(b).digest() in _index["base"].sha:
        res = ("same", "identical file")
    elif not path.endswith((".diff", ".patch")):
        r = _index["tp"].best(b)
        if r:
            res = ("third", r[0])
        else:
            r = _index["base"].best(b)
            if r:
                res = ("module", r[0])
    _scan_cache[path] = res
    return res


def ext_kind(e):
    """The leave-out category of a file extension (or of a bare file name)."""
    if e in (".done", ".taken", ".pid", ".lock", "lock", ".bak", ".orig", ".rej", ".before", ".after", ".start"):
        return "marker, lock, pid and backup files (" + e + ")"
    if e in (".ttir", ".ttgir", ".llir", ".key", ".events", ".consts", ".res", ".sass", ".lsass", ".nvdisasm", ".ptx", ".dis", ".flat"):
        return "disassembly and other compiler listings (" + e + ")"
    if e in (".png", ".jpg", ".jpeg", ".gif", ".pdf", ".mp4", ".html", ".htm"):
        return "images and fetched pages (" + e + ")"
    return "compiled code and build output (" + e + ")"


def is_text(path):
    try:
        with open(path, "rb") as f:
            return b"\0" not in f.read(8192)
    except OSError:
        return False


def ok_file(path, rel, count=True):
    """The leave-out rules for one file. rel = path relative to S (or a label)."""
    def no(why):
        if count:
            skipped[why] += 1
        return False
    f = os.path.basename(path)
    if os.path.islink(path) or not os.path.isfile(path):
        return no("not a regular file")
    ext = os.path.splitext(f)[1].lower()
    if rel in ("RULES.md", "flags"):
        return no("organiser file")
    if OPS.search(rel) or OPS_DIR.search(rel):
        return no("files that only served to plan or send judge runs")
    if ext in DATA_EXT:
        return no(DATA_NOTE)
    if f == "elf.txt" or (ext == ".tsv" and "sass" in rel.split("/")):
        return no("disassembly and other compiler listings (ELF dumps and SASS tables)")
    if ext in SKIP_EXT or BUILD_JUNK.match(f):
        return no(ext_kind(ext or f))
    if "leaderboard" in f.lower() or "standings" in f.lower():
        return no("leaderboard snapshot")
    try:
        size = os.path.getsize(path)
    except OSError:
        return no("unreadable")
    if size > MAXB:
        return no("over 50 MB")
    if size == 0 and ext != ".py":
        return no("empty file")
    if re.match(r"judge-[0-9a-z]{6,}\.json$", f) and os.path.dirname(rel) != "rig/logs":
        return no("copy or mock of a judge result file (the real ones are in results/judge)")
    if ext == ".json" and size > 50_000:
        try:
            if chat_arrays(open(path, "rb").read()) > size // 2:
                return no("recorded turns (prompt token ids of workload turns)")
        except OSError:
            return no("unreadable")
    if not is_text(path):
        return no("not text")
    if not rel.startswith("rig/kt/"):
        try:
            head = open(path, "rb").read(6000)
        except OSError:
            return no("unreadable")
        if ext not in (".diff", ".patch") and (THIRD_PARTY_HEADER.search(head) or b"_dflash_accept_bonus_contig_kernel" in head):
            up = module_base(f, head)
            if up and count:
                module_copies[path] = (rel, up)
                return no("copy of an SGLang module with our changes (exported as a diff against the pinned base)")
            return no("third-party or upstream source file (licence header or SGLang module copy)")
        scan = content_scan(path)
        if scan and scan[0] == "third":
            return no("copy of third-party material (another repository's source, a downloaded source file or an upstream pull-request dump)")
        if scan and scan[0] == "same":
            return no("unmodified copy of an SGLang file")
        if scan and scan[0] == "module":
            if count:
                module_copies[path] = (rel, scan[1])
            return no("copy of an SGLang module with our changes (exported as a diff against the pinned base)")
    if rel in LEFT_OUT_FILES:
        return no("left out by name: notes only about planning or sending judge runs, a failed co-researcher turn, done-marker status files")
    return True


def dir_kind(d):
    if re.match(r"(tree|wt|snap|tmp)-", d):
        return "tree-* / wt-* / snap-* / tmp-* directories without python/sglang"
    if re.match(r"(__pycache__|\.pytest_cache|\.ruff_cache|\.venv|venv|site-packages|node_modules|CMakeFiles|\.git|.*\.git)$", d):
        return "caches, virtual environments, git metadata, CMake internals"
    if re.match(r"(models|hid|kv|traces|hf|keep|backup)$", d):
        return "model weights, checkpoints, expert packs, recordings and dumps (models, hid, kv, traces, hf, keep, backup)"
    if d == "work":
        return "scratch work trees of the patch-trimming passes (copies of patched SGLang files with their git metadata)"
    return "third-party clones, upstream sources, pull-request dumps, fetched web pages (ext*, upstream, pr15, pr20, sweep20, fa3_scan, audit16, web, sglang, exp-tree)"


def count_files(d):
    return sum(len(fs) for _, _, fs in os.walk(d))


def walk(top, count=True):
    """Yield (absolute, relative-to-S) for every file under top that passes the rules."""
    for root, dirs, files in os.walk(top):
        for d in list(dirs):
            p = os.path.join(root, d)
            rel_d = os.path.relpath(p, S)
            why = None
            if os.path.islink(p):
                why = "symlinked directories"
            elif os.path.isdir(os.path.join(p, "python", "sglang")):
                why = "SGLang trees (directories with python/sglang)"
            elif OPS_DIR.search(rel_d + "/"):
                why = "files that only served to plan or send judge runs"
            elif SKIP_DIR_NAME.match(d):
                why = dir_kind(d)
            if why:
                dirs.remove(d)
                if count:
                    n = 0 if os.path.islink(p) else count_files(p)
                    if why.startswith("files that only served"):
                        skipped[why] += n
                    else:
                        skipped_dirs[why][0] += 1
                        skipped_dirs[why][1] += n
        for f in sorted(files):
            p = os.path.join(root, f)
            rel = os.path.relpath(p, S)
            if ok_file(p, rel, count):
                yield p, rel


cleaned_used = set()


def cleaned(dst_rel, b, ch):
    """The hand-cleaned copy of an exported file (judge-run logistics removed), when there is one."""
    c = os.path.join(CLEANED, dst_rel)
    if not os.path.isfile(c):
        return b, ch
    new = open(c, "rb").read()
    cleaned_used.add(dst_rel)
    if new == b:
        return b, ch
    n = sum(1 for tag, i1, i2, j1, j2 in __import__("difflib").SequenceMatcher(None, b.split(b"\n"), new.split(b"\n"), autojunk=False).get_opcodes()
            if tag != "equal")
    return new, ch + [("judge-run logistics removed by hand (edited passages)", n)]


def put(src, dst_rel):
    """Copy one file into DEST after the secret scan, keeping its modification time."""
    b = open(src, "rb").read()
    rel_src = os.path.relpath(src, S)
    b, ch = scrub(rel_src, b, src)
    b, ch = cleaned(dst_rel, b, ch)
    if ch:
        content_changes[dst_rel] = ch
    hits = [m for m in EMAIL.findall(b) if not EMAIL_OK.match(m)]
    if hits:
        problems.append(f"email-like string in {src}: {hits[:3]}")
        return False
    if TOKEN.search(b):
        problems.append(f"token-like string in {src}")
        return False
    dst = os.path.join(DEST, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "wb") as f:
        f.write(b)
    st = os.stat(src)
    os.utime(dst, (st.st_atime, st.st_mtime))
    copied.append((dst_rel, src))
    return True


def utc(ts):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(ts))


def job_json(job_id):
    for p in (f"{S}/rig/logs/judge-{job_id[:8]}.json", f"/tmp/serving-export/judge-{job_id[:8]}.json"):
        if os.path.exists(p):
            try:
                return json.load(open(p))
            except ValueError:
                pass
    return {}


def main():
    if os.path.exists(DEST):
        marker = os.path.join(DEST, "tools", "export", "BUILD_INFO.txt")
        if "--rebuild" not in sys.argv or not os.path.exists(marker):
            sys.exit(f"{DEST} exists: pass --rebuild (only a folder this script built is replaced)")
        shutil.rmtree(DEST)
    os.makedirs(DEST, exist_ok=True)
    placed = set()   # sources already placed outside the archive

    def place(src_rel, dst_rel):
        src = os.path.join(S, src_rel) if not os.path.isabs(src_rel) else src_rel
        label = src_rel if not os.path.isabs(src_rel) else os.path.basename(src_rel)
        if not os.path.isfile(src):
            return False
        if not ok_file(src, label, count=False):
            return False
        if put(src, dst_rel):
            placed.add(os.path.abspath(src))
            return True
        return False

    def place_tree(src_rel, dst_rel, only_ext=None, max_bytes=None, skip=None):
        n = 0
        top = os.path.join(S, src_rel)
        if not os.path.isdir(top):
            return 0
        for p, rel in walk(top, count=False):
            if only_ext and os.path.splitext(p)[1].lower() not in only_ext:
                continue
            if max_bytes and os.path.getsize(p) > max_bytes:
                continue
            if skip and skip(p):
                placed.add(os.path.abspath(p))
                continue
            sub = os.path.relpath(p, top)
            if "build" in sub.split(os.sep)[:-1]:
                continue        # generated per-variant sources of a build folder: they go to the archive
            if put(p, os.path.join(dst_rel, sub)):
                placed.add(os.path.abspath(p)); n += 1
        return n

    # ---------------------------------------------------------------- notes/
    place("rig/RESEARCH_LOG.md", "notes/RESEARCH_LOG.md")
    for f in ("intel.md", "intel-nov18b.md", "sweep-nov17.md", "ideas.md", "batch4_prs.txt", "eplb20/EPLB_OPS.md"):
        place("research/" + f, "notes/" + os.path.basename(f))
    place_tree("research/deep", "notes/deep")
    place_tree("research/astra", "notes/astra", skip=lambda p: p.endswith("-astra.raw") and os.path.isfile(p[:-4] + ".md")
               and open(p, "rb").read() == open(p[:-4] + ".md", "rb").read())
    for f in KEEP_NOTES_FROM_SKIPPED[:3]:
        place(f, "notes/upstream_prs/" + f.split("/")[1] + "-" + os.path.basename(f))
    for f in ("AGENTS.md", "CLAUDE.md"):
        place(f, "notes/" + f)
    # audits
    out = subprocess.run(f"find {S}/research -iname '*AUDIT*.md' -not -path '*/python/sglang/*' -not -path '*/tree-*' -not -path '*/wt-*' 2>/dev/null",
                         shell=True, capture_output=True, text=True).stdout.split()
    for p in sorted(out):
        rel = os.path.relpath(p, S)
        place(rel, "notes/audits/" + rel.replace("research/", "").replace("/", "__"))
    # handoffs: topic notes kept between sessions (technical ones) and the helper reports of the last days
    for f in sorted(os.listdir(MEM)):
        if f.startswith("okc-") and f.endswith(".md") and f not in ("okc-serving-spot-recovery.md", "okc-flag-validation-probe.md", "okc-serving-export.md"):
            place(os.path.join(MEM, f), "notes/handoffs/" + f)
    for src, dst in (("research/b127/predictions/PREDICTIONS.md", "b127-PREDICTIONS.md"), ("research/b127/mixed-pass/DESIGN.md", "b127-mixed-pass-DESIGN.md"),
                     ("research/b127/gpu-frontier/findings.txt", "b127-gpu-frontier-findings.txt"), ("research/b127/ladder/VERDICT-q26.md", "b127-ladder-VERDICT-q26.md"),
                     ("research/b127/ladder/VERDICT-q30.md", "b127-ladder-VERDICT-q30.md"), ("research/b127/ladder/VERDICT-q31.md", "b127-ladder-VERDICT-q31.md"),
                     ("research/b122/GATES.md", "b122-GATES.md"), ("research/b130/cost16.txt", "b130-cost16.txt"), ("research/b113/REPORT.md", "b113-replicas-REPORT.md"),
                     ("research/b107/INVENTORY.md", "b107-INVENTORY.md"), ("research/b127/BRIEF.md", "b127-BRIEF.md"), ("research/b127/STATUS.md", "b127-STATUS.md")):
        place(src, "notes/handoffs/" + dst)

    # ---------------------------------------------------------------- rig/
    for f in ("launch.sh", "ctl.sh", "gpu_slot.sh", "make_models.py", "agentic_load.py", "hold_load.py", "memprobe.sh", "mps.sh", "prof_gaps.py", "prof_longctx.sh",
              "prof_prefill.sh", "prof_report.py", "prof_step.py", "prof_turns.sh", "prof_window.sh", "real_ckpt_fix.py"):
        place("rig/" + f, "rig/" + f)
    SRC_EXT = {".py", ".sh", ".md", ".cu", ".cuh", ".h", ".hpp", ".c", ".cpp", ".cc", ".toml", ".cfg", ".yaml", ".yml"}
    for d in ("shim", "tests", "real", "replay", "placements", "decode_anatomy", "decode_anatomy_b", "attn_gonogo", "stage_b"):
        place_tree("rig/" + d, "rig/" + d, only_ext=SRC_EXT | ({".json"} if d == "placements" else set()))
    # ---------------------------------------------------------------- tools/
    for d in ("analysis", "bench", "tools"):
        place_tree("rig/" + d, "tools/" + d, only_ext=SRC_EXT)
    place_tree("rig/alloc", "tools/alloc", only_ext=SRC_EXT)
    for f in ("build_patch.sh", "build_patch.fixed.sh", "build_patch_h.sh"):
        place("rig/" + f, "tools/patch/" + f)
    place("research/b127/assembler/mkpatch.sh", "tools/patch/mkpatch.sh")
    for src, dst in (("research/b86", "tools/simulator/b86"), ("research/b127/wave-sim", "tools/simulator/wave-sim")):
        place_tree(src, dst, only_ext={".py", ".sh", ".md", ".txt", ".json", ".out"})
    place("research/b36/calibration_joint_v2.json", "tools/simulator/calibration_joint_v2.json")
    place("research/b125/gate_d2.py", "tools/simulator/gate_d2.py")
    # the co-researcher's own notes folder inside its worktree (the only files of ours in a worktree outside python/sglang)
    for f, dst in (("test_lookup.py", "tools/lookup_tests/"), ("test_lookup_guard.py", "tools/lookup_tests/"), ("lookup_cpu.py", "tools/lookup_tests/"),
                   ("lookup_confidence_probe.py", "tools/lookup_tests/"), ("LOOKUP.md", "notes/astra/ASTRA_NOTES/"), ("IDEAS-U5.md", "notes/astra/ASTRA_NOTES/"),
                   ("lookup.diff", "notes/astra/ASTRA_NOTES/")):
        src = os.path.join(S, "wt-astra-dp/ASTRA_NOTES", f)
        if os.path.isfile(src) and is_text(src) and put(src, dst + f):
            placed.add(os.path.abspath(src))
    for q in ("q28", "q29", "q30", "q31"):
        place_tree("research/b125/" + q, "tools/lookup_stress/" + q, only_ext={".py", ".sh", ".out", ".txt"})
    place("research/b127/audit-bar/skew_test.py", "tools/lookup_stress/skew_test.py")
    place("research/b127/nondet/race.py", "tools/lookup_stress/race.py")
    here = os.path.abspath(__file__)
    put(here, "tools/export/build_serving_export.py")
    put(os.path.join(os.path.dirname(here), "third_party_compare.py"), "tools/export/third_party_compare.py")
    put(os.path.join(os.path.dirname(here), "deep1_rules.py"), "tools/export/deep1_rules.py")
    put(os.path.join(os.path.dirname(here), "logref.py"), "tools/export/logref.py")
    put(JOBS, "tools/export/inputs/jobs.json")                                   # `okc serve jobs --json`, saved Nov 20
    put("/tmp/serving-export/job_notes.json", "tools/export/inputs/job_notes.json")   # the one-line note per run used in the csv

    # ---------------------------------------------------------------- results/, milestones/, final/
    jobs = sorted(json.load(open(JOBS)), key=lambda j: j["submitted_at"])
    sha_to_name = {}
    for f in sorted(os.listdir(S)):
        if f.endswith(".diff"):
            sha_to_name.setdefault(hashlib.sha256(open(os.path.join(S, f), "rb").read()).hexdigest(), f)
    notes = json.load(open("/tmp/serving-export/job_notes.json")) if os.path.exists("/tmp/serving-export/job_notes.json") else {}
    fallback_file = {"58585b9cb06c4b70": "patch-E.diff", "9c8a69be8ba84d98": "patch-PL9q12.diff"}
    rows, scored = [], []
    for j in jobs:
        d = job_json(j["job_id"]); r = d.get("result") or {}
        psha = (r.get("patch") or {}).get("sha256") or ""
        name = sha_to_name.get(psha) or fallback_file.get(j["job_id"], "(unknown)")
        kind = "submit" if j["mode"] == "run" else "check"
        rungs = r.get("rungs") or []
        fr = r.get("frontier") or {}
        pts = {p["concurrency"]: p for p in fr.get("points") or []}
        mem = (r.get("gpu_memory") or {}).get("over_stock_gb")
        flags = d.get("serving_flags") or {}
        users = "1/4/16/32" if kind == "submit" else (str(rungs[0]["concurrency"]) if rungs else "")
        status = j.get("status"); rs = j.get("result_status")
        dup = status == "duplicate" or bool(d.get("duplicate_of"))
        speed = f"{j['score']:.4f}" if (kind == "submit" and j.get("score") is not None) else ""
        passed = "true" if j.get("passed") else "false"
        auto = []
        if dup:
            auto.append(f"duplicate of {str(d.get('duplicate_of') or '8fe555e7d6f0400f')[:16]}: the judge did not rerun an identical resend")
        if rs == "infra_error":
            auto.append("infra error on the judge's side (no result)")
        if rs == "crashed":
            auto.append("crashed")
        if mem is not None and mem > 2:
            auto.append(f"memory {mem:+.1f} GB over stock against the +2 GB rule")
        note = "; ".join(x for x in [notes.get(j["job_id"], "")] + auto if x)
        row = dict(job_id=j["job_id"], kind=kind, file=name, utc_time=utc(d.get("created_at") or j["submitted_at"]), speedup=speed, passed=passed, withdrawn="false", note=note,
                   users=users, memory_over_stock_gb="" if mem is None else mem, startup_s=r.get("startup_s", ""),
                   ratio_1=pts.get(1, {}).get("ratio", ""), ratio_4=pts.get(4, {}).get("ratio", ""), ratio_16=pts.get(16, {}).get("ratio", ""), ratio_32=pts.get(32, {}).get("ratio", ""),
                   tok_s_per_gpu="/".join(str(round(g.get("tok_s_per_gpu") or 0)) for g in rungs), acceptance="/".join(str(g.get("acceptance")) for g in rungs),
                   decode_tok_s_per_user_p50="/".join(str(g.get("tok_s_per_user_p50")) for g in rungs),
                   ttft_first_p90_s="/".join(str(g.get("ttft_first_p90_s")) for g in rungs), ttft_later_p90_s="/".join(str(g.get("ttft_later_p90_s")) for g in rungs),
                   decode_kl=(r.get("correctness") or {}).get("decode_kl_mean", ""), matching_prefix=(r.get("correctness") or {}).get("agreement", ""),
                   agreement_first=(r.get("later_turns") or {}).get("first_agreement", ""), agreement_later=(r.get("later_turns") or {}).get("later_agreement", ""),
                   patch_sha256=psha,
                   flags=" ".join((f"--no {k[2:]}" if v is None else f"{k} {v}".strip()) for k, v in sorted(flags.items())))
        rows.append(row)
        if kind == "submit":
            scored.append((row, d))
    os.makedirs(os.path.join(DEST, "results"), exist_ok=True)
    with open(os.path.join(DEST, "results", "submissions.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    copied.append(("results/submissions.csv", "(built from the judge's API data)"))
    # judge result JSONs and text summaries (all runs: they are small)
    for j in jobs:
        for ext in ("json", "txt", "startup.log", "fulllog.txt"):
            src = f"{S}/rig/logs/judge-{j['job_id'][:8]}.{ext}"
            if not os.path.exists(src):
                src = f"/tmp/serving-export/judge-{j['job_id'][:8]}.{ext}"
            if os.path.isfile(src) and os.path.getsize(src) < MAXB and is_text(src):
                if put(src, f"results/judge/{'scored' if j['mode'] == 'run' else 'checks'}/judge-{j['job_id'][:8]}.{ext}"):
                    placed.add(os.path.abspath(src))
    # milestones: scored runs that set a new best among the rule-compliant ones
    best, ms, others = 0.0, [], []
    for row, d in scored:
        mem = row["memory_over_stock_gb"]
        if row["speedup"] and row["passed"] == "true" and not (mem != "" and float(mem) > 2):
            if float(row["speedup"]) > best:
                best = float(row["speedup"]); ms.append(row)
            else:
                others.append((row, "valid, but not a new best"))
        elif row["speedup"]:
            others.append((row, f"judge passed it, but memory read {float(mem):+.1f} GB over stock against the +2 GB rule: flagged, not counted as a best"))
        elif "duplicate" in row["note"]:
            others.append((row, "duplicate: an exact resend of the previous scored run, not rerun by the judge"))
        else:
            others.append((row, "crashed: the server hung in the full run and the judge's watchdog stopped it; no rung was reported"))
    os.makedirs(os.path.join(DEST, "milestones"), exist_ok=True)
    lines = ["# Milestones", "",
             f"Every scored run that set a new best for this team among the runs inside every rule, in time order ({len(ms)} runs). Each is included here as",
             "`NN_<patch>.diff`: the exact patch file that was submitted (sha256 in `../results/submissions.csv`). Its launch flags are in the same csv",
             "(`flags` column) and in the run's JSON under `../results/judge/scored/`.", "",
             "| # | UTC | job | score | source | included as |", "|---|---|---|---|---|---|"]
    for i, row in enumerate(ms, 1):
        inc = f"{i:02d}_{row['file']}"
        put(os.path.join(S, row["file"]), "milestones/" + inc)
        placed.add(os.path.abspath(os.path.join(S, row["file"])))
        lines.append(f"| {i} | {row['utc_time']} | `{row['job_id']}` | {float(row['speedup']):.4f} | {row['file']} | `{inc}` |")
    lines += ["", "## Scored runs that were not bests", "", "| UTC | job | score | source | why it is not a milestone |", "|---|---|---|---|---|"]
    for row, why in others:
        lines.append(f"| {row['utc_time']} | `{row['job_id']}` | {row['speedup'] or '-'} | {row['file']} | {why} |")
    lines += ["", "The patches of these runs are in `../archive/` (`patch-U.diff`, `patch-PL5.diff`; the duplicate resent `patch-PL9q12.diff`, milestone 6).", ""]
    open(os.path.join(DEST, "milestones", "README.md"), "w").write("\n".join(lines))
    copied.append(("milestones/README.md", "(built)"))
    # final
    final_row, final_d = scored[-1]
    put(os.path.join(S, final_row["file"]), "final/" + final_row["file"])
    placed.add(os.path.abspath(os.path.join(S, final_row["file"])))
    fl = final_d.get("serving_flags") or {}
    with open(os.path.join(DEST, "final", "flags.txt"), "w") as f:
        f.write("# Launch flags of the final scored run (job %s), on top of the judge's own flags.\n" % final_row["job_id"])
        f.write("# As the judge resolved them (serving_flags of the run's JSON); one per line, in the syntax of the organisers' `flags` file.\n")
        for k, v in sorted(fl.items()):
            f.write((f"--no {k[2:]}" if v is None else f"{k} {v}".strip()) + "\n")
    copied.append(("final/flags.txt", "(built)"))
    json.dump(dict(final=final_row, milestones=[m["job_id"] for m in ms], jobs=len(rows), scored=len(scored),
                   checks=len(rows) - len(scored)), open("/tmp/serving-export/build_summary.json", "w"), indent=1)

    # ---------------------------------------------------------------- archive/
    arch = []
    for top in ("research", "rig"):
        for p, rel in walk(os.path.join(S, top)):
            if os.path.abspath(p) in placed:
                continue
            arch.append((p, rel))
    for f in sorted(os.listdir(S)):
        p = os.path.join(S, f)
        if os.path.isfile(p) and os.path.abspath(p) not in placed and f.endswith((".diff", ".md", ".txt", ".py", ".sh")) and ok_file(p, f):
            arch.append((p, f))
    for rel in KEEP_NOTES_FROM_SKIPPED[3:]:
        p = os.path.join(S, rel)
        if os.path.isfile(p) and is_text(p):
            arch.append((p, rel))
    adir = os.path.join(DEST, "archive")
    os.makedirs(adir, exist_ok=True)
    total = 0
    renamed = 0
    manifest = []
    diffs = []
    for p, (rel, up) in sorted(module_copies.items()):
        base = os.path.join(BASE_TREE, up)
        if not os.path.isfile(base):
            problems.append(f"no base file for module copy {rel}"); continue
        r = subprocess.run(["diff", "-u", "--label", "a/" + up, "--label", "b/" + up, base, p], capture_output=True)
        if r.returncode not in (0, 1):
            problems.append(f"diff failed for module copy {rel}"); continue
        if r.returncode == 0:
            skipped["copy of an SGLang module with our changes (exported as a diff against the pinned base)"] -= 1
            skipped["unmodified copy of an SGLang file"] += 1
            continue
        diffs.append((p, rel + ".vs-base.diff", r.stdout))
    arch = [x for x in arch if x[0] not in module_copies]
    for item in arch + diffs:
        p, rel = item[0], item[1]
        b = item[2] if len(item) > 2 else open(p, "rb").read()
        b, ch = scrub(rel, b, p)
        if ":" in rel:                          # a colon cannot be checked out on every file system
            renamed += 1; rel = rel.replace(":", "_")
        b, ch = cleaned("archive/" + rel, b, ch)
        if ch:
            content_changes["archive/" + rel] = ch
        if [m for m in EMAIL.findall(b) if not EMAIL_OK.match(m)]:
            problems.append(f"email-like string in archive candidate {rel}"); continue
        if TOKEN.search(b):
            problems.append(f"token-like string in archive candidate {rel}"); continue
        dst = os.path.join(adir, rel)
        if os.path.exists(dst):
            problems.append(f"two archive files with one name: {rel}"); continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        open(dst, "wb").write(b)
        st = os.stat(p)
        os.utime(dst, (st.st_atime, st.st_mtime))
        total += len(b); manifest.append(rel)
    n_data = skipped.get(DATA_NOTE, 0)
    tops = [d for d in sorted(os.listdir(S)) if os.path.isdir(os.path.join(S, d)) and d not in ("research", "rig")]
    with open(os.path.join(adir, "skipped_categories.txt"), "w") as f:
        f.write("What was left out of this export, counted over research/ and rig/ of the working directory (files).\n\n")
        f.write("Single files, by reason:\n")
        for k, v in sorted(skipped.items(), key=lambda x: (-x[1], x[0])):
            f.write(f"{v:8d}  {k}\n")
        f.write("\nWhole directories, by kind (files inside, directories):\n")
        for k, (nd, nf) in sorted(skipped_dirs.items(), key=lambda x: (-x[1][1], x[0])):
            f.write(f"{nf:8d}  in {nd:4d} directories: {k}\n")
        f.write(f"\nNot walked at all: {len(tops)} directories at the top level of the working directory (the SGLang checkout, wt-*, snap-*, tmp-*,\n"
                "scratch-* trees and the backup of recordings). The only files of ours in them outside python/sglang are the co-researcher's\n"
                "notes folder, which is in notes/astra/ASTRA_NOTES/ and tools/lookup_tests/.\n")
    open(os.path.join(adir, "README.md"), "w").write(
        "# Archive\n\n"
        "Everything of ours from the serving track's working directory that is not in the other folders, as plain files with\n"
        "their working-directory paths (`research/...`, `rig/...`, patches at the top) and original modification times: every\n"
        "other `patch-*.diff` (candidates, intermediate builds, the patches of the crashed and the flagged scored runs), the\n"
        "numbered experiment folders `research/bNN/` (scripts, small results, logs), the rig's small logs, and the 7 per-line\n"
        "csv exports of our Nsight Compute reports (`rig/stage_b/ncu_*.csv`).\n\n"
        "`skipped_categories.txt` counts what was left out on purpose: SGLang trees (the checkout and every directory with\n"
        "`python/sglang`: our changes are the patches), model weights, recordings and dumps, the organisers' files, third-party\n"
        "clones and upstream pull-request dumps, compiled code, build output, disassembly and other compiler listings, fetched\n"
        "web pages, marker and empty files, and the files that only served to send runs to the judge\n"
        "(`../results/submissions.csv` has every judge run).\n\n"
        "Binary files are left out as well: the Nsight Systems and Nsight Compute reports and their sqlite exports, the `.npy`,\n"
        "`.npz`, `.pkl` and `.pt` measurement data (bench tables, plans, allocator traces, gate-search grids, expert outputs),\n"
        "the torch-profiler traces, and the 12 recorded expert-routing arrays (4.17 GB, int16 [tokens, 62 layers, 8], made by\n"
        "`../rig/real/analysis/export_*.py` from our recordings) that the placement and lending measurements and the judge twin\n"
        "read. The scripts that made and read all of them are here.\n\n"
        f"Single-file copies of SGLang files that carry our changes ({len(diffs)} files, variants of {len(set(up for _, (_, up) in module_copies.items()))} upstream files such as\n"
        "`kernels/ops/speculative/dflash.py`, `srt/layers/layernorm_sp.py` and `srt/models/muse_spark.py`) are kept as\n"
        "`<name>.vs-base.diff`, a diff against the pinned SGLang commit, not as whole files.\n"
        "Disassembly and other compiler listings are left out (.sass, .ptx, .cubin, .nvdisasm, SASS tables, ELF dumps, Triton\n"
        "IR). The annotated excerpt that shows the race in the lookup kernels is kept (`research/b127/nondet/asm-evidence.txt`).\n"
        "A few files differ from their sources in content (never in modification time): `../tools/export/CONTENT_CHANGES.txt`\n"
        "lists them.\n"
        f"In {renamed} file names a `:` is written `_` here (the memory-replay logs `rig/logs/replay-*-soft_<x>-*.out`, which the\n"
        "scripts wrote as `...-soft:<x>-...`), so that the folder can be checked out on every file system.\n\n"
        "The research log for all of this is `../notes/RESEARCH_LOG.md`; folder and patch names (`bNN`, `patch-PL9qNN.diff`)\n"
        "are referenced there.\n")
    # ---------------------------------------------------------------- summaries, licences, hand-written files
    conv = ("> Source paths in this sheet are those of the working directory. In this repository: `rig/RESEARCH_LOG.md` (also `L:n`,\n"
            "> `LOG:n`, `log:n`) is `notes/RESEARCH_LOG.md`, cited by the line numbers of that file; `mem/<file>` and `memory/<file>` are\n"
            "> `notes/handoffs/<file>`;\n"
            "> `rig/logs/judge-<id8>.json` is `results/judge/{scored,checks}/judge-<id8>.json`; `research/bNN/...` and other `rig/...` paths are\n"
            "> in `archive/` (or `rig/`, `tools/`, `notes/audits/`); `T/` is the final patch's tree, i.e. `python/sglang/` after applying\n"
            "> `final/patch-PL9q31.diff` to SGLang v0.5.23.\n\n")
    facts = "/tmp/serving-export/facts"
    log_map = logref.build_map(open(os.path.join(S, "rig/RESEARCH_LOG.md"), encoding="utf-8").read().split("\n"),
                               open(os.path.join(DEST, "notes/RESEARCH_LOG.md"), encoding="utf-8").read().split("\n"))
    for f in ("history.md", "gains.md", "failures.md", "rig.md", "integrity.md", "third_party.md"):
        src = os.path.join(facts, f)
        if not os.path.isfile(src):
            continue
        t = open(src).read()
        for a, b in (("/home/ubuntu/.claude/projects/-home-ubuntu-okc-work-serving/memory/", "notes/handoffs/"), ("/home/ubuntu/okc-work/serving/", ""),
                     ("/home/ubuntu/okc-history/src/", "<repo>/"), ("/tmp/serving-export/jobs.json", "the judge's job list (`okc serve jobs --json`)"),
                     ("/tmp/serving-export/facts/", "notes/summary/"), ("/home/ubuntu/okc-work/", "")):
            t = t.replace(a, b)
        head, _, rest = t.partition("\n")
        if "> Source paths in this sheet" not in t:
            t = head + "\n\n" + conv + rest.lstrip("\n")
        if EMAIL.search(t.encode()) or TOKEN.search(t.encode()) or "/home/ubuntu" in t:
            problems.append(f"summary sheet {f}: email / token / absolute path left")
        os.makedirs(os.path.join(DEST, "notes", "summary"), exist_ok=True)
        t, n_ref, lost_ref = logref.remap_text(t, log_map)
        if lost_ref and not os.path.isfile(os.path.join(CLEANED, "notes", "summary", f)):   # a hand-cleaned copy drops those passages
            problems.append(f"summary sheet {f}: log references to removed lines only: {lost_ref[:5]}")
        tb, ch = cleaned("notes/summary/" + f, t.encode(), [("line references to the research log renumbered to the exported log", n_ref)] if n_ref else [])
        if ch:
            content_changes["notes/summary/" + f] = ch
        open(os.path.join(DEST, "notes", "summary", f), "wb").write(tb)
        copied.append(("notes/summary/" + f, "(fact sheet compiled from the log, with sources)"))
    lic = "/home/ubuntu/okc-history/src/muse_moe_w4a16/licenses"
    for f in sorted(os.listdir(lic)):
        os.makedirs(os.path.join(DEST, "licenses"), exist_ok=True)
        shutil.copy2(os.path.join(lic, f), os.path.join(DEST, "licenses", f))
        copied.append(("licenses/" + f, os.path.join(lic, f)))
    open(os.path.join(DEST, "results", "README.md"), "w").write(
        "# Results\n\n"
        "`submissions.csv`: every serving-track judge run of this team (38: 10 scored submissions, 28 checks), sorted by time.\n"
        "Times are the judge's `created_at`, UTC, to the second.\n\n"
        "- `kind`: `submit` = scored run (all four loads), `check` = unscored run at one load.\n"
        "- `file`: the patch file, matched by the sha256 the judge recorded (`patch_sha256`).\n"
        "- `speedup`: the score of a scored run (geometric mean of the four per-load ratios); blank for checks, the crashed run and the duplicate.\n"
        "- `passed`: the judge's own verdict. One scored run (`e9e77289`) is `true` with a score although its memory read +13.5 GB over\n"
        "  stock against the +2 GB rule; see the note column and the README's integrity section.\n"
        "- `users`, `memory_over_stock_gb`, `startup_s`, `ratio_1..32` (per-load ratios of a scored run), `tok_s_per_gpu`, `acceptance`\n"
        "  (tokens per verify step), `decode_tok_s_per_user_p50`, `ttft_*`, `decode_kl`, `matching_prefix`, `agreement_*`: the run's own\n"
        "  readings, per load in the order of `users`. `flags`: the launch flags as the judge resolved them (`--no name` drops a judge flag).\n\n"
        "`judge/scored/` and `judge/checks/`: the judge's result JSON (without its start and finish times) and its text summary for\n"
        "every run (the infra-error check and the duplicate have a JSON without a result), plus `judge-<id8>.startup.log`, the\n"
        "server's startup log as the judge returned it\n"
        "(truncated by the judge to its first ~8 KB and last ~24 KB), where we saved it.\n")
    copied.append(("results/README.md", "(built)"))
    hand = "/tmp/serving-export/hand"
    for src, dst in (("README.md", "README.md"), ("FINAL.md", "final/FINAL.md")):
        if os.path.isfile(os.path.join(hand, src)):
            b = open(os.path.join(hand, src), "rb").read()
            if [m for m in EMAIL.findall(b) if not EMAIL_OK.match(m)] or TOKEN.search(b) or b"/home/ubuntu" in b:
                problems.append(f"hand-written {src}: email / token / absolute path")
            os.makedirs(os.path.dirname(os.path.join(DEST, dst)), exist_ok=True)
            open(os.path.join(DEST, dst), "wb").write(b)
            copied.append((dst, "(hand-written)"))
    print("redactions applied (file, count):", redactions)
    for f_, n_ in redactions:
        if n_ == 0:
            problems.append(f"a redaction pattern for {f_} matched nothing")
    kinds = collections.Counter()
    with open(os.path.join(DEST, "tools", "export", "CONTENT_CHANGES.txt"), "w") as f:
        f.write("Files whose exported content differs from the source file (the modification time is the source's in every case).\n"
                "Count = replacements, lines, records or edited passages.\n\n")
        for k in sorted(content_changes):
            for what, n in content_changes[k]:
                f.write(f"{n:6d}  {what:52s}  {k}\n" if len(what) <= 52 else f"{n:6d}  {what}  {k}\n")
                kinds[what] += 1
    copied.append(("tools/export/CONTENT_CHANGES.txt", "(built)"))
    print("content changes (files per kind):", dict(kinds))
    os.makedirs(os.path.join(DEST, "tools", "export"), exist_ok=True)
    missing = sorted(os.path.relpath(os.path.join(r, f), CLEANED) for r, _, fs in os.walk(CLEANED) for f in fs
                     if os.path.relpath(os.path.join(r, f), CLEANED) not in cleaned_used) if os.path.isdir(CLEANED) else ["(no cleaned/ folder beside the script)"]
    for m in missing[:20]:
        problems.append(f"cleaned copy not used: {m}")
    open(os.path.join(DEST, "tools", "export", "BUILD_INFO.txt"), "w").write(
        f"built {utc(time.time())} UTC by build_serving_export.py\nfiles outside archive/: {len(copied)}\nfiles in archive/: {len(manifest)} ({total} bytes), plain files\n"
        "inputs besides the working directory: inputs/jobs.json and inputs/job_notes.json (here); the per-run JSONs (now in results/judge/);\n"
        "the hand-written README.md and final/FINAL.md; the six fact sheets (now in notes/summary/, with their path header added);\n"
        f"the hand-cleaned copies of {len(cleaned_used)} notes (the judge-run logistics taken out; listed in CONTENT_CHANGES.txt);\n"
        "the licence files of muse_moe_w4a16/licenses/. The pinned SGLang tree and the third-party clones used for the copy checks are not\n"
        "part of the export.\n"
        "The folder in the repository was cleaned in place after its first build (2026-11-20 13:29 UTC); the script was then brought up to\n"
        "date, and the build named above is a scratch build that reproduces the folder file by file (same list and content; the same\n"
        "modification time for every file copied from the working directory).\n")
    for r_, ds_, fs_ in os.walk(DEST):
        for n_ in ds_ + fs_:
            if re.search(r'[<>:"|?*\\\x00-\x1f]', n_) or n_.endswith((" ", ".")):
                problems.append(f"file name that some file systems cannot hold: {os.path.relpath(os.path.join(r_, n_), DEST)}")
    print(f"outside archive/: {len(copied)} files; archive/: {len(manifest)} plain files, {total / 1e6:.1f} MB; cleaned copies used: {len(cleaned_used)}; binary data left out: {n_data}")
    print("skipped files:", dict(skipped.most_common(12)))
    print("skipped dirs:", {k: tuple(v) for k, v in skipped_dirs.items()})
    print("module copies exported as diffs:", len(diffs))
    print("PROBLEMS:", len(problems))
    for p in problems[:20]:
        print("  ", p[:200])


if __name__ == "__main__":
    main()
