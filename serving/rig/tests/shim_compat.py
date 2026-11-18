"""Do the rig shim's source edits still match a tree? (CPU only, no imports of the tree)

    python3 rig/tests/shim_compat.py <tree> [<tree> ...]
The shim (rig/shim/sitecustomize.py) patches source lines of a tree at import to add logging and negative controls;
an edit must match exactly once or the server dies at startup with "rig shim: expected exactly one of ...". Trees
reword lines (hygiene passes, trims), so run this on every new tree BEFORE queueing a chain: it evaluates the shim
with every RIG_* switch on and checks each edit of each patched module against the tree's file.
"""
import os
import sys

SHIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shim", "sitecustomize.py")
# Switches that only make sense for some trees: reported, not counted as failures.
OPTIONAL = {"RIG_SP_ORDERED_EXPERTS": "block-cyclic (pipelined) SP layout trees only",
            "RIG_LOG_SP_PIPELINE": "pipelined trees only", "RIG_SP_FUSED": "rig-only fused collectives"}
VARIANTS = [{"RIG_REPLICA_BREAK": "rows"}, {"RIG_REPLICA_BREAK": "table"}]
SWITCHES = ["RIG_LEND_MIN_ROUTES", "RIG_LOG_LENDING", "RIG_LEND_BREAK", "RIG_LEND_BREAK_SCALE", "RIG_LOG_REPLICAS",
            "RIG_REPLICA_BREAK_SCALE", "RIG_SP_MIN_TOKENS", "RIG_OPROJ_BREAK", "RIG_LOG_OPROJ"] + sorted(OPTIONAL)


def edits_for(env):
    saved = dict(os.environ)
    for k in [k for k in os.environ if k.startswith("RIG_")]:
        del os.environ[k]
    os.environ.update(env)
    ns = {"__name__": "rig_shim_probe", "__file__": SHIM}
    meta = list(sys.meta_path)
    try:
        exec(compile(open(SHIM).read(), SHIM, "exec"), ns)
    finally:
        sys.meta_path[:] = meta
        os.environ.clear()
        os.environ.update(saved)
    return ns["_SOURCE_PATCHES"]


def check(tree):
    bad = 0
    seen = set()
    for switch in SWITCHES:
        for variant in ([{}] if switch != "RIG_LOG_REPLICAS" else [{}] + VARIANTS):
            env = {switch: "1", **variant}
            for module, edits in edits_for(env).items():
                path = os.path.join(tree, "python", *module.split(".")) + ".py"
                if not os.path.exists(path):
                    print(f"  {switch}: {module} not in the tree")
                    continue
                src = open(path).read()
                for edit in edits:
                    choices = edit if isinstance(edit, list) else [edit]
                    key = (module, choices[0][0])
                    hits = [old for old, _ in choices if src.count(old) == 1]
                    if hits:
                        src = src.replace(hits[0], dict(choices)[hits[0]])
                        continue
                    if key in seen:
                        continue
                    seen.add(key)
                    tag = "optional" if switch in OPTIONAL else "MISSING"
                    bad += tag == "MISSING"
                    counts = [src.count(old) for old, _ in choices]
                    note = f" ({OPTIONAL[switch]})" if switch in OPTIONAL else ""
                    print(f"  {tag} {switch}{variant or ''}{note}: {module}: matches {counts}: {choices[0][0][:110]!r}")
    return bad


total = 0
for tree in sys.argv[1:]:
    print(f"{tree}:")
    n = check(tree)
    print(f"  -> {'OK' if n == 0 else str(n) + ' edit(s) do not match'}")
    total += n
sys.exit(1 if total else 0)
