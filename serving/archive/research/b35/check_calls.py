"""Batch 35: static check of diff 04's keyword arguments, which compileall cannot catch. Every call (in the applied
files, and anywhere else under wt-b/python/sglang) to a function whose call sites diff 04 changed must bind against
that function's signature: no unknown keyword, no surplus positional, every required parameter given. Also lists, for
the memoized ones, whether their call sites agree on positional vs keyword form (cache_once keys on both).
Run: python3 -I check_calls.py"""
import ast
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
TREE = HERE.parent.parent / "wt-b"
APPLIED = HERE / "applied"
NAMES = {"_max_active_clusters", "_qk_norm_lanes", "_sliding_plan", "_full_plan", "verify_attention_plan",
         "_verify_attention_inputs", "_forward_sp_experts_gathered", "runs_sp", "_forward_experts_kernel",
         "projection_max_tokens", "_pack_matrix", "qk_norm_triton_config"}

applied = {p.relative_to(APPLIED) for p in APPLIED.rglob("*.py")}
files = {rel: APPLIED / rel for rel in applied}
for p in (TREE / "python/sglang").rglob("*.py"):
    files.setdefault(p.relative_to(TREE), p)

defs, calls = {}, []
for rel, path in files.items():
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in NAMES:
            a = node.args
            pos = [x.arg for x in a.posonlyargs + a.args]
            method = bool(pos) and pos[0] in ("self", "cls")
            defs.setdefault(node.name, []).append(dict(pos=pos[1:] if method else pos, kwonly=[x.arg for x in a.kwonlyargs],
                                   ndef=len(a.defaults), kwdef={x.arg for x, d in zip(a.kwonlyargs, a.kw_defaults)
                                                                if d is not None},
                                   varargs=a.vararg is not None, varkw=a.kwarg is not None,
                                   memo=any(getattr(d, "id", getattr(d, "attr", "")) in ("cache_once", "lru_cache",
                                                                                         "cache")
                                            or (isinstance(d, ast.Call)
                                                and getattr(d.func, "id", getattr(d.func, "attr", ""))
                                                in ("lru_cache", "cache_once")) for d in node.decorator_list),
                                   where=f"{rel}:{node.lineno}", file=rel))
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name in NAMES:
                calls.append((name, rel, node.lineno, len(node.args), [k.arg for k in node.keywords],
                              any(isinstance(x, ast.Starred) for x in node.args) or any(k.arg is None
                                                                                       for k in node.keywords)))

def problems(d, npos, kws, star):
    params = d["pos"] + d["kwonly"]
    errs = []
    if star:
        return errs
    if npos > len(d["pos"]) and not d["varargs"]:
        errs.append(f"{npos} positional > {len(d['pos'])}")
    for k in kws:
        if k not in params and not d["varkw"]:
            errs.append(f"unknown keyword {k}")
        if k in d["pos"][:npos]:
            errs.append(f"{k} given twice")
    required = d["pos"][:len(d["pos"]) - d["ndef"]] + [k for k in d["kwonly"] if k not in d["kwdef"]]
    given = set(d["pos"][:npos]) | set(kws)
    return errs + [f"missing {r}" for r in required if r not in given]


bad = 0
forms = {}
for name, rel, line, npos, kws, star in sorted(calls, key=lambda c: (c[0], str(c[1]), c[2])):
    cands = [d for d in defs[name] if d["file"] == rel] or defs[name]
    results = [(d, problems(d, npos, kws, star)) for d in cands]
    fits = [d for d, e in results if not e]
    errs = [] if fits else results[0][1]
    used = (fits or cands)[0]
    forms.setdefault(used["where"], set()).add((npos, tuple(sorted(kws))))
    bad += bool(errs)
    print(f"{'BAD ' if errs else 'ok  '}{name}({npos} positional, keywords {kws}) at {rel}:{line} -> {used['where']}"
          + (f": {errs}" if errs else ""))
print()
for name in sorted(NAMES):
    if name not in defs:
        print(f"{name}: no definition found")
        bad += 1
        continue
    for d in defs[name]:
        if d["memo"]:
            print(f"{name} (memoized, {d['where']}): call forms {sorted(forms.get(d['where'], []))}")
print("RESULT:", "every call binds" if not bad else f"{bad} problems")
