"""Run the upstream RS-wgmma hazard check (sglang PR #50799, file passed as argv[1]) on SASS dumps (argv[2:]).

    python3 -I research/b93/run_hazard.py research/b93/pr50799/wgmma_rs_hazard.py FILE.sass ...
Prints per file: functions, GMMA instructions (register-input ones), problems.
"""
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("wgmma_rs_hazard", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
bad = 0
for path in sys.argv[2:]:
    text = open(path, errors="replace").read()
    funcs = mod.parse_sass(text)
    gm = sum(1 for ins in funcs.values() for x in ins if x.gmma)
    rs, problems = mod.check_sass(text)
    waits = sorted({x.depbar for ins in funcs.values() for x in ins if x.depbar is not None})
    print(f"{path}: {len(funcs)} functions, {sum(len(v) for v in funcs.values())} instructions, GMMA {gm} (register-input {rs}), "
          f"wait_group depths {waits}, problems {len(problems)}")
    for p in problems[:12]:
        print("    ", p[:300])
    bad += len(problems)
print("TOTAL problems", bad)
