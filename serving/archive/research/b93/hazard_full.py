"""The upstream RS-wgmma hazard check (sglang PR #50799) with indirect branches resolved from the object's jump tables.

    python3 -I research/b93/hazard_full.py research/b93/pr50799/wgmma_rs_hazard.py OBJECT.o|LIB.so ...
The upstream check gives up on BRX (a switch's jump table). Here every BRX gets as successors all words of the
function's .nv.constant2 section that are instruction addresses of that function (a superset of its real targets, so
nothing reachable is left out). BRA.DIV / BRA.CONV also fall through here (upstream treats them as unconditional and
so never walks the fast path behind them). Prints per function: GMMA counts, wait depths, problems.
"""
import importlib.util
import re
import subprocess
import sys

spec = importlib.util.spec_from_file_location("wgmma_rs_hazard", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
import os
CUOBJDUMP = os.environ.get("CUOBJDUMP", "/usr/local/cuda-13.2/bin/cuobjdump")


def constants(path):
    """{function: [words]} of each .nv.constant2.<function> section."""
    text = subprocess.run([CUOBJDUMP, "-elf", path], capture_output=True, text=True).stdout
    out, cur = {}, None
    for line in text.split("\n"):
        m = re.match(r"^\.nv\.constant2\.(\S+)\s*$", line)
        if m:
            cur = out.setdefault(m.group(1), [])
        elif cur is not None and re.match(r"^(0x[0-9a-f]{8}\s*)+$", line):
            cur += [int(w, 16) for w in line.split()]
        elif line.strip() == "" and cur:
            cur = None
        elif line.startswith("."):
            cur = None
    return out


total = 0
for path in sys.argv[2:]:
    sass = subprocess.run([CUOBJDUMP, "-sass", path], capture_output=True, text=True).stdout
    funcs = mod.parse_sass(sass)
    tables = constants(path)
    orig_link = mod._link
    for name, ins in funcs.items():
        gm = [x for x in ins if x.gmma]
        if not gm:
            continue
        words = tables.get(name, [])
        idx = {x.addr: i for i, x in enumerate(ins)}

        def link(ins_, words=words, idx=idx):
            ok = orig_link(ins_)
            for i, x in enumerate(ins_):
                if x.op.split(".")[0] == "BRA" and x.op != "BRA" and i + 1 < len(ins_) and i + 1 not in x.succ:
                    x.succ = x.succ + [i + 1]
            brx = [x for x in ins_ if x.op.split(".")[0] in ("BRX", "JMX")]
            if not brx:
                return ok
            targets = sorted({idx[w] for w in words if w in idx})
            for x in brx:
                x.succ = targets
                x.back = any(ins_[t].addr <= x.addr for t in targets)
            # Everything else the upstream link resolves; an unresolved direct target would have printed below.
            direct_ok = True
            for x in ins_:
                if x.op.split(".")[0] in ("BRA", "JMP", "CALL"):
                    for o in x.ops:
                        m = re.match(r"^`?\(?(0x[0-9a-f]+)", o)
                        if m and int(m.group(1), 16) not in idx:
                            direct_ok = False
            return direct_ok and bool(targets)

        mod._link = link
        rs, viol, complete = mod.check_function(ins)
        mod._link = orig_link
        # Reachability with the resolved tables: every instruction should be reachable from the entry.
        seen, work = {0}, [0]
        while work:
            i = work.pop()
            for s in ins[i].succ:
                if s not in seen:
                    seen.add(s)
                    work.append(s)
        dead = len(ins) - len(seen)
        dep = sorted({x.depbar for x in ins if x.depbar is not None})
        brx_n = sum(1 for x in ins if x.op.split(".")[0] in ("BRX", "JMX"))
        print(f"{path.split('/')[-1]} :: {name[-70:]}\n    {len(ins)} instructions ({dead} unreachable), GMMA {len(gm)} (register-input {rs}), wait depths {dep}, "
              f"indirect branches {brx_n} with {len([w for w in words if w in idx])} table words, complete={complete}, violations {len(viol)}")
        for v in viol[:10]:
            print("       ", v[:260])
        total += len(viol) + (0 if complete else 1)
print("TOTAL problems (violations + incomplete functions):", total)
