"""Why does the upstream check call a function's analysis incomplete? argv[1] = checker, argv[2:] = SASS dumps."""
import collections
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("wgmma_rs_hazard", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
for path in sys.argv[2:]:
    funcs = mod.parse_sass(open(path, errors="replace").read())
    for name, ins in funcs.items():
        linked = mod._link(ins)
        ops = collections.Counter(x.op.split(".")[0] for x in ins)
        brx = [(hex(x.addr), x.text) for x in ins if x.op.split(".")[0] in ("BRX", "JMX")]
        unresolved = []
        idx = {x.addr for x in ins}
        for x in ins:
            if x.op.split(".")[0] in ("BRA", "JMP", "CALL"):
                import re
                tgt = None
                for o in x.ops:
                    m = re.match(r"^`?\(?(0x[0-9a-f]+)", o)
                    if m:
                        tgt = int(m.group(1), 16)
                if tgt is not None and tgt not in idx:
                    unresolved.append((hex(x.addr), x.text))
        gm = [x for x in ins if x.gmma]
        dep = collections.Counter(x.depbar for x in ins if x.depbar is not None)
        print(f"{path.split('/')[-2]}/{path.split('/')[-1]} {name[:60]}: {len(ins)} ins, linked={linked}, GMMA {len(gm)}, gsb0 {sum(1 for x in gm if x.gmma['gsb0'])}, "
              f"DEPBAR {dict(dep)}, BRX/JMX {len(brx)}, unresolved targets {len(unresolved)}, CALL {ops['CALL']}, BRA {ops['BRA']}, RET {ops['RET']}, EXIT {ops['EXIT']}")
        for b in brx[:5] + unresolved[:5]:
            print("      ", b)
