"""summarize.py OUT_PREFIX...: per kernel function: registers, spills, stack, static smem (ptxas), SASS instruction count."""
import re, sys
def short(fn):
    for name in ("attn8w_kernel", "attn8_kernel", "lean8s_kernel", "moe_kernel", "route_rows_kernel", "route_experts_kernel",
                 "route_starts_kernel", "route_chunks_kernel", "route_counts_kernel"):
        if name in fn:
            return name
    return fn

def parse(prefix):
    log = open(prefix + ".log").read()
    res = {}
    cur = None
    for line in log.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line) or re.search(r"Function properties for (\S+)", line)
        if m: cur = m.group(1)
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m and cur: res.setdefault(cur, {}).update(stack=int(m.group(1)), spill_st=int(m.group(2)), spill_ld=int(m.group(3)))
        m = re.search(r"Used (\d+) registers.*?(\d+) bytes smem", line)
        if m and cur: res.setdefault(cur, {}).update(regs=int(m.group(1)), smem=int(m.group(2)))
        elif cur and (m := re.search(r"Used (\d+) registers", line)): res.setdefault(cur, {}).update(regs=int(m.group(1)))
    sass = open(prefix + ".sass").read()
    funcs = {}
    name = None
    for line in sass.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m: name = m.group(1); funcs[name] = []; continue
        if name and re.match(r"\s*/\*[0-9a-f]{4,}\*/", line): funcs[name].append(line)
        elif name and re.match(r"\s*/\* 0x[0-9a-f]{16} \*/", line): funcs[name].append(line)
    return res, funcs
if __name__ == "__main__":
    for p in sys.argv[1:]:
        res, funcs = parse(p)
        for fn, lines in funcs.items():
            n = sum(1 for l in lines if re.match(r"\s*/\*[0-9a-f]{4,}\*/", l))
            r = res.get(fn, {})
            short = re.sub(r"_Z\w*?(attn8w_kernel|attn8_kernel|lean8s_kernel|moe_kernel|[A-Za-z_]+kernel)\w*", r"\1", fn)
            print(f"{p.split('/')[-1]:28s} {short[:40]:40s} instr={n:6d} regs={r.get('regs')} stack={r.get('stack')} spill={r.get('spill_st')}/{r.get('spill_ld')} smem={r.get('smem')}")
