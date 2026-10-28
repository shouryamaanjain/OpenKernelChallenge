"""Release form of a CUDA source string: drops the blocks of dev-only macros (treated as undefined) and comments.
release_src(src) -> str. Handles #ifdef / #ifndef / #if defined(X) (single macro) / #else / #endif nesting; any other
#if line is kept verbatim with its block."""
import re

DEV = {"MH_TRACE", "MH_NOW", "MH_NOCOMP", "MH_ASYNC", "MH_CONT"}


def _cond(line):
    """(macro, polarity) if the line opens a block on a single dev macro, else None"""
    m = re.match(r"\s*#\s*ifdef\s+(\w+)\s*$", line)
    if m and m.group(1) in DEV:
        return m.group(1), True
    m = re.match(r"\s*#\s*ifndef\s+(\w+)\s*$", line)
    if m and m.group(1) in DEV:
        return m.group(1), False
    m = re.match(r"\s*#\s*if\s+defined\((\w+)\)\s*$", line)
    if m and m.group(1) in DEV:
        return m.group(1), True
    return None


def drop_small_wgmma(src, nmax=32):
    """release with mma.sync up to N nmax: the wgmma_nN wrappers for N <= nmax and their dispatch lines are dead"""
    out = []
    skip = False
    for line in src.split("\n"):
        m = re.match(r"__device__ __forceinline__ void wgmma_n(\d+)\(", line)
        if m:
            skip = int(m.group(1)) <= nmax
        if skip:
            if line.startswith("}"):
                skip = False
            continue
        m = re.match(r"\s*(else )?if constexpr \(N == (\d+)\) wgmma_n\d+\(", line)
        if m and int(m.group(2)) <= nmax:
            continue
        out.append(line)
    r = "\n".join(out)
    # the first remaining dispatch line must be an "if", not an "else if"
    r = re.sub(r"(void wgmma\(float\* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc\) \{\n)\s*else if constexpr",
               r"\1  if constexpr", r)
    return r


def release_src(src):
    out = []
    stack = []   # entries: ("dev", keep_now, else_seen) or ("other",)
    keep = True
    for line in src.split("\n"):
        st = line.strip()
        c = _cond(line)
        if c is not None:
            # dev macro undefined: #ifdef -> false branch first, #ifndef -> true branch first
            active = not c[1]
            stack.append(["dev", keep, active])
            keep = keep and active
            continue
        if re.match(r"\s*#\s*if", line):
            stack.append(["other", keep])
            if keep:
                out.append(line)
            continue
        if re.match(r"\s*#\s*else\b", line) and stack:
            top = stack[-1]
            if top[0] == "dev":
                top[2] = not top[2]
                keep = top[1] and top[2]
                continue
            if top[1]:
                out.append(line)
            continue
        if re.match(r"\s*#\s*endif\b", line) and stack:
            top = stack.pop()
            if top[0] == "dev":
                keep = top[1]
                continue
            keep = top[1]
            if keep:
                out.append(line)
            continue
        if not keep:
            continue
        if st.startswith("//"):
            continue
        m = re.search(r"\s+//\s.*$", line)
        if m and '"' not in line[: m.start()] and not line.rstrip().endswith("\\"):
            line = line[: m.start()]
        out.append(line)
    assert not stack, "unbalanced #if"
    return "\n".join(out)


if __name__ == "__main__":
    import sys, importlib.util
    spec = importlib.util.spec_from_file_location("ms", sys.argv[1])
    M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
    r = release_src(M.MOEH_SRC)
    print(len(M.MOEH_SRC), "->", len(r))
