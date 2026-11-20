"""Release step: resolve preprocessor conditionals that are constant for EVERY build that compiles a CUDA source
(macros fixed by the shipped knobs), with unifdef; proves equivalence by comparing `cpp` output of the original and the
reduced source under each real build's flag set (includes stripped). Same compiled code, fewer bytes.
usage: python dev/unif.py in.py out.py [BLOCK ...]"""
import re, subprocess, sys, tempfile, os

CFG = {
    # block: (fixed macros {name: value}, list of build flag sets used for the equivalence proof)
    "_X_CUDA_SRC": (
        {"OKC_NS": 3, "OKC_NSF": 3, "OKC_NW": 16, "OKC_FAST1": 0, "OKC_EPI4": 0, "OKC_WGS": 1, "OKC_PRMTSC": 1,
         "OKC_DQ7": 1, "OKC_TINY": 0, "OKC_WS": 0},
        [[], ["-DOKC_NOFENCE=1"], ["-DOKC_NOFENCE=1", "-DOKC_MERGEF=1"], ["-DOKC_NOFENCE=1", "-DOKC_RBN=3"],
         ["-DOKC_LFTRIG=0"], ["-DOKC_XTRIG=0"], ["-DOKC_XEW=1"], ["-DOKC_NOFENCE=1", "-DOKC_FINPP=1"], ["-DOKC_FINPP=1"],
         ["-DOKC_FINPP=1", "-DOKC_GATHC=1"], ["-DOKC_NOFENCE=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1"],
         ["-DOKC_NOFENCE=1", "-DOKC_MERGEF=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1"],
         ["-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2"], ["-DOKC_NOFENCE=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2"],
         ["-DOKC_NOFENCE=1", "-DOKC_MERGEF=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2"],
         ["-DOKC_MERGEF=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2"],
         ["-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1"],
         ["-DOKC_NOFENCE=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1"],
         ["-DOKC_NOFENCE=1", "-DOKC_MERGEF=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1"],
         ["-DOKC_MERGEF=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1"],
         ["-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_GRP=1"],
         ["-DOKC_NOFENCE=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_GRP=1"],
         ["-DOKC_NOFENCE=1", "-DOKC_MERGEF=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_GRP=1"],
         ["-DOKC_MERGEF=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_GRP=1"],
         ["-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_LOCK=1"],
         ["-DOKC_NOFENCE=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_LOCK=1"],
         ["-DOKC_NOFENCE=1", "-DOKC_MERGEF=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_LOCK=1"],
         ["-DOKC_MERGEF=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_LOCK=1"],
         ["-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_EREL=2", "-DOKC_PFL2=1"],
         ["-DOKC_NOFENCE=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_EREL=2", "-DOKC_PFL2=1"],
         ["-DOKC_NOFENCE=1", "-DOKC_MERGEF=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_EREL=2", "-DOKC_PFL2=1"],
         ["-DOKC_MERGEF=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_EREL=2", "-DOKC_PFL2=1"],
         ["-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_XREL=1"],
         ["-DOKC_NOFENCE=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_XREL=1"],
         ["-DOKC_NOFENCE=1", "-DOKC_MERGEF=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_XREL=1"],
         ["-DOKC_MERGEF=1", "-DOKC_FINPP=1", "-DOKC_GATHC=1", "-DOKC_EFIN=2", "-DOKC_RTC=1", "-DOKC_XREL=1"]],
        ["-DOKC_NS=3", "-DOKC_NSF=3", "-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_PRMTSC=1", "-DOKC_DQ7=1"]),
}
_MB = ["-DCMPCT", "-DMOE_CW", "-DEARLY2", "-DDEPTHF=2", "-DLTOUCH", "-DHTOUCH", "-DDQ_GRAB=1", "-DWMMA16"]
CFG.update({
    "CUDA_SRC": ({}, [[]], []),
    "PX_SRC": ({}, [[]], []),
    "LV_SRC": ({}, [[]], []),
    "UK_SRC": ({}, [[]], []),
    "ATTN_SRC": ({"PQ": 1}, [[]], ["-DPQ=1"]),
    "PJ_SRC": ({}, [[]], ["-DMK_MORE", "-DD9_LAYOUT"]),
    "MOE_SRC": ({"MOE_UWARM": None, "MOE_HYB": None}, [["-DWCE", "-DWSTEP8"], ["-DDBG_NOW"], ["-DDBG_NOW", "-DSC6"],
                 ["-DDBG_NOW", "-DMPASS"], ["-DDBG_NOW", "-DMPASS", "-DSC6"], ["-DDBG_NOW", "-DMPASS", "-DMPL2"], ["-DWMAX_NV=32", "-DWCE", "-DWSTEP8"]], _MB),
    "MOE8_SRC": ({}, [[], ["-DSC6"], ["-DM8_FIXED", "-DM8_PWC"], ["-DM8_FIXED", "-DM8_PWC", "-DSC6"], ["-DM8_FIXED"]], []),
    "_A7_ATT7_CUDA_SRC": ({}, [["-DOKC_A7EARLY=%d" % e, "-DOKC_PDLKV2=%d" % k, "-DOKC_STN=%d" % t] for e in (0, 1) for k in (0, 1) for t in (2, 3, 4)],
                          ["-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1", "-DOKC_SM90=1"]),
})
DERIVED = {"_X_CUDA_SRC": ["FAST1_ON", "SKDYN"]}


def discover(text, sets, base):
    """macros with one unconditional top-level '#define X v' (simple v) or an '#ifndef X / #define X v / #endif' default,
    never passed by any build flag set and never #undef'd / redefined; plus macros every flag set passes with one value"""
    passed_any = {f[2:].split("=")[0] for fl in sets for f in fl if f.startswith("-D")}
    out = {}
    lines = text.split("\n")
    depth, cnt, vals = 0, {}, {}
    for i, l in enumerate(lines):
        t = l.strip()
        m = re.match(r'#\s*define\s+([A-Za-z_]\w*)(\s+(-?\w+))?\s*$', t)
        if m:
            cnt[m.group(1)] = cnt.get(m.group(1), 0) + 1
            nm = m.group(1)
            v = m.group(3) if m.group(3) is not None else ""
            wrapped = depth == 1 and i >= 1 and lines[i - 1].strip() == "#ifndef " + nm and i + 1 < len(lines) and lines[i + 1].strip() == "#endif"
            if depth == 0 or wrapped:
                vals[nm] = v
        elif re.match(r'#\s*define\s+([A-Za-z_]\w*)', t):
            nm = re.match(r'#\s*define\s+([A-Za-z_]\w*)', t).group(1)
            cnt[nm] = cnt.get(nm, 0) + 2
        if re.match(r'#\s*undef\s+(\w+)', t):
            nm = re.match(r'#\s*undef\s+(\w+)', t).group(1)
            cnt[nm] = cnt.get(nm, 0) + 2
        if re.match(r'#\s*if', t):
            depth += 1
        elif re.match(r'#\s*endif', t):
            depth -= 1
    for nm, v in vals.items():
        if cnt.get(nm) == 1 and nm not in passed_any and re.fullmatch(r'-?\d+|', v):
            out[nm] = int(v) if v else 1
    return out


def block(s, name):
    for q in ('"""', "'''"):
        m = re.search(r'^' + re.escape(name) + r' = r' + q, s, re.M)
        if m:
            return m.end(), s.index(q, m.end())
    raise KeyError(name)


def cpp(text, flags):
    body = "\n".join(l for l in text.split("\n") if not l.strip().startswith("#include"))
    with tempfile.NamedTemporaryFile("w", suffix=".cu", delete=False) as f:
        f.write(body)
    try:
        r = subprocess.run(["cpp", "-P", "-undef", "-nostdinc", "-x", "c++", "-D__CUDACC__", "-D__CUDA_ARCH__=900",
                            "-D__cplusplus=201703L", *flags, f.name], capture_output=True, text=True)
    finally:
        os.unlink(f.name)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[:2000])
    return " ".join(r.stdout.split())


def macro_value(text, flags, mac):
    out = cpp(text + "\n#if " + mac + "\n__MACRO_IS_TRUE__\n#else\n__MACRO_IS_FALSE__\n#endif\n", flags)
    return 1 if out.endswith("__MACRO_IS_TRUE__") else 0


def unwrap(text, fixed, passed):
    for k, v in fixed.items():
        if k in passed or v is None:
            continue
        pat = re.compile(r'^#ifndef ' + k + r'\n#define ' + k + r' ([^\n]*)\n#endif\n', re.M)
        m = pat.search(text)
        if m:
            assert m.group(1).strip() == str(v), (k, m.group(1), v)
            text = text[:m.start()] + "#define " + k + " " + m.group(1) + "\n" + text[m.end():]
    return text


def run(src_text, name):
    fixed, variants, base = CFG[name]
    sets = [base + v for v in variants]
    fixed = dict(fixed)
    for k, v in discover(src_text, [[]] + variants, base).items():
        fixed.setdefault(k, v)
    for d in DERIVED.get(name, []):
        vals = {macro_value(src_text, fl, d) for fl in sets}
        assert len(vals) == 1, (d, vals)
        fixed[d] = vals.pop()
    passed = {f[2:].split("=")[0] for f in base}
    t = unwrap(src_text, fixed, passed)
    with tempfile.NamedTemporaryFile("w", suffix=".cu", delete=False) as f:
        f.write(t)
    args = ["unifdef", "-k", "-B"] + [("-U%s" % k) if v is None else ("-D%s=%s" % (k, v)) for k, v in fixed.items()] + [f.name]
    r = subprocess.run(args, capture_output=True, text=True)
    os.unlink(f.name)
    assert r.returncode in (0, 1), r.stderr
    out = r.stdout
    for fl in sets:
        a, b = cpp(src_text, fl), cpp(out, fl)
        assert a == b, ("cpp mismatch", name, fl, len(a), len(b))
    return out, fixed


if __name__ == "__main__":
    IN, OUT = sys.argv[1], sys.argv[2]
    names = sys.argv[3:] or list(CFG)
    s = open(IN).read()
    for name in names:
        a, b = block(s, name)
        new, fx = run(s[a:b], name)
        print(f"{name}: {b - a} -> {len(new)} bytes ({len(new) - (b - a):+d}); fixed {fx}")
        s = s[:a] + new + s[b:]
    open(OUT, "w").write(s)
    compile(s, OUT, "exec")
    print(OUT, len(s.encode()), "bytes")
