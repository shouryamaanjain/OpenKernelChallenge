"""Batch 35: why the cubin bytes of A (wt-b) and B (wt-b + in_scope.diff) differ although the SASS is identical.
Parses each extracted cubin (ELF64) and compares every section's bytes, with section names normalized for the
translation unit's anonymous-namespace hash. Then compares the string tables after replacing that hash. Pure
Python, reads compile/{A,B}/elf_<build>/. Run: python3 -I compare_elf.py"""
import pathlib
import re
import struct

HERE = pathlib.Path(__file__).resolve().parent
# the two per-translation-unit hashes nvcc puts in names (anonymous namespace, internal linkage); they hash the
# path of the .cu file, which is compile/A/... in one build and compile/B/... in the other
ANON = re.compile(rb"_(?:GLOBAL__N__|INTERNAL_)[0-9a-f]+_[0-9]+_[A-Za-z0-9_]+?_cu_[0-9a-f]+")


def sections(path: pathlib.Path) -> dict[bytes, bytes]:
    b = path.read_bytes()
    assert b[:4] == b"\x7fELF" and b[4] == 2, path
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3A)
    hdrs = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
    strtab = hdrs[shstrndx]
    names = b[strtab[4]:strtab[4] + strtab[5]]
    out = {}
    for h in hdrs:
        name = names[h[0]:names.index(b"\0", h[0])]
        data = b"" if h[1] == 8 else b[h[4]:h[4] + h[5]]  # SHT_NOBITS has no bytes
        out[ANON.sub(b"_ANON_", name)] = data
    return out


ok = True
for build in ("rows8", "rows32", "full", "route_rows", "attention"):
    ea, eb = sorted((HERE / "A" / f"elf_{build}").iterdir()), sorted((HERE / "B" / f"elf_{build}").iterdir())
    assert len(ea) == len(eb) == 1, (ea, eb)
    sa, sb = sections(ea[0]), sections(eb[0])
    assert sa.keys() == sb.keys(), build
    code = [n for n in sa if n.startswith((b".text", b".nv.constant", b".nv.info", b".nv.shared", b".nv.global"))]
    code_same = all(sa[n] == sb[n] for n in code)
    differ = [n.decode() for n in sa if sa[n] != sb[n]]
    norm_same = all(ANON.sub(b"_ANON_", sa[n]) == ANON.sub(b"_ANON_", sb[n]) for n in sa)
    ok &= code_same and norm_same
    print(f"{build}: {len(sa)} sections; code/constant/info sections ({len(code)}, "
          f"{sum(len(sa[n]) for n in code)} bytes) {'byte-identical' if code_same else 'DIFFER'}; "
          f"sections whose raw bytes differ: {differ}; all identical after the hash is normalized: {norm_same}")
print("RESULT:", "only the translation-unit hash in names differs" if ok else "OTHER DIFFERENCES")
