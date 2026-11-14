"""Mechanical split of nvfp4_experts.cuh (snapshot in base/) into headers; every moved line verbatim.
Writes split/<variant>/{nvfp4_experts*.cuh, muse_spark_nvfp4_experts.py} for two variants:
  host   : device kernel stays in nvfp4_experts.cuh; launch code -> nvfp4_experts_launch.cuh;
           route-row layout -> nvfp4_experts_routes.cuh
  host+ptx: as host, plus the PTX / numeric primitives -> nvfp4_experts_ptx.cuh (device file near 2k lines)
and checks that the multiset of non-added lines equals the original's (nothing edited, nothing lost).
Run: python3 -I make_split.py"""
import collections
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = (HERE / "base" / "nvfp4_experts.cuh").read_text().split("\n")
assert SRC[-1] == "", "file ends with a newline"
SRC = SRC[:-1]
N = len(SRC)


def L(a, b):  # 1-indexed inclusive line range of the snapshot
    return SRC[a - 1 : b]


def check_markers():
    assert SRC[2399 - 1] == "}  // namespace", SRC[2398]
    assert SRC[2401 - 1] == "namespace {" and SRC[2503 - 1] == "#if TOPK_N == 1"
    assert SRC[2505 - 1] == "namespace {" and SRC[2625 - 1] == "}  // namespace"
    assert SRC[2627 - 1].startswith("/// \\brief Weighted sum") and SRC[2705 - 1] == "#else"
    assert SRC[2770 - 1] == "#endif" and SRC[N - 1] == "}  // namespace sglang" and N == 2772
    assert SRC[284 - 1].startswith("__device__ __forceinline__ unsigned long long gtime()")
    assert SRC[654 - 1] == "}" and SRC[656 - 1].startswith("// Unit pools")
    assert SRC[34 - 1] == "namespace {" and SRC[32 - 1] == "namespace sglang {"


def build(with_ptx):
    added = []

    def add(*lines):
        added.extend(lines)
        return list(lines)

    files = {}
    if with_ptx:
        files["nvfp4_experts_ptx.cuh"] = (
            add("#pragma once", "", "#include <cstdint>", "#include <cuda_bf16.h>", "")
            + add("namespace sglang {", "namespace {", "")
            + L(284, 654)
            + add("", "}  // namespace", "}  // namespace sglang")
        )
        device = L(1, 15) + add('#include "nvfp4_experts_ptx.cuh"') + L(16, 283) + L(656, 2400)
        # (line 655 is the blank between dequant_p and the unit-pool comment; 283 is already blank)
    else:
        device = L(1, 2400)
    files["nvfp4_experts.cuh"] = device + add("}  // namespace sglang")
    files["nvfp4_experts_routes.cuh"] = (
        add("#pragma once", "", '#include "nvfp4_experts.cuh"', "", "namespace sglang {", "")
        + L(2505, 2625)
        + add("", "}  // namespace sglang")
    )
    files["nvfp4_experts_launch.cuh"] = (
        add("#pragma once", "", '#include "nvfp4_experts.cuh"', "#if TOPK_N == 1", '#include "nvfp4_experts_routes.cuh"')
        + add("#endif", "", "namespace sglang {", "")
        + L(2401, 2503)
        + L(2626, N)
    )
    # verbatim check: every original line is used once, except the lines deliberately dropped
    dropped = {2504: "blank after #if (would be a double blank)"}
    if with_ptx:
        dropped[655] = "blank between the moved primitives and the next block"
    want = collections.Counter(SRC[i - 1] for i in range(1, N + 1) if i not in dropped)
    got = collections.Counter()
    for name, lines in files.items():
        got.update(lines)
    got.subtract(collections.Counter(added))
    got = +got
    assert got == want, (sorted((want - got).items())[:5], sorted((got - want).items())[:5])
    return files, added, dropped


def main():
    check_markers()
    for variant, with_ptx in (("host", False), ("host_ptx", True)):
        files, added, dropped = build(with_ptx)
        out = HERE / "split" / variant
        out.mkdir(parents=True, exist_ok=True)
        for name, lines in files.items():
            (out / name).write_text("\n".join(lines) + "\n")
        sizes = {k: len(v) for k, v in files.items()}
        print(variant, sizes, "added lines:", len(added), "dropped:", sorted(dropped))
    print("verbatim check passed for both variants")


main()
