"""Write the review diffs and measure patch bytes, with git-style headers
rewritten to the in-repo path so the byte counts do not depend on where the
compared files live.  Run: nice -n 19 python3 -I measure.py"""

import pathlib
import subprocess

S = pathlib.Path("/home/ubuntu/okc-work/serving")
HERE = S / "research/b69/trim"
REL = "python/sglang/srt/layers/layernorm_sp.py"
FILES = {
    "base": S / "rig/upstream/base-wt" / REL,
    "N1": S / "snap-N1" / REL,
    "V7": S / "snap-V7" / REL,
    "W5": S / "snap-W5" / REL,
    "trim(b68)": S / "research/b68/size3/layernorm_sp.trim.py",
    "trim2": HERE / "layernorm_sp.trim2.py",
    "trim2.W": HERE / "layernorm_sp.trim2.W.py",
}


def git_diff(a: pathlib.Path, b: pathlib.Path) -> tuple[bytes, bytes]:
    raw = subprocess.run(
        ["git", "diff", "--no-index", "-U3", str(a), str(b)],
        capture_output=True,
        check=False,
    ).stdout
    lines = raw.split(b"\n")
    out = []
    for i, line in enumerate(lines):
        if i < 4 and line.startswith(b"diff --git "):
            line = b"diff --git a/" + REL.encode() + b" b/" + REL.encode()
        elif i < 5 and line.startswith(b"--- a/"):
            line = b"--- a/" + REL.encode()
        elif i < 6 and line.startswith(b"+++ b/"):
            line = b"+++ b/" + REL.encode()
        out.append(line)
    return raw, b"\n".join(out)


def main() -> None:
    for name, (a, b) in {
        "trim.diff": ("V7", "trim2"),
        "trimW.diff": ("W5", "trim2.W"),
    }.items():
        _, norm = git_diff(FILES[a], FILES[b])
        (HERE / name).write_bytes(norm)
        print(f"wrote {name}: {a} -> {b}, {len(norm)} B")
    print()
    print(f"{'pair':28s} {'raw paths':>10s} {'normalized':>11s}")
    for a, b in [
        ("base", "V7"),
        ("base", "trim(b68)"),
        ("base", "trim2"),
        ("base", "N1"),
        ("base", "W5"),
        ("base", "trim2.W"),
        ("V7", "trim(b68)"),
        ("V7", "trim2"),
        ("W5", "trim2.W"),
    ]:
        raw, norm = git_diff(FILES[a], FILES[b])
        print(f"{a + ' -> ' + b:28s} {len(raw):10d} {len(norm):11d}")


if __name__ == "__main__":
    main()
