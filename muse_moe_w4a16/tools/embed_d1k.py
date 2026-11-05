"""Re-embed the current dev/d1k.py D1K source into a hybrid submission (one that already carries a D1K block: the
_D1K_CUDA / _D1K_CPP strings and _D1K_FLAGS), optionally with new D1K flags.
usage: python tools/embed_d1k.py in.py out.py [-DFLAG,-DFLAG2]"""
import re, sys

sys.path.insert(0, "dev")
import d1k  # noqa: E402

src = open(sys.argv[1]).read()
flags = [f for f in (sys.argv[3].split(",") if len(sys.argv) > 3 else []) if f]


def swap(name, body):
    global src
    a = src.index(f'\n{name} = r"""') + 1
    b = src.index('"""', a + len(name) + 6) + 3
    src = src[:a] + f'{name} = r"""' + body + '"""' + src[b:]


swap("_D1K_CUDA", d1k.D1K_HDR + d1k.D1K_CUDA)
swap("_D1K_CPP", d1k.D1K_CPP)
n = len(re.findall(r"\n_D1K_FLAGS = \[.*?\]\n", src))
assert n == 1, n
src = re.sub(r"\n_D1K_FLAGS = \[.*?\]\n", "\n_D1K_FLAGS = " + repr(flags) + "\n", src)
compile(src, sys.argv[2], "exec")
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2], "flags", flags)
