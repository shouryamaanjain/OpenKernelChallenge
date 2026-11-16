"""Comment-aware C/C++ tokenizer for the hygiene audit.

  ctok.py comments FILE        print every comment as "line<TAB>text" (block comments: first line)
  ctok.py strip FILE [RENAME]  print the code tokens, one per line, comments removed;
                               RENAME is old=new, applied to identifier tokens only
"""

import re
import sys

TOKEN = re.compile(
    r"""
    (?P<lc>//[^\n]*)
  | (?P<bc>/\*.*?\*/)
  | (?P<str>"(?:\\.|[^"\\\n])*")
  | (?P<chr>'(?:\\.|[^'\\\n])*')
  | (?P<ws>\s+)
  | (?P<id>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<num>\.?[0-9](?:[eEpP][+-]|[A-Za-z0-9_.'])*)
  | (?P<op>.)
    """,
    re.S | re.X,
)


def tokens(src):
    line = 1
    for m in TOKEN.finditer(src):
        kind = m.lastgroup
        text = m.group()
        yield kind, text, line
        line += text.count("\n")


def main():
    mode, path = sys.argv[1], sys.argv[2]
    src = open(path, encoding="utf-8").read()
    if mode == "comments":
        for kind, text, line in tokens(src):
            if kind in ("lc", "bc"):
                print(f"{line}\t{text}")
    elif mode == "strip":
        old = new = None
        if len(sys.argv) > 3:
            old, new = sys.argv[3].split("=")
        for kind, text, line in tokens(src):
            if kind in ("lc", "bc", "ws"):
                continue
            if kind == "id" and text == old:
                text = new
            print(text)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
