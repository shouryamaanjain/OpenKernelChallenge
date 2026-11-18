#!/usr/bin/env python3
"""PL9q12a only (b104): the audit's L7 wording, which trim_docs_C1 left ungrammatical (research/b90/AUDIT-PL9q12-final.md).
Comment only.
    trim_a_extra.py TREE"""
import sys

TRIMS = [
    ("python/sglang/srt/layers/muse_spark/muse_spark_expert_lending.py",
     "    # Touch every peer table: peer access to a mapping is set up at first use,\n"
     "    # otherwise the first loan from that rank.\n",
     "    # Touch every peer table: peer access to a mapping is set up at its first use,\n"
     "    # else at the first loan from that rank.\n"),
]


def main():
    tree = sys.argv[1].rstrip("/")
    saved = 0
    for rel, old, new in TRIMS:
        path = f"{tree}/{rel}"
        text = open(path).read()
        if text.count(new) == 1 and old not in text:
            continue
        assert text.count(old) == 1, (rel, old[:50], text.count(old))
        open(path, "w").write(text.replace(old, new))
        saved += len(old) - len(new)
    print(f"saved {saved} B")


if __name__ == "__main__":
    main()
