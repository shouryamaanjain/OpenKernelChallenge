#!/usr/bin/env python3
"""Apply a trim script's TRIMS tolerantly: entries whose old text is not found exactly once are skipped and listed.
    salvage_trims.py TRIM_SCRIPT TREE"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("t", sys.argv[1]); m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
tree = sys.argv[2].rstrip("/")
saved, skipped = 0, []
for i, (rel, old, new) in enumerate(m.TRIMS):
    p = f"{tree}/{rel}"; t = open(p).read()
    if t.count(new) == 1 and old not in t:
        continue
    if t.count(old) != 1:
        skipped.append((i, rel, old[:60].replace("\n", " "))); continue
    open(p, "w").write(t.replace(old, new)); saved += len(old.encode()) - len(new.encode())
print(f"entries {len(m.TRIMS)}, saved {saved} B, skipped {len(skipped)}")
for s in skipped: print("  skipped", s)
