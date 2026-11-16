"""mkitem.py ITEM: copy src_base to src_ITEM and apply that item's exact edits (each old string must occur once)."""
import shutil, sys, os, json
B = "/home/ubuntu/okc-work/serving/research/b74/sass/"
item = sys.argv[1]
edits = json.load(open(B + f"tools/edits_{item}.json"))
dst = B + f"src_{item}"
shutil.rmtree(dst, ignore_errors=True); shutil.copytree(B + "src_base", dst)
for e in edits:
    p = os.path.join(dst, e["file"]); s = open(p).read()
    n = s.count(e["old"])
    assert n == e.get("count", 1), (item, e["file"], n, e["old"][:80])
    s = s.replace(e["old"], e["new"]); open(p, "w").write(s)
print(item, "applied", len(edits), "edits")
