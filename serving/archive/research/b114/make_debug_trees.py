#!/usr/bin/env python3
"""b114 debug trees (never submitted), from snap-PL9q13:
  tree-poison : a part that skips the last layer's FFN returns NaN as that layer's output (if anything read those
                rows, answers / drafts would change), and rank 0 logs each part's rows and tail flag.
  tree-skipall: negative control, every part of a planned pass skips the last layer's FFN (prompt ends included):
                the pair must FAIL on answers.
    make_debug_trees.py"""
import shutil, subprocess, sys
S = "/home/ubuntu/okc-work/serving"
F = "python/sglang/srt/models/muse_spark.py"
for name in ("tree-poison", "tree-skipall"):
    dst = f"{S}/research/b114/{name}"
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(f"{S}/snap-PL9q13", dst, ignore=shutil.ignore_patterns("__pycache__"))
    p = f"{dst}/{F}"
    s = open(p).read()
    if name == "tree-poison":
        old = "            return stream, None\n        router_dtype = self._router_dtype\n"
        new = "            return torch.full_like(stream, float(\"nan\")), None\n        router_dtype = self._router_dtype\n"
        assert s.count(old) == 1; s = s.replace(old, new)
        old = "                rows = slice(start, start + shard.shape[0] * tp_size)\n"
        new = ("                if get_parallel().tp_group.rank_in_group == 0:\n"
               "                    logger.warning(\"b114: part %d rows [%d, %d) of %d tail %s\", part, start, end, num_tokens,\n"
               "                                   not skips or any(a < end and start < b for a, b in plan.tail_rows))\n"
               + old)
        assert s.count(old) == 1; s = s.replace(old, new)
    else:
        old = ("                    tail=not skips\n"
               "                    or any(a < end and start < b for a, b in plan.tail_rows),\n")
        new = "                    tail=not skips,\n"
        assert s.count(old) == 1; s = s.replace(old, new)
    open(p, "w").write(s)
    subprocess.run([sys.executable, "-c", f"import ast; ast.parse(open('{p}').read())"], check=True)
    print(name, "ok")
