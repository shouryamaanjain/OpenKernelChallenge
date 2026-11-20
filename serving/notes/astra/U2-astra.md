Implemented the expected-accepted-length walk for greedy DFlash2 CUDA requests. It uses temperature 1, takes one kernel launch per block, and emits one-hot `q_rows`. Set `SGLANG_OPT_DFLASH_DP_WALK=0` before graph capture to replay the original kernel.

The shipping diff grew by **4,077 bytes**: 3,348 in the walk kernel, 682 in the model caller, and 47 in the environment registry. The combined patch is **403,898 bytes**, or 3,898 over the 400,000-byte cap. The [implementation notes and caller audit](/home/ubuntu/okc-work/serving/wt-astra-dp/ASTRA_NOTES/DP_WALK.md) and [reference test](/home/ubuntu/okc-work/serving/wt-astra-dp/ASTRA_NOTES/test_dp_walk.py) are outside the shipping diff.

LiLiCorr also calls this kernel, so DFlash2 selects the new policy at its own call site. Sampled rows use the original walk. I found no host-side argmax recomputation or proposal digest. Greedy verification compares the proposed prefix with the target tokens and commits the target’s bonus at the boundary.

Both CPU tests passed, including exhaustive comparison of all 81 paths on each of 24 random lattices. GPU compilation, bitwise equality, and TP agreement remain unverified. Run the 18 GPU cases and both CPU tests from the worktree root with:

```bash
PYTHONPATH="$PWD/python" python3 -m pytest -q ASTRA_NOTES/test_dp_walk.py
```

**My replay estimate is about 15% of seven-slot paths changing and +1% accepted drafts per block.** Two synthetic settings changed 14.4% and 21.5% of paths, but changed the first pick in only 3.1% and 4.7% of blocks. That leaves my expected gain below the +3% integration gate.
exit 0
07:55:46
