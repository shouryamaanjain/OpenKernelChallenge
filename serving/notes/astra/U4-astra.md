Moved suffix lookup onto the GPU and removed the host index and per-step readback. Lookup remains default off. It searches the last 16,384 request-local tokens, requires a 3-token match, caps matches at 16, and chooses the latest equal-length match. The walk bonus remains 1.0. [Search kernel](/home/ubuntu/okc-work/serving/wt-astra-dp/python/sglang/kernels/ops/speculative/dflash.py:298)

**One graph boundary changes the proposal.** The search runs inside the draft graph before the walk. Accepted IDs and lengths become available after the target graph returns, so one GPU kernel writes the accepted drafts and bonus on the forward stream before publishing the new lengths. Prefill seeds cached prompt IDs, and padded graph rows produce an empty chain. [Draft graph hook](/home/ubuntu/okc-work/serving/wt-astra-dp/python/sglang/srt/speculative/dflash_worker_v2.py:732) · [Acceptance](/home/ubuntu/okc-work/serving/wt-astra-dp/python/sglang/srt/speculative/dflash_worker_v2.py:2974) · [History write](/home/ubuntu/okc-work/serving/wt-astra-dp/python/sglang/srt/speculative/dflash_worker_v2.py:2998)

**Size:** 410,880 diff bytes total, **+11,059 over PL9q12** and **+6,982 over U2**, within the 7 KB lookup target. The [incremental patch](/home/ubuntu/okc-work/serving/wt-astra-dp/ASTRA_NOTES/lookup.diff) reproduced all five changed source files byte for byte.

**CPU verification:** 11 tests passed. NumPy execution of the kernel bodies also passed 3,348 suffix and 837 masked-commit comparisons. The U2 walk tests are unchanged. U4 CUDA compilation and replay, TP agreement, greedy output identity, and end-to-end throughput remain unverified. [Implementation and test notes](/home/ubuntu/okc-work/serving/wt-astra-dp/ASTRA_NOTES/LOOKUP.md)

Full GPU test command from the worktree root:

```bash
PYTHONPATH="$PWD/python" python3 -m pytest -q ASTRA_NOTES/test_lookup.py ASTRA_NOTES/test_dp_walk.py
```
exit 0
08:52:31
