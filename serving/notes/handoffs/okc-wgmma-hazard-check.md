---
name: okc-wgmma-hazard-check
description: "OKC serving: ptxas (CUDA <= 13.2, judge has nvcc 13.0) can miscompile register-input wgmma; how to check a kernel build (research/b93/hazard_full.py), result for all builds through PL9q3 (clean, Nov 17)"
metadata:
  type: reference
---

sglang PR #50799 (Nov 16 2026): ptxas through CUDA 13.2 can let code after a register-input (RS) wgmma overwrite its A registers while it is in flight (copy propagation across `wgmma.wait_group N`, N >= 1). Silent, timing-dependent wrong values. The judge image compiles with nvcc 13.0. Our expert kernel (`nvfp4_experts_ptx.cuh`) uses RS wgmma with `wait_group 1`; verify attention only `wait_group 0`.

**Check (CPU only, ~1 min):**
`docker exec -e CUOBJDUMP=/usr/local/cuda/bin/cuobjdump okc-serve python3 -I /work/serving/research/b93/hazard_full.py /work/serving/research/b93/pr50799/wgmma_rs_hazard.py $(find /root/.cache/sglang/jit/sm90a -name "*.so" -newermt "<date>" | grep -E "nvfp4_experts|verify_attention|expert_lending")`
Want: every function `complete=True, violations 0` and `TOTAL problems ... 0`. `hazard_full.py` wraps the PR's checker: resolves the kernel's two jump tables from `.nv.constant2` and makes `BRA.DIV` fall through (the PR's version stops as "incomplete" on our kernel). Controls: `research/b93/controls.py`.

**Result Nov 17:** all builds since Nov 15 in the judge image (V7 .. PL9q3, PL5p and V9 included): 0 violations.

**How to apply:** rerun on any new kernel build before it is submitted; a small source change can change ptxas's register allocation. Related: [[okc-serving-pipelined-sp]], [[okc-serving-local-env]].
