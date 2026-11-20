---
name: okc-serving-power-cap
description: "OKC serving: prefill on H100/H200 is energy-bound under the 700 W cap; duty-cycle law for kernel speed; discounts for idle-filling ideas; energy floor of the first wave (Nov 17)"
metadata:
  type: project
---

Measured 2026-11-17 on the H100 (`research/b91/duty_power.py`; helper clock logs `research/b89/*.clocks.csv`): tensor-core work runs at the 700 W cap whenever the GPU is busy more than ~70% of the time. BF16 GEMM, 2.2 TFLOP: 3.24 ms at 100% duty (678 TFLOPS, SM clock 1,336 MHz, 689 W), 3.15 at 90%, 3.02 at 80%, 2.96 at 65%, 2.95 at 50% (745 TFLOPS, 1,830 MHz, 543 W). The cap acts on power averaged over a few hundred ms (77 ms bursts: weaker; 790 ms bursts: no effect of duty).

**Why it matters:** a timeline model with fixed kernel durations over-predicts every idea that fills idle GPU time: busy time stretches ~3.8% per +10% duty. Three-part pipelined passes: wave -6.6%, not -9.8%. The 32-user first wave has an energy floor of roughly 43 s (29 PFLOP per GPU at cuBLAS's 1.02 J/TFLOP, 690 W) against ~60 s modelled for PL5: at most 15-30% is left in the wave in total, shared between idle-filling and kernel efficiency.

**How to apply:** discount idle-filling gains by about a third; rank decode work (far below the cap, clock at maximum) above more prefill-kernel work; when benchmarking a prefill kernel alone, note the duty cycle (a solo back-to-back loop is at the cap; a kernel inside a server pass may not be). The judge's H200 has the same die and 700 W limit (not measured there).

Related: [[okc-serving-pipelined-sp]], [[okc-serving-score-elasticities]], [[okc-serving-sp-pipelining-facts]].
