# b117 real-model A/B (/home/ubuntu/okc-work/serving/research/b117/ab-cand)

| turn | prompt tok | reply tok | ON vs fresh1 | ON steps | ON tok/step | ON s | OFF vs fresh1 | OFF steps | OFF tok/step | OFF s | ON vs OFF |
|---|---|---|---|---|---|---|---|---|---|---|---|
| t00204/004 | 18025 | 220 | differs at 167 | 39 | 5.641 | 380.6 | - | - | - | - | - |
| t00209/012 | 19124 | 220 | differs at 53 | 71 | 3.099 | 502.2 | - | - | - | - | - |
| t00222/009 | 20367 | 220 | differs at 58 | 35 | 6.286 | 361.4 | differs at 58 | 41 | 5.366 | 392.4 | identical |
| t00239/010 | 19193 | 220 | identical | 38 | 5.789 | 339.5 | - | - | - | - | - |

Pooled on 1 turns with both arms on the real rig: steps with lookup / steps baseline = 35 / 41 = 0.854
ON: 4 turns, 880 tokens in 183 verify steps = 4.81 tokens/step; identical to fresh1: 1/4
OFF: 1 turns, 220 tokens in 41 verify steps = 5.37 tokens/step; identical to fresh1: 0/1
