"""Final submission assembly: release file + knobs -> attribution note + up-to-date module docstring + size / notice checks.
usage: python dev/finalize.py RELEASE.py OUT.py 'KNOB=V,...'"""
import subprocess, sys
REL, OUT, KNOBS = sys.argv[1:4]
subprocess.run([sys.executable, "dev/set_knobs.py", REL, OUT, KNOBS], check=True)
s = open(OUT).read()
tag = "# okc: problem=muse_decode_layer\n"
assert s.startswith(tag)
note = ("# Embeds Apache-2.0 code from alygg77/okc-muse-spark-kernels (commit 6cae49a; with portions Copyright vjeux,\n"
        "# github.com/vjeux/okc-2026, and code following Matsvei / kernarc 'matvey'): the T > 16 MoE kernel and the decode\n"
        "# attention; their license and attribution notices are retained verbatim at each embedded section.\n")
if "keell0renz" in s:
    note += ("# The T > 16 MoE kernel also carries patches following keell0renz/muse-open-kernel-challenge (Apache-2.0,\n"
             "# Copyright 2026 team keell0renz (Bohdan Agarkov)): 6-bit block scales, in-kernel final pass, cost model.\n")
if "K2_SK2_SRC" in s:
    note += ("# The 8 < T <= 32 sk2 GEMVs (12-bit lossless weights) are keell0renz's (Apache-2.0), built on vjeux/okc-2026,\n"
             "# alygg77/okc-muse-spark-kernels and chenwainuo/okc (Apache-2.0); notices retained at the embedded section.\n")
i = s.index('"""', len(tag))
j = s.index('"""', i + 3) + 3
doc = ('"""Muse Spark decoder layer (one decode / verify step, TP8 / EP8 shard). Dense projections: lossless 12-bit weight\n' +
       ('streams with mma.sync / wgmma GEMVs at T <= 32 (ours, our muse_bf16_proj session\'s rd kernels and keell0renz\'s sk2\n'
        'GEMVs at 8 < T <= 32),\n' if "K2_SK2_SRC" in s else
        'streams with mma.sync / wgmma GEMVs at T <= 32 (ours and our muse_bf16_proj session\'s rd / wq / mk kernels),\n') +
       'that session\'s dg / og / wqx kernels at T = 128, cuBLASLt above. MoE: ' +
       ('our muse_moe_w4a16 session\'s D1K at T = 1 and its\n' if ('D1K_SRC = r' in s and 'MOE8_SRC = ""' in s) else
        'our moe8 at T = 1, our muse_moe_w4a16 session\'s\n') +
       'kernel at T 2..16, alygg77\'s WGS kernel at T >= 17 (Apache-2.0). Attention: our muse_attention_decode session\'s\n'
       'kernels (verify, decode B = 1 sliding) and alygg77\'s decode attention (Apache-2.0) elsewhere. Fused PDL glue\n'
       'kernels (boundaries, routing, combine) in between."""')
s = s[:len(tag)] + note + s[len(tag):i] + doc + s[j:]
open(OUT, "w").write(s)
n = len(s.encode())
assert n < 1_000_000, n
assert s.count("Apache") >= 6 and "alygg77" in s and "vjeux" in s
compile(s, OUT, "exec")
print("final", OUT, n, "bytes; Apache mentions", s.count("Apache"))
