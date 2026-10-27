"""v180 = v179 with the attention moved to muse_attention_decode v190 (= v181 + softmax e4m3 packing + opaque transpose
offsets; the attention session's H200 A/B: verify16 / 32 full -2.5 / -3%, sliding -1.5 / -2.3% vs v181), merged as v172
merged v181 (dev/build_v190b.py: build_v167.py's merge + LAYER_PDL patches, attn8g3 consumers-only wait, flag bit 21),
then v178's two attention patches re-applied (attn8q consumers-only PDL wait; flag bit 25 = launch without the PDL
attribute for the launch-completion edge).  python build_v180.py [base] [out] [tag] [sibling]"""
import re, subprocess, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v179.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v180.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v180"
SIB = sys.argv[4] if len(sys.argv) > 4 else "/home/ubuntu/okc-work/muse_attention_decode/sub_v190.py"
subprocess.run([sys.executable, D + "dev/build_v190b.py", SRC, OUT, TAG, SIB], check=True)
s = open(OUT).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


if "cfg.numAttrs = (pt_prefetch & 33554432) ? 1 : 2;" not in s:
    rep("""  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;""", """  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = (pt_prefetch & 33554432) ? 1 : 2;   // layer: bit 25 = keep the launch-completion edge (no PDL attribute)""")
if "if (tid < 512) asm volatile(\"griddepcontrol.wait;\"" not in s:
    rep("""  cluster_arrive();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  if (tid < 512)   // the consumers load the query/key/value rows (the gatherer's copy groups hold only its own loads)""",
        """  cluster_arrive();
  // layer: only the consumers wait for the qkv GEMM; the gatherer reads the page table and cached keys / values below
  // the sequence length (inputs) and the block's new rows from shared memory after the consumers' staging
  if (tid < 512) asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  if (tid < 512)   // the consumers load the query/key/value rows (the gatherer's copy groups hold only its own loads)""")
assert "| lce, cfg[\"sm_scale\"]" in s, "kernel_fn attention call lost the lce flag"
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
