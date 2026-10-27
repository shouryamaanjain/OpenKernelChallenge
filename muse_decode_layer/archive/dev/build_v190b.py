"""v172 = v170 with muse_attention_decode v181 (v178pq + attn8g3: three consumer warpgroups for one-head q_len-8 shapes,
G3_BATCHES (1, 16)) merged as v167 merged v178pq (dev/build_v190a.py: build_attn_sib2 + restored knobs + LAYER_PDL
patches for attn_kernel), plus LAYER_PDL for attn8g3: only its consumers (tid < 384, which stage the qkv rows) wait for
the qkv GEMV; its gatherer warpgroup reads only the page table and cached keys / values below the sequence length (the
block's new rows come from shared memory after the consumers' staging), so it starts its gathers at once, as attn8g's.
python build_v172.py [base] [out] [tag] [sibling]"""
import subprocess, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v170.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v172.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v172"
SIB = sys.argv[4] if len(sys.argv) > 4 else "/home/ubuntu/okc-work/muse_attention_decode/sub_v181.py"
subprocess.run([sys.executable, D + "dev/build_v190a.py", SRC, OUT, TAG, SIB], check=True)
s = open(OUT).read()
old = '''  cluster_arrive();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  if (tid < 384) {   // the consumers load the prologue rows (the gatherer's copy groups hold only its own loads)
    const int u = tid;'''
new = '''  cluster_arrive();
  if (tid < 384) {   // the consumers load the prologue rows (the gatherer's copy groups hold only its own loads)
    // layer: only the consumers wait for the qkv GEMV; the gatherer reads the page table and the cached keys / values
    // below the sequence length (written before this call) and starts its gathers at once, as attn8g's gatherer
    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
    const int u = tid;'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
# the layer's attention call: v181's attn8g3 flag (bit 21; the layer's own flags use bits 20 and 22)
old2 = """                         | (32 if headf else 0)
"""
assert s.count(old2) == 1, s.count(old2)
s = s.replace(old2, """                         | (32 if headf else 0)
                         | (2097152 if (L == 8 and (window or headf) and G3 and B in G3_BATCHES) else 0)
""")
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
