"""v203 = v200 + muse_attention_decode v226f11 (ONEH: q_len 1 sliding windows at batch 1 on one KV head per CTA, two
clusters of 16; attn8g3 templated on FULL with G3FL_F = 11 tiles in flight for q_len 8 full attention at batch 1),
merged through build_v190.py (build_attn_sib2 / build_v190a accept v226's orow() gate rows), then:
  - _A_SORT_L1 = False restored (the knob lives in the block the merge replaces; ab39: the sort loses in-layer)
  - G3 stays off for sliding windows (ab34); the FULL instance gets its own knob _A_G3F (env MUSE_A_G3F, default 1)
  - the layer's attention dispatch learns ONEH (knob ONEH_B1, env MUSE_ONEH_B1, default 1; flag bit 22)
  - attn_run: bit 22 means ONEH at q_len 1, so p.ltrig (bits 20-22, the layer's o-proj trigger point) keeps only
    bits 20-21 there (bit 22 is attn8g's late trigger at q_len 8)
python build_v203.py base out tag [sibling]"""
import re, subprocess, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC, OUT, TAG = sys.argv[1:4]
SIB = sys.argv[4] if len(sys.argv) > 4 else D + "dev/attn_merge/sub_v226f11pq.py"
subprocess.run([sys.executable, D + "dev/build_v190.py", SRC, OUT, TAG, SIB], check=True)
s = open(OUT).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


assert "\n_A_SORT_L1 = " not in s
rep("_A_LTRIG8 = 0   # q_len 8 sliding (attn8g): trigger the o-proj after the PDL wait instead of at entry\n",
    "_A_LTRIG8 = 0   # q_len 8 sliding (attn8g): trigger the o-proj after the PDL wait instead of at entry\n"
    "_A_SORT_L1 = False   # q_len 1 full attention: page-bucket sorted gathers (attention v213; flag bit 23): ab39 -0.7% in-layer\n"
    "_A_G3F = int(os.environ.get(\"MUSE_A_G3F\", \"1\"))   # q_len 8 full attention, batch 1: attn8g3<FULL> (attention v226)\n")
rep("G3 = True              # one-head q_len 8 shapes on attn8g3 (three consumer warpgroups) for G3_BATCHES",
    "G3 = False   # one-head q_len 8 shapes on attn8g3 (three consumer warpgroups) for G3_BATCHES (sliding: ab34 off)")
rep("ONEH_B1 = True          # q_len 1 sliding windows, one request and head group: one KV head per CTA (two clusters of 16)",
    "ONEH_B1 = int(os.environ.get(\"MUSE_ONEH_B1\", \"1\"))   # q_len 1 sliding windows, one request: one KV head per CTA (two clusters of 16)")
# the G3 flag (the merges appended copies of the line): sliding on G3, full (head kernel shapes) on _A_G3F
g3 = "                         | (2097152 if (L == 8 and (window or headf) and G3 and B in G3_BATCHES) else 0)\n"
n = s.count(g3)
assert n >= 1, n
s = s.replace(g3 * n, "                         | (2097152 if (L == 8 and ((window and G3) or (headf and _A_G3F)) and B in G3_BATCHES) else 0)\n")
assert g3 not in s
# dispatch: ONEH for q_len 1 sliding windows at batch 1 (one head group)
rep("""    occ8, headf = 0, False
    if L == 8 and window and B in _A_SLIDE8_C and _A_SPLIT is None:""", """    occ8, headf, oneh = 0, False, False
    if L == 8 and window and B in _A_SLIDE8_C and _A_SPLIT is None:""")
rep("""    elif L == 1 and window and B in _A_SLIDE1_KC:
        Ka, Ca = _A_SLIDE1_KC[B]
""", """    elif L == 1 and window and B in _A_SLIDE1_KC:
        Ka, Ca = _A_SLIDE1_KC[B]
    elif L == 1 and window and ONEH_B1 and B == 1 and _A_SPLIT is None:
        Ka, Ca, oneh = 1, 16, True
""")
rep("""                         | (8388608 if (L == 1 and not window and _A_SORT_L1) else 0) | lce, cfg["sm_scale"] * cfg["qk_scale_factor"])""",
    """                         | (8388608 if (L == 1 and not window and _A_SORT_L1) else 0)
                         | (4194304 if oneh else 0) | lce, cfg["sm_scale"] * cfg["qk_scale_factor"])""")
rep("  p.ltrig = (pt_prefetch >> 20) & 7;\n",
    "  p.ltrig = (pt_prefetch >> 20) & (L == 1 ? 3 : 7);   // layer: bit 22 is ONEH at q_len 1, attn8g's late trigger at q_len 8\n")
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
