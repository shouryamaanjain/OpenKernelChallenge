"""sub_v54 = sub_v53 with the muse_moe_w4a16 v30 -> v45 changes merged into the moe kernel (base v30, theirs v45, ours
v53): constants by cp.async and the tokens' hidden states prefetched to L2 while warp 0 builds the schedule, packing
release on the helper warp, combine polls z rows without the W2-count hint, two expert groups for phases without W units
(when rr = 0). Our early first copy (S.early, also with W units) is kept."""
import re
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v53.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v54.py"
s = open(SRC).read()
m = re.search(r'\nMOE_SRC = r"""(.*?)"""\n', s, re.S)
s = s[:m.start(1)] + open("/home/ubuntu/okc-work/muse_decode_layer/dev/merge/merged4.cu").read() + s[m.end(1):]
s = s.replace('"muse_layer_v53"', '"muse_layer_v54"').replace('"muse_layer_v53_attn"', '"muse_layer_v54_attn"').replace('"muse_layer_v53_moe"', '"muse_layer_v54_moe"')
s = s.replace("_NOZERO = [None]\n", "_NOZERO = [None]\n_MOERR = int(os.environ.get(\"MUSE_MOERR\", \"1\"))\n", 1)
n = s.count('st["mxp"], st["mip"], st["mgrid"], 1,')
assert n == 2, n
s = s.replace('st["mxp"], st["mip"], st["mgrid"], 1,', 'st["mxp"], st["mip"], st["mgrid"], _MOERR,')
open(OUT, "w").write(s)
print("ok")
