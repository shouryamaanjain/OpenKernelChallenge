"""Move the layer's MoE kernel onto a newer muse_moe_w4a16 version without rebuilding the whole chain:
build_v173.s adapter is applied to the OLD sibling source (the one the layer is on) and to the NEW one, the difference
of the two outputs (MoE section only) is patched onto the current layer file, and module tags are renamed.
usage: python rebase_moe.py OLD_SIB.py NEW_SIB.py LAYER.py OUT.py TAG"""
import os, re, subprocess, sys, tempfile

D = "/home/ubuntu/okc-work/muse_decode_layer/"
OLD, NEW, LAYER, OUT, TAG = sys.argv[1:6]
tmp = tempfile.mkdtemp(dir="/tmp/claude-1000/-home-ubuntu-okc-work-muse-decode-layer/ce622b0b-82ee-4189-b2d6-55bc8657f342/scratchpad")
a, b = os.path.join(tmp, "a.py"), os.path.join(tmp, "b.py")
for sib, out in ((OLD, a), (NEW, b)):
    subprocess.run([sys.executable, D + "dev/build_v173b.py", D + "sub_v170b.py", out, "v173", sib], check=True,
                   stdout=subprocess.DEVNULL)
diff = subprocess.run(["diff", "-u", a, b], capture_output=True, text=True).stdout
open(os.path.join(tmp, "moe.patch"), "w").write(diff)
print("patch lines:", len(diff.splitlines()))
subprocess.run(["cp", LAYER, OUT], check=True)
r = subprocess.run(["patch", "--no-backup-if-mismatch", OUT, os.path.join(tmp, "moe.patch")], capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-1000:])
if r.returncode != 0:
    sys.exit("patch failed: resolve by hand (rejects next to " + OUT + ")")
s = open(OUT).read()
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT)
