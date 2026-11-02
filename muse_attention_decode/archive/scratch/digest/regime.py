# digest a probe38 log: per shape real vs L2-hot pools (regime) + attn8y / attn8ys columns. usage: regime.py LOG
import re, sys
for line in open(sys.argv[1], errors="ignore"):
    m = re.match(r"\s*(decode|verify)\s+(\d+)\s+(sliding|full)\s+(.*)", line)
    if not m:
        continue
    vals = dict((k, float(v)) for k, v in re.findall(r"(\w+):\s+([\d.]+)", m.group(4)))
    r, p4 = vals.get("real"), vals.get("p4096")
    extra = ""
    if "y_real" in vals:
        extra = f" | attn8y real {vals['y_real']:.2f} ({vals['y_real'] - r:+.2f}) p4096 {vals['y_p4096']:.2f} ({vals['y_p4096'] - p4:+.2f})"
    if "ys_real" in vals:
        extra = f" | attn8ys real {vals['ys_real']:.2f} ({vals['ys_real'] - r:+.2f}) p4096 {vals['ys_p4096']:.2f} ({vals['ys_p4096'] - p4:+.2f})"
    gap = (r - p4) / r * 100 if r and p4 else 0
    print(f"{m.group(1)}{m.group(2):>3s} {m.group(3):8s} real {r:7.2f}  p4096 {p4:7.2f}  p60000 {vals.get('p60000', 0):7.2f}  p64 {vals.get('p64', 0):7.2f}"
          f"  memory share {gap:5.1f}%{extra}")
