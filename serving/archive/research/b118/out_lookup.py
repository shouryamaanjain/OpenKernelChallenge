#!/usr/bin/env python3
"""b118 (main thread, Nov 19): request-local lookup chains on the model's OWN greedy outputs (fresh records).
For every output position p (anchor = token at p, known), longest suffix match (cap CAP) of the tokens up to and
including p among earlier positions inside the last WINDOW tokens (latest occurrence among the longest), and how
many of the next tokens the continuation of that occurrence predicts correctly (lead, up to HORIZON).
  python3 research/b118/out_lookup.py [records_dir ...]
"""
import glob, json, os, struct, sys
import numpy as np

CAP, WINDOW, HORIZON = 64, 16384, 32

def load(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        out = {}
        for k in ("prompt_ids", "output_ids"):
            s, t = hdr[k]["data_offsets"]
            f.seek(8 + n + s)
            out[k] = np.frombuffer(f.read(t - s), dtype=np.int32).astype(np.int64)
    return out

def best_match(seq, end, lo):
    """longest (<= CAP) suffix match ending at an earlier position i < end, i - m + 1 >= lo; latest among longest."""
    best_m, best_i = 0, -1
    tok = seq[end]
    cand = np.nonzero(seq[lo:end] == tok)[0] + lo
    for i in cand[::-1]:
        m = 1
        while m < CAP and i - m >= lo and seq[i - m] == seq[end - m]:
            m += 1
        if m > best_m:
            best_m, best_i = m, i
            if m == CAP:
                break
    return best_m, best_i

def main():
    dirs = sys.argv[1:] or ["/opt/dlami/nvme/okc/records/fresh1"]
    rows = []
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*", "*", "record.safetensors"))):
            r = load(p)
            seq = np.concatenate([r["prompt_ids"], r["output_ids"]])
            P = len(r["prompt_ids"])
            for a in range(P - 1, len(seq) - 1):          # anchor a: last known token; predict a+1...
                lo = max(0, a + 1 - WINDOW)
                m, i = best_match(seq, a, lo)
                lead = 0
                if m >= 3:
                    while lead < HORIZON and a + 1 + lead < len(seq) and i + 1 + lead <= a and seq[i + 1 + lead] == seq[a + 1 + lead]:
                        lead += 1
                rows.append((os.path.relpath(p, d), a - P + 1, m, lead, len(seq) - 1 - a))
    R = np.array([(m, lead, rem) for _, _, m, lead, rem in rows])
    n = len(R)
    print(f"output positions {n} in {len(set(r[0] for r in rows))} turns; window {WINDOW}, cap {CAP}")
    print("match len bin | share | lead<=7 mean | P(lead>=7) | lead<=32 mean | P(lead>=16)")
    for lo_, hi_ in ((0, 2), (3, 4), (5, 7), (8, 11), (12, 15), (16, 23), (24, 31), (32, 63), (64, 64)):
        s = (R[:, 0] >= lo_) & (R[:, 0] <= hi_)
        if s.sum() == 0:
            continue
        l7 = np.minimum(R[s, 1], 7)
        print(f"  {lo_:2d}-{hi_:2d} | {100*s.mean():5.1f}% | {l7.mean():5.2f} | {100*(R[s,1]>=7).mean():5.1f}% | {R[s,1].mean():5.2f} | {100*(R[s,1]>=16).mean():5.1f}%")
    for thr in (3, 8, 16, 24, 32):
        s = R[:, 0] >= thr
        if s.sum():
            print(f"  n>={thr:2d}: share {100*s.mean():5.1f}%, lead<=7 mean {np.minimum(R[s,1],7).mean():.2f}, full7 {100*(R[s,1]>=7).mean():.1f}%, lead<=32 mean {R[s,1].mean():.2f}")
    # per turn
    by = {}
    for t, pos, m, lead, rem in rows:
        by.setdefault(t, []).append((pos, m, lead))
    for t, v in by.items():
        v = np.array(v)
        print(f"  {t}: n>=16 share {100*(v[:,1]>=16).mean():.1f}%, n>=8 {100*(v[:,1]>=8).mean():.1f}%, mean lead(n>=16) {v[v[:,1]>=16,2].mean() if (v[:,1]>=16).any() else 0:.1f}")
    return rows

if __name__ == "__main__":
    main()
