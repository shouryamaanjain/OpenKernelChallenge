# Build <dst> = mk_sub_mx(<src: probe_v142tl.py>) with the tl4 "BQ alt" job replaced by an "MX alt" job: next to the
# qkv m=1 / 8 pick, its MX twin (pick | code bit 58) or, when the tuner picked an MX twin, its base.
#   python3 scratch/runs31/mk_probe_mx.py scratch/runs31/probe_v142tl.py scratch/runs31/probe_v143mxtl.py muse_proj_v143mxtl
import subprocess, sys
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
subprocess.run([sys.executable, 'scratch/runs31/mk_sub_mx.py', SRC, DST, MOD], check=True)
src = open(DST).read()
old = '''        if layer == "qkv_gate" and m in (1, 8):   # + one VE-based BQ candidate (132 CTAs) next to the pick
            alt = [c for c in CANDS.get((layer, m), []) if c[0] == "rd" and len(c) > 5 and (c[5] >> 24) & 1 and not (c[5] >> 37) & 1
                   and c != st["choice"].get((layer, m))]
            if alt:
                jobs.append((layer, m, alt[0], "BQ alt"))'''
new = '''        if layer == "qkv_gate" and m in (1, 8):   # + the pick's MX twin (or, if the pick is MX, its base)
            pk_ = st["choice"].get((layer, m))
            cl_ = CANDS.get((layer, m), [])
            if pk_ is not None and pk_[0] == "rd" and len(pk_) > 5:
                tw_ = pk_[:5] + (pk_[5] ^ (1 << 58),)
                if tw_ not in cl_:
                    tw_ = next((c for c in cl_ if c[0] == "rd" and len(c) > 5 and (c[5] >> 58) & 1), None)
                if tw_ is not None:
                    jobs.append((layer, m, tw_, "MX base" if (pk_[5] >> 58) & 1 else "MX alt"))'''
assert src.count(old) == 1, src.count(old)
src = src.replace(old, new)
open(DST, 'w').write(src)
print(DST, len(src.encode()), 'bytes')
