# Generate the RDX instantiation lists of rd_run (src/rd.cu) from variants.py: RD_SMALLM = submission shortlist,
# RD_KUC_MORE = every tested variant. Run in the container (variants.py imports torch via rdl.py).
import sys
sys.path.insert(0, '.')
from variants import RD_VARIANTS
SHORT = {
    ('o', 1): ['rd_s2w8_occ_noop', 'rd_s2w8_occ_noop_late', 'rd_wr4_s2w8_noop', 'rd_wr4_s2w8_opt7'],
    ('o', 16): ['rd_s1w4_ne_xj2', 'rd_s1w4_xj2_noop', 'rd_s1w4_xj2'],
    ('o', 32): ['rd_m4_s1w4_xj1_ob4', 'rd_m4_s1w4_xj2', 'rd_m4_s1w4_xj2_ob4'],
    ('unpooler', 1): ['rd_s2w16c2_noop', 'rd_s2w16c2_noop_own'],
    ('unpooler', 8): ['rd_s2w16c2_own'],
    ('qkv_gate', 1): ['rd_s1w16c1_occ_noop', 'rd_s2w4c4_ob6', 'rd_s1w4c4_occ_ne'],
    ('qkv_gate', 16): ['rd_s1w4c4_ob6_xj2', 'rd_s1w4c4_ob6_xj2_noop', 'rd_s1w8c2_ob3_xj2', 'rd_s1w4c4_ob6_xj1'],
}
short, allv = [], []
for k, vs in RD_VARIANTS.items():
    for name, inst in vs:
        if inst not in allv:
            allv.append(inst)
        if name in SHORT.get(k, []) and inst not in short:
            short.append(inst)
more = [i for i in allv if i not in short]
def fmt(lst):
    out, line = [], '  '
    for mt, st, wk, cs, kuc, code in sorted(lst):
        e = f'RDX({mt}, {st}, {wk}, {cs}, {kuc}, {code}) '
        if len(line) + len(e) > 118:
            out.append(line.rstrip()); line = '  '
        line += e
    out.append(line.rstrip())
    return '\n'.join(out)
print('#ifdef RD_SMALLM   // submission candidates (scratch/smallm_cmp): codes with the smallm options, see rd::code_*')
print(fmt(short))
print('#endif')
print('#ifdef RD_KUC_MORE   // every other configuration tested by scratch/smallm_cmp/cmp.py and probe40')
print(fmt(more))
print('#endif')
print(len(short), len(more), file=sys.stderr)
