# turn a template into its global-d9 variant: compress_bf16 / compress_nat return d9 units (after the lossless check),
# rd's own units_d9 becomes a no-op, kernels build with -DD9_LAYOUT. Usage: d9global.py in_tmpl out_tmpl tag
import sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
src, dst, tag = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(root + src).read()
old = '    return dict(units=units, base=base, rows=rows, cols=cols, hb=ehb, lb=elb, N=N, K=K, S=S, KB=KB)'
assert s.count(old) == 1
s = s.replace(old, '    return dict(units=_d9(units), base=base, rows=rows, cols=cols, hb=ehb, lb=elb, N=N, K=K, S=S, KB=KB)')
old = '    return dict(units=units, base=base, rows=rows, cols=cols, hb=ehb, N=N, K=K, S=S, KB=KB)'
assert s.count(old) == 1
s = s.replace(old, '    return dict(units=_d9(units), base=base, rows=rows, cols=cols, hb=ehb, N=N, K=K, S=S, KB=KB)')
old = 'def units_d9(units):\n'
if s.count(old) == 1:
    s = s.replace(old, 'def units_d9(units):\n    return units   # global d9: every unit tensor is already in the d9 layout\n\n\ndef _units_d9_off(units):\n')
D9 = '''def _d9(units):
    """d9 code layout (all kernels build with -DD9_LAYOUT): in code byte j of a 32-bit word, offset(row g) bits 0-2,
    sign(row g + 8 of byte j - 1) bit 3, offset(row g + 8) bits 4-6, sign(row g) bit 7 (see HG2 in the kernels)."""
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
    return u.view(shp)


def compress_bf16('''
old = 'def compress_bf16('
assert s.count(old) == 1
s = s.replace(old, D9, 1)
old = '"-DMK_MORE", "-DRD_MORE"]'
assert s.count(old) == 1
s = s.replace(old, '"-DMK_MORE", "-DRD_MORE", "-DD9_LAYOUT"]')
s = s.replace('load_inline("muse_proj_v40"', f'load_inline("muse_proj_{tag}"').replace('load_inline("muse_proj_v39"', f'load_inline("muse_proj_{tag}"')
open(root + dst, 'w').write(s)
print('wrote', dst)
