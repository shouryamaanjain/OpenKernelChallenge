# v40 = v39 with the H200 winners: top cuBLASLt configs per m=128/256 shape (probe25) and top rd configs per m<=32 shape
# (probe26, incl. the d9 decode layout) replacing the H100-found "lt"/"rd" candidates. Usage: make_v40.py [rd]
import re, sys, ast
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
runs = '/tmp/claude-1000/-home-ubuntu-okc-work-muse-bf16-proj/ef5f949b-25fd-4acd-af37-1d748425c415/scratchpad/runs/'
s = open(root + 'src/sub39_tmpl.py').read()
s = s.replace('load_inline("muse_proj_v39"', 'load_inline("muse_proj_v40"').replace('(v39).', '(v40).')

# rd: 12-argument launcher (RT, D9); candidates ("rd", MT, ST, WK, CS[, D9]); d9 units = code bits permuted
old_decl = ('void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, '
            'int64_t MT, int64_t ST, int64_t WK, int64_t CS);')
assert old_decl in s
s = s.replace(old_decl, old_decl.replace('int64_t CS);', 'int64_t CS, int64_t RT, int64_t D9);'))
old_run = ('        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}" + ("_s" if sliced else "")], x, out, esc, KB, base, '
           'ch[1], ch[2], ch[3], ch[4])')
assert old_run in s
s = s.replace(old_run, '        d9 = ch[5] if len(ch) > 5 else 0\n'
              '        ext.rd_run(st[f"{layer}_rdu_{ch[3]}_{ch[4]}" + ("_s" if sliced else "") + ("_d9" if d9 else "")], '
              'x, out, esc, KB, base, ch[1], ch[2], ch[3], ch[4], 1, d9)')
old_prep = ('                    if uk not in st:\n'
            '                        st[uk] = comp["units"][:Sl].view(Sl, CS_, WK_, KU_, 1536).permute(3, 0, 1, 2, 4)'
            '.reshape(KU_, Sl * CS_ * WK_, 1536).contiguous()')
assert old_prep in s
s = s.replace(old_prep, old_prep + '\n'
              '                    if len(ch) > 5 and ch[5] and uk + "_d9" not in st:\n'
              '                        st[uk + "_d9"] = units_d9(st[uk])')
UNITS_D9 = '''def units_d9(units):
    """d9 code layout: in code byte j of a 32-bit word, offset(row g) bits 0-2, sign(row g + 8 of byte j - 1) bit 3,
    offset(row g + 8) bits 4-6, sign(row g) bit 7, so hg = (C & 0x87878787) + base4, hg8 = (rot4(C) & ..) + base4."""
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
    return u.view(shp)


'''
anchor = 'def plan_rd('
assert anchor in s
s = s.replace(anchor, UNITS_D9 + anchor, 1)

# rrb: router on uncompressed hi/lo units (one shot, no decode); candidates ("rrb", CS, WK)
s = s.replace('"lts_run", "rd_run", "rr_run"],', '"lts_run", "rd_run", "rr_run", "rrb_run"],')
i_ = s.index('CPP_SRC = ')
j_ = s.index('"""', s.index('"""', i_) + 3)
s = s[:j_] + 'void rrb_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK);\n' + s[j_:]
old_rr = '    if ch[0] == "rr":'
assert s.count(old_rr) == 1
s = s.replace(old_rr, '    if ch[0] == "rrb":\n'
              '        mt = 1 if m <= 8 else 2 if m <= 16 else 4\n'
              '        ext.rrb_run(st[f"router_rrbu_{ch[1]}_{ch[2]}"], x, out, mt, ch[1], ch[2])\n'
              '        return\n' + old_rr, 1)
old_prep = '            if ch[0] == "rr" and ("router", ch) not in st["plans"]:'
assert s.count(old_prep) == 1
s = s.replace(old_prep, '            if ch[0] == "rrb" and f"router_rrbu_{ch[1]}_{ch[2]}" not in st:\n'
              '                CS_, WK_ = ch[1], ch[2]\n'
              '                KU_ = 128 // CS_ // WK_\n'
              '                if "router_bunits" not in st:\n'
              '                    st["router_bunits"] = torch.stack([bf16_units(hi), bf16_units(lo)], dim=2).reshape(16, 256, 2048).to(dev)\n'
              '                st[f"router_rrbu_{CS_}_{WK_}"] = st["router_bunits"].view(16, CS_, WK_, 2 * KU_, 2048)'
              '.permute(3, 0, 1, 2, 4).reshape(2 * KU_, 16 * CS_ * WK_, 2048).contiguous()\n' + old_prep, 1)
BF16U = ('def bf16_units(wb):\n'
         '    """BF16 [N, K] -> [N / 16, K / 64, 2048] uint8: per unit, lane l\'s 16 A-fragment registers (64 B) in order."""\n'
         '    N, K = wb.shape\n'
         '    rr_ = torch.arange(N).repeat_interleave(K)\n'
         '    cc_ = torch.arange(K).repeat(N)\n'
         '    ln_, el_ = perm_lane_elem(rr_, cc_)\n'
         '    u = torch.zeros(N // 16, K // 64, 32, 32, dtype=torch.int16)\n'
         '    u[rr_ // 16, cc_ // 64, ln_, el_] = wb.contiguous().view(torch.int16).cpu().flatten()\n'
         '    return u.view(torch.uint8).view(N // 16, K // 64, 2048)\n\n\n')
s = s.replace(anchor, BF16U + anchor, 1)
for b_, lst_ in ((1, [(8, 8), (16, 4)]), (8, [(8, 8), (16, 4)]), (16, [(16, 4), (16, 8)]), (32, [(16, 4)])):
    key_ = f'    ("router", {b_}): ['
    assert key_ in s
    i2 = s.index(key_) + len(key_)
    s = s[:i2] + ", ".join(f'("rrb", {a}, {c})' for a, c in lst_) + ", " + s[i2:]

nodata = len(sys.argv) > 1 and sys.argv[1] == 'nodata'
out_name = sys.argv[2] if nodata and len(sys.argv) > 2 else 'src/sub40_tmpl.py'
lt = {}
for line in ([] if nodata else open(runs + 'probe25.txt')):
    m_ = re.match(r'P25 (\w+) m=(\d+): cuBLAS ([\d.]+) \| (.*)', line)
    if not m_: continue
    layer, m, rest = m_.group(1), int(m_.group(2)), m_.group(4)
    cands = []
    for part in rest.split(' | '):
        pm = re.match(r'([\d.]+) L(\d) (\[[^\]]*\]) e', part)
        if pm:
            cands.append((int(pm.group(2)), tuple(ast.literal_eval(pm.group(3))[:9])))
    lt[(layer, m)] = list(dict.fromkeys(cands))[:3]
rdc = {}
if len(sys.argv) > 1 and sys.argv[1] == 'rd':
    for line in open(runs + 'probe26.txt'):
        m_ = re.match(r'P26 (\w+) m=(\d+): cuBLAS ([\d.]+) \| (.*)', line)
        if not m_: continue
        layer, m, rest = m_.group(1), int(m_.group(2)), m_.group(4).split(' ; ')[0]
        cands = [ast.literal_eval(pm.group(1)) for pm in re.finditer(r'(\(\d+, \d+, \d+, \d+, \d\)) [\d.]+', rest)]
        rdc[(layer, m)] = cands[:2]
def replace_in_line(s, key, pattern, new_items):
    """only the CANDS line of this shape: drop its old candidates matching pattern, prepend new_items"""
    i = s.index(key)
    j = s.index("\n", i)
    line = re.sub(pattern, '', s[i:j])
    line = line[:len(key)] + new_items + ", " + line[len(key):]
    return s[:i] + line + s[j:]
for (layer, b), lst in lt.items():
    key = f'    ("{layer}", {b}): ['
    assert key in s, key
    s = replace_in_line(s, key, r'\("lt", \d, \([\d, ]+\)\), ', ", ".join(f'("lt", {L}, {c})' for L, c in lst))
for (layer, b), lst in rdc.items():
    key = f'    ("{layer}", {b}): ['
    assert key in s, key
    s = replace_in_line(s, key, r'\("rd", \d+, \d+, \d+, \d+(, \d)?\), ', ", ".join(f'("rd", {a}, {b2}, {c}, {d}, {e})' for a, b2, c, d, e in lst))
open(root + out_name, 'w').write(s)
print("lt", lt)
print("rd", rdc)
