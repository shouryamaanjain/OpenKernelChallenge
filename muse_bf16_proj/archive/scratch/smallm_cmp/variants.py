# Configurations compared by cmp.py (and the H200 probe). Edit freely.
from rdl import p40r_code as C

# Their routes (MIT, measurement only) and knob variants of their own kernels (bisection of THEIR design).
# V18S template <FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS, OPT>:
#   OPT 1 escape load after W, 2 x just in time, 4 no order points, 8 full (non-compact) push slots
# SMTRACE / v18d / BUNDLE: <FMT, MT, RT, ST, RED, DIAG, NTMAX, CM, CN, CK, CWR, CWK, CKU, CS>
# b2q: <... CS, XM, TG, CP>, m16trace: <... CS, XM, TG>; cfg = (WR, WK, KU, S)
def _v18s(opt, ntmax, cfg, mt=1):
    wr, wk, ku, s = cfg
    return (1, mt, 1, 2 if ku % 2 == 0 else 1, 0, 0, ntmax, 0, 8192, 1024, wr, wk, ku, s, opt)


THEIRS = {
    ('o', 1): [dict(name='T_o1', fam='v18s', inst=_v18s(7, 1024, (4, 8, 2, 1)), fmt='old', cfg=(4, 8, 2, 1)),
               dict(name='T_o1_opt6', fam='v18s', inst=_v18s(6, 1024, (4, 8, 2, 1)), fmt='old', cfg=(4, 8, 2, 1)),
               dict(name='T_o1_opt3', fam='v18s', inst=_v18s(3, 1024, (4, 8, 2, 1)), fmt='old', cfg=(4, 8, 2, 1)),
               dict(name='T_o1_opt5', fam='v18s', inst=_v18s(5, 1024, (4, 8, 2, 1)), fmt='old', cfg=(4, 8, 2, 1)),
               dict(name='T_o1_opt0', fam='v18s', inst=_v18s(0, 1024, (4, 8, 2, 1)), fmt='old', cfg=(4, 8, 2, 1)),
               dict(name='T_o1_wr1', fam='v18s', inst=_v18s(7, 256, (1, 8, 2, 1)), fmt='old', cfg=(1, 8, 2, 1))],
    ('o', 8): [dict(name='T_o8', fam='v18s', inst=_v18s(6, 256, (1, 8, 2, 1)), fmt='old', cfg=(1, 8, 2, 1)),
               dict(name='T_o8_opt7', fam='v18s', inst=_v18s(7, 256, (1, 8, 2, 1)), fmt='old', cfg=(1, 8, 2, 1)),
               dict(name='T_o8_opt4', fam='v18s', inst=_v18s(4, 256, (1, 8, 2, 1)), fmt='old', cfg=(1, 8, 2, 1)),
               dict(name='T_o8_opt2', fam='v18s', inst=_v18s(2, 256, (1, 8, 2, 1)), fmt='old', cfg=(1, 8, 2, 1)),
               dict(name='T_o8_opt0', fam='v18s', inst=_v18s(0, 256, (1, 8, 2, 1)), fmt='old', cfg=(1, 8, 2, 1)),
               dict(name='T_o8_wr4', fam='v18s', inst=_v18s(6, 1024, (4, 8, 2, 1)), fmt='old', cfg=(4, 8, 2, 1)),
               dict(name='T_o8_dup', fam='v18s', inst=_v18s(6, 256, (1, 8, 2, 1)), fmt='old', cfg=(1, 8, 2, 1))],
    ('o', 16): [dict(name='T_o16', fam='m16t', inst=(1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), fmt='old', cfg=(2, 4, 4, 1)),
                dict(name='T_o16_dup', fam='m16t', inst=(1, 2, 1, 1, 0, 0, 256, 0, 8192, 1024, 2, 4, 4, 1, 7, 1), fmt='old', cfg=(2, 4, 4, 1)),
                dict(name='T_o16_wr1', fam='m16t', inst=(1, 2, 1, 1, 0, 0, 128, 0, 8192, 1024, 1, 4, 4, 1, 7, 1), fmt='old', cfg=(1, 4, 4, 1))],
    ('o', 32): [dict(name='T_o32', fam='olayer', inst=(32, 128, 8, 1, 1, 1))],
    ('unpooler', 1): [dict(name='T_u1', fam='smtrace', inst=(1, 1, 1, 2, 2, 0, 256, 1, 1024, 4096, 1, 8, 2, 4), fmt='old', cfg=(1, 8, 2, 4))],
    ('unpooler', 8): [dict(name='T_u8', fam='smtrace', inst=(1, 1, 1, 2, 2, 0, 512, 8, 1024, 4096, 1, 16, 2, 2), fmt='old', cfg=(1, 16, 2, 2))],
    ('qkv_gate', 1): [dict(name='T_q1', fam='v18d', inst=(1, 1, 1, 2, 2, 0, 256, 0, 2304, 8192, 1, 4, 8, 4), fmt='d9', cfg=(1, 4, 8, 4))],
    ('qkv_gate', 8): [dict(name='T_q8', fam='bundle', inst=(1, 1, 1, 2, 5, 0, 256, 8, 2304, 8192, 1, 4, 8, 4), fmt='dec5', cfg=(1, 4, 8, 4))],
    ('qkv_gate', 16): [dict(name='T_q16', fam='b2q', inst=(1, 2, 1, 1, 5, 0, 128, 0, 2304, 8192, 1, 4, 8, 4, 7, 1, 0), fmt='d9', cfg=(1, 4, 8, 4)),
                       dict(name='T_q16_dup', fam='b2q', inst=(1, 2, 1, 1, 5, 0, 128, 0, 2304, 8192, 1, 4, 8, 4, 7, 1, 0), fmt='d9', cfg=(1, 4, 8, 4))],
}

# our current (v52) candidates for these shapes
OURS_CUR = {
    ('qkv_gate', 1): [("sk18", 4), ("sk16", 8, 2, 4, 16), ("rd", 1, 1, 16, 1, 37), ("rd", 1, 1, 4, 4, 37)],
    ('qkv_gate', 8): [("sk16", 8, 2, 4, 16), ("rd", 1, 1, 16, 1, 37), ("rd", 1, 1, 4, 4, 37)],
    ('qkv_gate', 16): [("mk", 16, 4, 3, 4), ("mke", 16, 4, 3, 4), ("rd", 2, 2, 4, 4, 33)],
    ('o', 1): [("sk15", 128, 4), ("sk15", 128, 3), ("rd", 1, 1, 4, 1, 37), ("rd", 1, 2, 8, 1, 33), ("rd", 1, 1, 16, 1, 33)],
    ('o', 8): [("rd", 1, 1, 4, 1, 5), ("rd", 1, 1, 4, 1, 37), ("rd", 1, 2, 8, 1, 33), ("rd", 1, 1, 16, 1, 33)],
    ('o', 16): [("cublas",), ("rd", 2, 2, 4, 1, 49), ("wq", 16, 1, 1, 16, 8, 1, 4, 1), ("rd", 2, 2, 8, 1, 49)],
    ('o', 32): [("cublas",), ("wq", 32, 1, 1, 16, 8, 1, 4, 1)],
    ('unpooler', 1): [("sk15", 64, 4)],
    ('unpooler', 8): [("sk15", 64, 3), ("sk15", 64, 4)],
}

# rd variants: (name, (MT, ST, WK, CS, KUC, code)); KUC = KB / (CS WK) when the code has bit 5 (kuc=1)
RD_VARIANTS = {
    ('o', 1): [('rd_s1w4_occ', (1, 1, 4, 1, 4, C(occ=1))),                       # = cur (1,1,4,1,37)
               ('rd_s2w8_occ', (1, 2, 8, 1, 2, C(occ=1))),                       # 512 x 256, KU 2 all at t=0, 64 regs
               ('rd_s2w8_occ_noop', (1, 2, 8, 1, 2, C(occ=1, noop=1))),
               ('rd_s2w8_occ_noop_xj2', (1, 2, 8, 1, 2, C(occ=1, noop=1, xj=2))),
               ('rd_s2w8_occ_noop_late', (1, 2, 8, 1, 2, C(occ=1, noop=1, late=1))),
               ('rd_s2w8_ob5_noop', (1, 2, 8, 1, 2, C(ob=5, noop=1))),
               ('rd_wr4_s2w8', (1, 2, 8, 1, 2, C(occ=1, wr=4))),                 # theirs' geometry: 128 x 1024
               ('rd_wr4_s2w8_noop', (1, 2, 8, 1, 2, C(occ=1, wr=4, noop=1))),
               ('rd_wr4_s2w8_opt7', (1, 2, 8, 1, 2, C(occ=1, wr=4, noop=1, late=1, xj=2))),
               ('rd_wr2_s2w8_noop', (1, 2, 8, 1, 2, C(occ=1, wr=2, noop=1))),
               ('rd_s1w16_occ_noop', (1, 1, 16, 1, 1, C(occ=1, noop=1)))],
    ('o', 8): [('rd_s1w4_occ', (1, 1, 4, 1, 4, C(occ=1))),
               ('rd_s2w8_occ', (1, 2, 8, 1, 2, C(occ=1))),
               ('rd_s2w8_occ_noop', (1, 2, 8, 1, 2, C(occ=1, noop=1))),
               ('rd_s2w8_occ_noop_late', (1, 2, 8, 1, 2, C(occ=1, noop=1, late=1))),
               ('rd_s2w8_occ_noop_xj2', (1, 2, 8, 1, 2, C(occ=1, noop=1, xj=2))),
               ('rd_s2w8_ob5_noop', (1, 2, 8, 1, 2, C(ob=5, noop=1))),
               ('rd_wr4_s2w8_noop', (1, 2, 8, 1, 2, C(occ=1, wr=4, noop=1))),
               ('rd_wr2_s2w8_noop', (1, 2, 8, 1, 2, C(occ=1, wr=2, noop=1))),
               ('rd_s1w16_occ_noop', (1, 1, 16, 1, 1, C(occ=1, noop=1)))],
    ('o', 16): [('rd_wr2_ne_xj3_opd_neop', (2, 1, 4, 1, 4, C(wr=2, ne=1, xj=3, opd=1, neop=1))),   # = their step order
                ('rd_ne_xj3_opd_neop', (2, 1, 4, 1, 4, C(ne=1, xj=3, opd=1, neop=1))),
                ('rd_wr2_ne_xj3_opd', (2, 1, 4, 1, 4, C(wr=2, ne=1, xj=3, opd=1))),
                ('rd_wr2_ne_xj3', (2, 1, 4, 1, 4, C(wr=2, ne=1, xj=3))),
                ('rd_ne_xj3', (2, 1, 4, 1, 4, C(ne=1, xj=3))),
                ('rd_wr2_ne_xj3_noop', (2, 1, 4, 1, 4, C(wr=2, ne=1, xj=3, noop=1))),
                ('rd_ne_xj3_noop', (2, 1, 4, 1, 4, C(ne=1, xj=3, noop=1))),
                ('rd_ne_xj3_neop', (2, 1, 4, 1, 4, C(ne=1, xj=3, neop=1))),
                ('rd_cp2_s2w4', (2, 2, 4, 1, 4, C(cp=2))),                         # = cur (2,2,4,1,49)
                ('rd_s1w4_ne_xj2', (2, 1, 4, 1, 4, C(ne=1, xj=2))),                  # 512 x 128, ST 1 + next-early
                ('rd_s1w4_ne_xj1', (2, 1, 4, 1, 4, C(ne=1, xj=1))),
                ('rd_s1w4_ne_xj2_noop', (2, 1, 4, 1, 4, C(ne=1, xj=2, noop=1))),
                ('rd_s1w4_ne', (2, 1, 4, 1, 4, C(ne=1))),
                ('rd_s1w4_xj2', (2, 1, 4, 1, 4, C(xj=2))),
                ('rd_s1w4_xj2_noop', (2, 1, 4, 1, 4, C(xj=2, noop=1))),
                ('rd_s2w4_xj2', (2, 2, 4, 1, 4, C(xj=2))),
                ('rd_s2w4_xj2_ob4', (2, 2, 4, 1, 4, C(xj=2, ob=4))),
                ('rd_wr2_s2w4_xj2', (2, 2, 4, 1, 4, C(xj=2, wr=2))),
                ('rd_cp2_s2w8', (2, 2, 8, 1, 2, C(cp=2))),
                ('rd_wr2_s1w4_ne_xj1', (2, 1, 4, 1, 4, C(wr=2, ne=1, xj=1))),        # theirs: 256 x 256
                ('rd_wr2_s1w4_ne_xj2', (2, 1, 4, 1, 4, C(wr=2, ne=1, xj=2))),
                ('rd_s1w8_ne_xj2', (2, 1, 8, 1, 2, C(ne=1, xj=2))),
                ('rd_s2w8_noop_xj2', (2, 2, 8, 1, 2, C(noop=1, xj=2))),
                ('rd_s2w8_ob4_noop', (2, 2, 8, 1, 2, C(noop=1, ob=4)))],
    ('o', 32): [('rd_m4_s1w4_xj2', (4, 1, 4, 1, 4, C(xj=2))),
                ('rd_m4_s1w4_ne_xj2', (4, 1, 4, 1, 4, C(xj=2, ne=1))),
                ('rd_m4_s1w8_xj2', (4, 1, 8, 1, 2, C(xj=2))),
                ('rd_m4_s2w8_noop_xj2', (4, 2, 8, 1, 2, C(noop=1, xj=2))),
                ('rd_m4_s1w4_xj2_ob4', (4, 1, 4, 1, 4, C(xj=2, ob=4))),
                ('rd_m4_s2w8_kuc', (4, 2, 8, 1, 2, C())),
                ('rd_m4_s1w4_xj2_noop', (4, 1, 4, 1, 4, C(xj=2, noop=1))),
                ('rd_m4_s1w4_xj1_ob4', (4, 1, 4, 1, 4, C(xj=1, ob=4)))],
    ('unpooler', 1): [('rd_s2w8c4', (1, 2, 8, 4, 2, C())),                           # theirs' geometry: (64 x 4) x 256
                      ('rd_s2w8c4_occ', (1, 2, 8, 4, 2, C(occ=1))),
                      ('rd_s2w8c4_occ_noop', (1, 2, 8, 4, 2, C(occ=1, noop=1))),
                      ('rd_s2w8c4_occ_noop_own', (1, 2, 8, 4, 2, C(occ=1, noop=1, owner=1))),
                      ('rd_s2w16c2_noop', (1, 2, 16, 2, 2, C(noop=1))),
                      ('rd_s2w16c2_noop_own', (1, 2, 16, 2, 2, C(noop=1, owner=1))),
                      ('rd_s1w4c4_occ', (1, 1, 4, 4, 4, C(occ=1))),
                      ('rd_s2w16c1_noop', (1, 2, 16, 1, 4, C(noop=1))),
                      ('rd_s2w4c4_occ_noop', (1, 2, 4, 4, 4, C(occ=1, noop=1)))],
    ('unpooler', 8): [('rd_s2w16c2', (1, 2, 16, 2, 2, C())),                         # theirs' geometry: (64 x 2) x 512
                      ('rd_s2w16c2_own', (1, 2, 16, 2, 2, C(owner=1))),
                      ('rd_s2w16c2_noop', (1, 2, 16, 2, 2, C(noop=1))),
                      ('rd_s2w16c2_noop_own', (1, 2, 16, 2, 2, C(noop=1, owner=1))),
                      ('rd_s2w8c4_occ_noop', (1, 2, 8, 4, 2, C(occ=1, noop=1))),
                      ('rd_s2w8c4_occ_noop_own', (1, 2, 8, 4, 2, C(occ=1, noop=1, owner=1))),
                      ('rd_s2w16c1_noop', (1, 2, 16, 1, 4, C(noop=1)))],
    ('qkv_gate', 1): [('rd_s1w4c4_occ', (1, 1, 4, 4, 8, C(occ=1))),                  # = cur (1,1,4,4,37)
                      ('rd_s1w4c4_occ_own', (1, 1, 4, 4, 8, C(occ=1, owner=1))),
                      ('rd_s1w4c4_occ_ne', (1, 1, 4, 4, 8, C(occ=1, ne=1))),
                      ('rd_s2w4c4_ob6', (1, 2, 4, 4, 8, C(ob=6))),                   # theirs (v18d): ST 2, <= 80 regs
                      ('rd_s2w4c4_ob6_own', (1, 2, 4, 4, 8, C(ob=6, owner=1))),
                      ('rd_s2w4c4_ob6_xj2', (1, 2, 4, 4, 8, C(ob=6, xj=2))),
                      ('rd_s1w4c4_occ_noop', (1, 1, 4, 4, 8, C(occ=1, noop=1))),
                      ('rd_s2w4c4_ob6_noop', (1, 2, 4, 4, 8, C(ob=6, noop=1))),
                      ('rd_s1w16c1_occ', (1, 1, 16, 1, 8, C(occ=1))),
                      ('rd_s1w16c1_occ_noop', (1, 1, 16, 1, 8, C(occ=1, noop=1)))],
    ('qkv_gate', 8): [('rd_s1w4c4_occ', (1, 1, 4, 4, 8, C(occ=1))),                  # = cur
                      ('rd_s1w4c4_occ_own', (1, 1, 4, 4, 8, C(occ=1, owner=1))),
                      ('rd_s1w4c4_occ_ne', (1, 1, 4, 4, 8, C(occ=1, ne=1))),
                      ('rd_s2w4c4_ob6', (1, 2, 4, 4, 8, C(ob=6))),
                      ('rd_s2w4c4_ob6_own', (1, 2, 4, 4, 8, C(ob=6, owner=1))),
                      ('rd_s2w4c4_ob6_xj2', (1, 2, 4, 4, 8, C(ob=6, xj=2))),
                      ('rd_s1w4c4_occ_noop', (1, 1, 4, 4, 8, C(occ=1, noop=1))),
                      ('rd_s2w4c4_ob6_noop', (1, 2, 4, 4, 8, C(ob=6, noop=1))),
                      ('rd_s1w16c1_occ', (1, 1, 16, 1, 8, C(occ=1))),
                      ('rd_s1w16c1_occ_noop', (1, 1, 16, 1, 8, C(occ=1, noop=1)))],
    ('qkv_gate', 16): [('rd_s2w4c4', (2, 2, 4, 4, 8, C())),                          # = cur (2,2,4,4,33)
                       ('rd_s1w4c4_ob6_xj2_own', (2, 1, 4, 4, 8, C(xj=2, owner=1, ob=6))),   # theirs (b2q)
                       ('rd_s1w4c4_ob6_xj2', (2, 1, 4, 4, 8, C(xj=2, ob=6))),
                       ('rd_s1w4c4_ob6_xj1', (2, 1, 4, 4, 8, C(xj=1, ob=6))),
                       ('rd_s1w4c4_ob6', (2, 1, 4, 4, 8, C(ob=6))),
                       ('rd_s1w4c4_ob6_ne_xj2', (2, 1, 4, 4, 8, C(xj=2, ne=1, ob=6))),
                       ('rd_s1w4c4_ob5_ne_xj2', (2, 1, 4, 4, 8, C(xj=2, ne=1, ob=5))),
                       ('rd_s1w4c4_ob6_xj2_cp2', (2, 2, 4, 4, 8, C(xj=2, ob=6, cp=2))),
                       ('rd_s1w4c4_ob6_xj2_noop', (2, 1, 4, 4, 8, C(xj=2, ob=6, noop=1))),
                       ('rd_s2w4c4_ob5_xj2', (2, 2, 4, 4, 8, C(xj=2, ob=5))),
                       ('rd_s2w4c4_ob4_xj2', (2, 2, 4, 4, 8, C(xj=2, ob=4))),
                       ('rd_s1w8c2_ob3_xj2', (2, 1, 8, 2, 8, C(xj=2, ob=3))),
                       ('rd_s1w4c4_ob6_xj2_noop_own', (2, 1, 4, 4, 8, C(xj=2, ob=6, noop=1, owner=1)))],
}

# current-route anchors that are not rd (trimmed torch builds, anchors.py): (name, kind, args)
ANCHORS = {
    ('o', 1): [('cur_sk15_128_4', 'sk15', (128, 4)), ('cur_sk15_128_3', 'sk15', (128, 3))],
    ('unpooler', 1): [('cur_sk15_64_4', 'sk15', (64, 4))],
    ('unpooler', 8): [('cur_sk15_64_4', 'sk15', (64, 4)), ('cur_sk15_64_3', 'sk15', (64, 3))],
    ('qkv_gate', 16): [('cur_mke_16_4_3_4', 'mke', (16, 4, 3, 4))],
}

# what the H200 probe runs (names from THEIRS / RD_VARIANTS; rd anchors of current routes are rd_* entries marked *)
PROBE = {
    ('o', 1): (['T_o1', 'T_o1_opt6', 'T_o1_wr1', 'T_o1_opt5', 'T_o1_opt3'],
               ['rd_s1w4_occ', 'rd_s2w8_occ', 'rd_s2w8_occ_noop', 'rd_s2w8_occ_noop_late', 'rd_s2w8_occ_noop_xj2',
                'rd_wr4_s2w8_noop', 'rd_wr4_s2w8_opt7', 'rd_wr2_s2w8_noop', 'rd_s1w16_occ_noop']),
    ('o', 8): (['T_o8', 'T_o8_dup', 'T_o8_opt7', 'T_o8_opt4', 'T_o8_opt2', 'T_o8_wr4'],
               ['rd_s1w4_occ', 'rd_s2w8_occ', 'rd_s2w8_occ_noop', 'rd_s2w8_occ_noop_late', 'rd_s2w8_occ_noop_xj2',
                'rd_wr4_s2w8_noop', 'rd_wr2_s2w8_noop', 'rd_s1w16_occ_noop']),
    ('o', 16): (['T_o16'],
                ['rd_cp2_s2w4', 'rd_cp2_s2w8', 'rd_s1w4_xj2', 'rd_s1w4_xj2_noop', 'rd_s1w4_ne_xj2', 'rd_s1w4_ne_xj2_noop',
                 'rd_s1w4_ne_xj1', 'rd_s1w4_ne', 'rd_wr2_s1w4_ne_xj1', 'rd_wr2_s1w4_ne_xj2']),
    ('o', 32): (['T_o32'],
                ['rd_m4_s1w4_xj2', 'rd_m4_s1w4_xj2_ob4', 'rd_m4_s1w4_xj2_noop', 'rd_m4_s1w4_xj1_ob4', 'rd_m4_s1w4_ne_xj2',
                 'rd_m4_s2w8_kuc']),
    ('unpooler', 1): (['T_u1'],
                      ['rd_s2w16c2_noop', 'rd_s2w16c2_noop_own', 'rd_s2w8c4_occ_noop', 'rd_s2w8c4_occ_noop_own', 'rd_s2w8c4',
                       'rd_s2w16c1_noop']),
    ('unpooler', 8): (['T_u8'],
                      ['rd_s2w16c2_noop', 'rd_s2w16c2_noop_own', 'rd_s2w16c2', 'rd_s2w16c2_own', 'rd_s2w8c4_occ_noop',
                       'rd_s2w8c4_occ_noop_own', 'rd_s2w16c1_noop']),
    ('qkv_gate', 1): (['T_q1'],
                      ['rd_s1w4c4_occ', 'rd_s1w16c1_occ', 'rd_s1w16c1_occ_noop', 'rd_s1w4c4_occ_noop', 'rd_s1w4c4_occ_own',
                       'rd_s1w4c4_occ_ne', 'rd_s2w4c4_ob6', 'rd_s2w4c4_ob6_noop', 'rd_s2w4c4_ob6_own', 'rd_s2w4c4_ob6_xj2']),
    ('qkv_gate', 8): (['T_q8'],
                      ['rd_s1w4c4_occ', 'rd_s1w16c1_occ', 'rd_s1w16c1_occ_noop', 'rd_s1w4c4_occ_noop', 'rd_s1w4c4_occ_own',
                       'rd_s1w4c4_occ_ne', 'rd_s2w4c4_ob6', 'rd_s2w4c4_ob6_noop', 'rd_s2w4c4_ob6_own', 'rd_s2w4c4_ob6_xj2']),
    ('qkv_gate', 16): (['T_q16', 'T_q16_dup'],
                       ['rd_s2w4c4', 'rd_s1w4c4_ob6_xj2', 'rd_s1w4c4_ob6_xj2_noop', 'rd_s1w4c4_ob6_xj2_own',
                        'rd_s1w4c4_ob6_ne_xj2', 'rd_s1w4c4_ob5_ne_xj2', 'rd_s1w4c4_ob6_xj1', 'rd_s1w4c4_ob6',
                        'rd_s1w8c2_ob3_xj2', 'rd_s1w4c4_ob6_xj2_noop_own']),
}
