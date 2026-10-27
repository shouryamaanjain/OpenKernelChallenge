import torch
KU, Gw, UB = 5, 7, 1536
u = torch.randint(0, 256, (KU, Gw, UB), dtype=torch.uint8)
rec = torch.randint(-2**31, 2**31 - 1, (Gw, 16), dtype=torch.int32)
rec_ = rec.contiguous().view(torch.uint8).view(Gw, 64)
s = torch.cat([torch.cat([u[0], rec_], dim=1).flatten(), u[1:].flatten()])
ub0 = UB + 64
ok = True
for gw in range(Gw):
    ok &= torch.equal(s[gw * ub0: gw * ub0 + UB], u[0, gw])
    ok &= torch.equal(s[gw * ub0 + UB: gw * ub0 + UB + 64].view(torch.int32), rec[gw])
    for n in range(1, KU):
        a = Gw * ub0 + (n - 1) * Gw * UB + gw * UB
        ok &= torch.equal(s[a:a + UB], u[n, gw])
print("rd VEI layout ok:", bool(ok), "size", s.numel(), "expected", Gw * ub0 + (KU - 1) * Gw * UB)
KBm, G, WB, NCT = 4, 6, 4 * 1536, 4
RECS = NCT * 40 * 4
so = torch.randint(0, 256, (KBm, G, WB), dtype=torch.uint8)
pl = torch.randint(-2**31, 2**31 - 1, (G * NCT, 40), dtype=torch.int32)
rec2 = pl.contiguous().view(torch.uint8).view(G, -1)
assert rec2.shape[1] == RECS
s2 = torch.cat([torch.cat([so[0], rec2], dim=1).flatten(), so[1:].flatten()])
ok = True
for c in range(G):
    ok &= torch.equal(s2[c * (WB + RECS): c * (WB + RECS) + WB], so[0, c])
    ok &= torch.equal(s2[c * (WB + RECS) + WB: (c + 1) * (WB + RECS)].view(torch.int32).view(NCT, 40), pl[c * NCT:(c + 1) * NCT])
    for j in range(1, KBm):
        a = G * (WB + RECS) + ((j - 1) * G + c) * WB
        ok &= torch.equal(s2[a:a + WB], so[j, c])
print("wq RI layout ok:", bool(ok))
