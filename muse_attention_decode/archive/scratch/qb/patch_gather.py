# attn8qb gatherer: per-segment phases (segment constants in registers on the gather path)
import sys
p = sys.argv[1]
s = open(p).read()
k0 = s.index("__global__ void __maxnreg__(96) attn8qb_kernel(Params p, int chunk) {")
k1 = s.index("// ---------------------------------------------------------------- q_len 8, one KV head per CTA", k0)
body = s[k0:k1]
old = """    #pragma unroll 1
    for (int tl = QPD; tl < ntiles; tl++) {
      if (tl >= QS) mbar_wait_cta(empty0 + 8 * ((tl - QS) % QS), ((tl - QS) / QS) & 1);
      if (tl >= QD) mbar_wait_cta(full0 + 8 * ((tl - QD) % QS), ((tl - QD) / QS) & 1);
      mbar_wait_cta(idxb0 + 8 * (tl % (2 * QS)), (tl / (2 * QS)) & 1);
      const bool fast = fast_tile(tl);
      issue_gather(tl, true);
      cp_commit();"""
assert body.count(old) == 1
new = """    #pragma unroll 1
    for (int sg = 0; sg < sseg[0]; sg++) {
    const int gfirst = sg ? sseg[1] : 0, glast = sg ? sseg[2] : sseg[1];
    const int gs_ = sseg[9 + sg], gp1 = pend_of(sg), gposb = (sseg[5 + sg] - gfirst) * TILE, glim = min(gs_, maxpos);
    #pragma unroll 1
    for (int tl = max(gfirst, QPD); tl < glast; tl++) {
      if (tl >= QS) mbar_wait_cta(empty0 + 8 * ((tl - QS) % QS), ((tl - QS) / QS) & 1);
      if (tl >= QD) mbar_wait_cta(full0 + 8 * ((tl - QD) % QS), ((tl - QD) / QS) & 1);
      mbar_wait_cta(idxb0 + 8 * (tl % (2 * QS)), (tl / (2 * QS)) & 1);
      const int gbase0 = gposb + tl * TILE;
      const bool fast = p.page_shift == 0 && gbase0 + TILE <= glim && gbase0 + TILE <= gp1;
      if (fast) {
        const uint32_t kst = ring_u + (tl % QS) * QSLOT, vst = kst + 2 * KT_BYTES;
        const int4 ra = *reinterpret_cast<const int4*>(idxr + (tl % (2 * QS)) * TILE + 4 * gbase);
        const uint32_t r[4] = {(uint32_t)ra.x, (uint32_t)ra.y, (uint32_t)ra.z, (uint32_t)ra.w};
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so(k), kb_t + off);
          cp_async16f(vst + so(k), vb_t + off);
        }
      } else {
        issue_gather(tl, true);
      }
      cp_commit();"""
body = body.replace(old, new)
old2 = """      if (tl + QIDX - QPD < ntiles) {
        issue_idx(tl + QIDX - QPD);
        cp_commit();
        cp_async_arrive(idxb0 + 8 * ((tl + QIDX - QPD) % (2 * QS)));
      }
    }
    cp_wait<0>();
    named_bar(14, NTQ);"""
assert body.count(old2) == 1
body = body.replace(old2, """      if (tl + QIDX - QPD < ntiles) {
        issue_idx(tl + QIDX - QPD);
        cp_commit();
        cp_async_arrive(idxb0 + 8 * ((tl + QIDX - QPD) % (2 * QS)));
      }
    }
    }
    cp_wait<0>();
    named_bar(14, NTQ);""")
s = s[:k0] + body + s[k1:]
open(p, "w").write(s)
print("patched", p)
