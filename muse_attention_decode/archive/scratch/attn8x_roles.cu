  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    // ---- 3g. gatherer: K and V rows of both heads X_PD tiles ahead. A K slot is regathered once both
    // softmax warpgroups' Q.K^T of its tile finished, a V landing slot once warpgroup 1 transposed it.
    if (has_new) {
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, X_PD); tl++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(kring + (tl % X_ST) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(vland + (tl % X_NVL) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<X_PD - 1>();
      fence_async_smem();
      named_bar(1, 128);
      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % X_ST));
      const int nx = it + X_PD;
      if (nx < ntiles) {
        if (nx >= X_ST) mbar_wait_cta(kempty0 + 8 * (nx % X_ST), ((nx - X_ST) / X_ST) & 1);
        if (nx >= X_NVL) mbar_wait_cta(vlfree0 + 8 * (nx % X_NVL), ((nx - X_NVL) / X_NVL) & 1);
      }
      issue_gather(nx, true);
      issue_idx(it + 2 * X_PD);
      cp_commit();
    }
    cp_wait<0>();
    asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\n" ::: "memory");
  } else if (wg == 1) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;\n" ::: "memory");
    // ---- 3v. V^T + P.V warpgroup: V tile it of both heads -> V^T (ldmatrix.trans + prmt + stmatrix, keys in the S
    // accumulator's order inside each 16-key group), then O += P(it) V(it) for both heads with A = P from shared
    // memory (stored by the softmax warpgroups). A tile whose reference max moved first rescales its rows of O.
    // Rows 16*warp + g (+8): token 2*warp (+1), head g of the KV head's group (same rows as the softmax warps).
    uint32_t ldo[2], sto[2];
    #pragma unroll
    for (int ui = 0; ui < 2; ui++) {
      const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      ldo[ui] = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      sto[ui] = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
    }
    const uint32_t xp_u = smem_u32(xp);
    float oa[36], ob[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) { oa[i] = 0.f; ob[i] = 0.f; }
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      mbar_wait_cta(kfull0 + 8 * (it % X_ST), (it / X_ST) & 1);   // V landing of tile it complete
      const uint32_t sV = vland_u + (it % X_NVL) * KSTAGE, sVt = vt_u + (it % X_NVT) * VTS;
      #pragma unroll
      for (int hh = 0; hh < 2; hh++)
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          uint32_t r0, r1, r2, r3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(sV + hh * KT_BYTES + ldo[ui]));
          const uint32_t e0 = __byte_perm(r0, r1, 0x6420), o0 = __byte_perm(r0, r1, 0x7531);
          const uint32_t e1 = __byte_perm(r2, r3, 0x6420), o1 = __byte_perm(r2, r3, 0x7531);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(sVt + hh * VT_BYTES + sto[ui]), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
        }
      fence_async_smem();   // V^T is read by wgmma (async proxy)
      __syncwarp();
      if (lane == 0) mbar_arrive(vlfree0 + 8 * (it % X_NVL));
      named_bar(3, 128);    // the whole V^T tile written
      const int slot = it % X_NX;
      mbar_wait_cta(xfull0 + 8 * slot, (it / X_NX) & 1);   // both heads' P (and rescale factors) stored
      const int fa = xfl[(slot * 2) * 4 + warp], fb = xfl[(slot * 2 + 1) * 4 + warp];
      if (fa | fb) {
        if (fa) {
          const float a0 = xal[(slot * 2) * 64 + 16 * warp + g], a1 = xal[(slot * 2) * 64 + 16 * warp + g + 8];
          #pragma unroll
          for (int i = 0; i < 9; i++) { oa[4 * i] *= a0; oa[4 * i + 1] *= a0; oa[4 * i + 2] *= a1; oa[4 * i + 3] *= a1; }
        }
        if (fb) {
          const float b0 = xal[(slot * 2 + 1) * 64 + 16 * warp + g], b1 = xal[(slot * 2 + 1) * 64 + 16 * warp + g + 8];
          #pragma unroll
          for (int i = 0; i < 9; i++) { ob[4 * i] *= b0; ob[4 * i + 1] *= b0; ob[4 * i + 2] *= b1; ob[4 * i + 3] *= b1; }
        }
      }
      const uint64_t dxa = desc_sw64(xp_u + slot * KSTAGE), dxb = desc_sw64(xp_u + slot * KSTAGE + KT_BYTES);
      const uint64_t dva = desc_sw64(sVt), dvb = desc_sw64(sVt + VT_BYTES);
      fence_f(oa);
      fence_f(ob);
      wg_fence();
      wgmma_ss_n72(oa, dxa, dva);
      wgmma_ss_n72(oa, dxa + 2, dva + 2);
      wgmma_ss_n72(ob, dxb, dvb);
      wgmma_ss_n72(ob, dxb + 2, dvb + 2);
      wg_commit();
      wg_wait0();
      fence_f(oa);
      fence_f(ob);
      if (lane == 0) mbar_arrive(xempty0 + 8 * slot);   // P slot and V^T slot free
    }
    // ---- 4v. push rows (token 2*warp + hf, head 8*hh + g) -> CTA row % C (pairs of threads trade halves: 16-byte
    // stores), with the softmax warpgroups' final reference max of each row
    named_bar(4, 384);
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);
    #pragma unroll
    for (int hh = 0; hh < 2; hh++)
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float* o = hh ? ob : oa;
        const float mrow = mfin[hh * 64 + 16 * warp + 8 * hf + g];
        const float lt = o[32 + 2 * hf];
        const float inv = lt > 0.f ? rcp_approx(lt) : 0.f;
        uint32_t x[4][2];
        #pragma unroll
        for (int mm = 0; mm < 4; mm++) {
          x[mm][0] = h2u(o[8 * mm + 2 * hf] * inv, o[8 * mm + 4 + 2 * hf] * inv);
          x[mm][1] = h2u(o[8 * mm + 1 + 2 * hf] * inv, o[8 * mm + 5 + 2 * hf] * inv);
        }
        const bool odd = t & 1;
        const int row = (2 * warp + hf) * 16 + hh * 8 + g;
        const int d = row % C, ri = row / C;
        const uint32_t dst = map_rank(rx_base + ((rank * nmine_max + ri) * PSTR_H1) * 4, d);
        const uint32_t bar = map_rank(rxbar, d);
        #pragma unroll
        for (int kq = 0; kq < 2; kq++) {
          const uint32_t g0 = odd ? x[2 * kq][0] : x[2 * kq + 1][0], g1 = odd ? x[2 * kq][1] : x[2 * kq + 1][1];
          const uint32_t y0 = __shfl_xor_sync(0xffffffffu, g0, 1), y1 = __shfl_xor_sync(0xffffffffu, g1, 1);
          const uint32_t k0 = odd ? x[2 * kq + 1][0] : x[2 * kq][0], k1 = odd ? x[2 * kq + 1][1] : x[2 * kq][1];
          const uint4 v = odd ? make_uint4(y0, y1, k0, k1) : make_uint4(k0, k1, y0, y1);
          st_async_v4u(dst + (16 * (2 * kq + (odd ? 1 : 0)) + 8 * (t >> 1)) * 2, v, bar);
        }
        if (t == 0) st_async_v2(dst + 32 * 4, mrow, lt, bar);
      }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 128;\n" ::: "memory");
  } else {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 120;\n" ::: "memory");
    // ---- 3s. softmax warpgroups: warpgroup 2 + hh takes KV head hh. Q.K^T of tile it + 1 runs during the softmax of
    // tile it (S double-buffered, two-tile loop trips, ntiles even). P' = 2^(S*cs - m + OFFSET) with a reference
    // max m per row: the exps start right away; the tile max, computed alongside, only checks m (a score above
    // m + TAU raises m and recomputes the tile; warpgroup 1 rescales O with the stored factors).
    const int hh = __shfl_sync(0xffffffffu, wg - 2, 0);
    const uint64_t dq = desc_sw64(smem_u32(Q8 + hh * KT_BYTES));
    const uint32_t xp_u = smem_u32(xp) + hh * KT_BYTES;
    uint32_t stp[2];   // stmatrix row address of this lane: rows 16*warp + (lane&7) (+8), 16-byte chunk 2*kk + (lane>>4)
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const int rr = 16 * warp + (lane & 7) + 8 * ((lane >> 3) & 1), cc = 2 * kk + (lane >> 4);
      stp[kk] = rr * 64 + ((cc ^ ((rr >> 1) & 3)) << 4);
    }
    constexpr float TAU = 0.75f;
    float m[2] = {-INFINITY, -INFINITY};
    float sA[32], sB[32];
    uint32_t pa[2][4];
    auto issue_qk = [&](float (&sd)[32], int it) {
      const uint64_t dk = desc_sw64(kring_u + (it % X_ST) * KSTAGE + hh * KT_BYTES);
      fence_f(sd);
      wg_fence();
      wgmma_ss_n64(sd, dq, dk, 0);
      wgmma_ss_n64(sd, dq + 2, dk + 2, 1);
    };
    auto exp_pack = [&](const float (&sc)[32]) {
      const float nm0 = (m[0] == -INFINITY) ? 0.f : OFFSET - m[0], nm1 = (m[1] == -INFINITY) ? 0.f : OFFSET - m[1];
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        float e[16];
        #pragma unroll
        for (int i = 0; i < 16; i++) e[i] = ex2(fmaf(sc[16 * kk + i], cs, (i & 2) ? nm1 : nm0));
        pa[kk][0] = pack4_e4m3(e[0], e[1], e[4], e[5]);
        pa[kk][1] = pack4_e4m3(e[2], e[3], e[6], e[7]);
        pa[kk][2] = pack4_e4m3(e[8], e[9], e[12], e[13]);
        pa[kk][3] = pack4_e4m3(e[10], e[11], e[14], e[15]);
      }
    };
    auto step = [&](float (&sc)[32], float (&sn)[32], int it) {
      if (it + 1 < ntiles) mbar_wait_cta(kfull0 + 8 * ((it + 1) % X_ST), ((it + 1) / X_ST) & 1);
      issue_qk(sn, it + 1);
      wg_commit();
      fence_f(sc);
      const int pos0 = p0 + ptile(it) * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const int kp = pos0 + 8 * i + 2 * t + (e & 1);
            const int j = 2 * warp + (e >> 1);
            const bool ok = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            if (!ok) sc[4 * i + e] = -INFINITY;
          }
      }
      exp_pack(sc);
      float mx[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float v[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) v[i] = fmaxf(sc[4 * i + 2 * hf], sc[4 * i + 2 * hf + 1]);
        #pragma unroll
        for (int w = 4; w >= 1; w >>= 1)
          #pragma unroll
          for (int i = 0; i < w; i++) v[i] = fmaxf(v[i], v[i + w]);
        float x = fmaxf(v[0], __shfl_xor_sync(0xffffffffu, v[0], 1));
        mx[hf] = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2)) * cs;
      }
      const bool resc = __any_sync(0xffffffffu, mx[0] > m[0] + TAU || mx[1] > m[1] + TAU);
      float alpha[2] = {1.f, 1.f};
      if (resc) {
        #pragma unroll
        for (int hf = 0; hf < 2; hf++) {
          const float mn = fmaxf(m[hf], mx[hf]);
          alpha[hf] = (mn == m[hf]) ? 1.f : ex2(m[hf] - mn);   // m = -inf, mn finite -> 0
          m[hf] = mn;
        }
        exp_pack(sc);
      }
      const int slot = it % X_NX;
      if (it >= X_NX) mbar_wait_cta(xempty0 + 8 * slot, ((it - X_NX) / X_NX) & 1);   // warpgroup 1 done with the slot
      const uint32_t xs = xp_u + slot * KSTAGE;
      #pragma unroll
      for (int kk = 0; kk < 2; kk++)
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n"
                     :: "r"(xs + stp[kk]), "r"(pa[kk][0]), "r"(pa[kk][1]), "r"(pa[kk][2]), "r"(pa[kk][3]) : "memory");
      if (resc && t == 0) {
        xal[(slot * 2 + hh) * 64 + 16 * warp + g] = alpha[0];
        xal[(slot * 2 + hh) * 64 + 16 * warp + g + 8] = alpha[1];
      }
      if (lane == 0) xfl[(slot * 2 + hh) * 4 + warp] = resc ? 1 : 0;
      fence_async_smem();   // P is read by wgmma (async proxy)
      __syncwarp();
      if (lane == 0) mbar_arrive(xfull0 + 8 * slot);
      wg_wait0();           // Q.K^T(it + 1) done (it had the whole softmax to run)
      fence_f(sn);
      if (it + 1 < ntiles && lane == 0) mbar_arrive(kempty0 + 8 * ((it + 1) % X_ST));
    };
    if (ntiles > 0) mbar_wait_cta(kfull0, 0);
    issue_qk(sA, 0);
    wg_commit();
    wg_wait0();
    fence_f(sA);
    if (ntiles > 0 && lane == 0) mbar_arrive(kempty0);
    #pragma unroll 1
    for (int it = 0; it < ntiles; it += 2) {
      step(sA, sB, it);
      step(sB, sA, it + 1);
    }
    if (t == 0) {
      mfin[hh * 64 + 16 * warp + g] = m[0];
      mfin[hh * 64 + 16 * warp + g + 8] = m[1];
    }
    named_bar(4, 384);
    asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\n" ::: "memory");
  }
  if (wg != 1) cluster_wait();

