  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    // ---- 3g. gatherer: K and V rows of both heads P_PD tiles ahead. A K slot is regathered once both
    // consumers' Q.K^T of its tile finished, a V landing slot once the transposer is done with it.
    if (has_new) {
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, P_PD); tl++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(kring + (tl % P_ST) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(vland + (tl % P_NVL) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<P_PD - 1>();
      fence_async_smem();
      named_bar(1, 128);
      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % P_ST));
      const int nx = it + P_PD;
      if (nx < ntiles) {
        if (nx >= P_ST) mbar_wait_cta(kempty0 + 8 * (nx % P_ST), ((nx - P_ST) / P_ST) & 1);
        if (nx >= P_NVL) mbar_wait_cta(vlfree0 + 8 * (nx % P_NVL), ((nx - P_NVL) / P_NVL) & 1);
      }
      issue_gather(nx, true);
      issue_idx(it + 2 * P_PD);
      cp_commit();
    }
    cp_wait<0>();
    asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\n" ::: "memory");
  } else if (wg == 1) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\n" ::: "memory");
    // ---- 3t. transposer: landed V tiles of both heads -> V^T (64 dim rows x 64 keys, K-major, 64B swizzle)
    // with ldmatrix.trans + prmt + stmatrix; keys inside each 16-key group in the S accumulator's order
    // ([0,1,8,9,2,3,10,11,...]) so P needs no shuffles. Warp w: units 2w, 2w+1 of each head.
    uint32_t ldo[2], sto[2];
    #pragma unroll
    for (int ui = 0; ui < 2; ui++) {
      const int u = 2 * warp + ui, kb = 16 * (u & 3), cd = 2 * (u >> 2);
      const int sr = kb + (lane & 7) + 8 * ((lane >> 3) & 1), sc = cd + (lane >> 4);
      ldo[ui] = sr * 64 + ((sc ^ ((sr >> 1) & 3)) << 4);
      const int n = 16 * (cd + ((lane >> 3) >> 1)) + 8 * ((lane >> 3) & 1) + (lane & 7), dc = kb >> 4;
      sto[ui] = n * 64 + ((dc ^ ((n >> 1) & 3)) << 4);
    }
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      mbar_wait_cta(kfull0 + 8 * (it % P_ST), (it / P_ST) & 1);
      if (it >= P_NVT) mbar_wait_cta(vtempty0 + 8 * (it % P_NVT), ((it - P_NVT) / P_NVT) & 1);
      const uint32_t sV = vland_u + (it % P_NVL) * KSTAGE, sVt = vt_u + (it % P_NVT) * VTS;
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
      if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % P_NVT)); mbar_arrive(vlfree0 + 8 * (it % P_NVL)); }
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\n" ::: "memory");
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 192;\n" ::: "memory");
    // ---- 3c. consumers: warpgroup 2 + hh takes KV head hh of every tile. Rows 16*warp + g (+8): token
    // 2*warp (+1), head g of the KV head's group. Software pipeline: Q.K^T of tile it + 1 and P.V of tile
    // it - 1 run during the softmax of tile it (one wait after it; a wait_group 1 there makes ptxas
    // serialize the wgmmas). S and P are double-buffered (two-tile loop trips, ntiles is even).
    // O^T rows 64..71 (V^T ones rows) give the row sums in o[32..35].
    const int hh = __shfl_sync(0xffffffffu, wg - 2, 0);
    const uint64_t dq = desc_sw64(smem_u32(Q8 + hh * KT_BYTES));
    float o[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) o[i] = 0.f;
    float m[2] = {-INFINITY, -INFINITY};
    float sA[32], sB[32];
    uint32_t pA[2][4], pB[2][4];
    auto issue_qk = [&](float (&sd)[32], int it) {
      const uint64_t dk = desc_sw64(kring_u + (it % P_ST) * KSTAGE + hh * KT_BYTES);
      fence_f(sd);
      wg_fence();
      wgmma_ss_n64(sd, dq, dk, 0);
      wgmma_ss_n64(sd, dq + 2, dk + 2, 1);
    };
    // Reference max per row half (m, cs-scaled log2 units): P' = 2^(S*cs - m + OFFSET) stays within e4m3 while no
    // score exceeds m + TAU. The exps of a tile start right away with the current m; the tile max, computed
    // alongside, only checks it (a tile with a larger score raises m, rescales O and recomputes its P).
    constexpr float TAU = 0.75f;
    auto exp_pack = [&](const float (&sc)[32], uint32_t (&pa)[2][4]) {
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
    // one tile: S(it) in sc (complete); Q.K^T(it + 1) -> sn is issued here; P.V(it - 1) may be in flight
    auto step = [&](float (&sc)[32], float (&sn)[32], uint32_t (&pa)[2][4], int it) {
      if (it + 1 < ntiles) mbar_wait_cta(kfull0 + 8 * ((it + 1) % P_ST), ((it + 1) / P_ST) & 1);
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
      exp_pack(sc, pa);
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
      if (__any_sync(0xffffffffu, mx[0] > m[0] + TAU || mx[1] > m[1] + TAU)) {
        wg_wait0();   // P.V(it - 1) done before O is rescaled
        fence_f(o);
        float alpha[2];
        #pragma unroll
        for (int hf = 0; hf < 2; hf++) {
          const float mn = fmaxf(m[hf], mx[hf]);
          alpha[hf] = (mn == m[hf]) ? 1.f : ex2(m[hf] - mn);
          m[hf] = mn;
        }
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
        exp_pack(sc, pa);
      }
      mbar_wait_cta(vtfull0 + 8 * (it % P_NVT), (it / P_NVT) & 1);
      const uint64_t dv = desc_sw64(vt_u + (it % P_NVT) * VTS + hh * VT_BYTES);
      fence_u4(pa[0]); fence_u4(pa[1]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pa[0], dv);
      wgmma_n72(o, pa[1], dv + 2);
      wg_commit();
      // after the P.V issue (which needs this tile's P), so ptxas cannot hoist the wait above the softmax
      wg_wait1();   // P.V(it - 1) and Q.K^T(it + 1) done; P.V(it) runs during the next softmax
      fence_f(sn);
      if (lane == 0) {
        if (it >= 1) mbar_arrive(vtempty0 + 8 * ((it - 1) % P_NVT));
        if (it + 1 < ntiles) mbar_arrive(kempty0 + 8 * ((it + 1) % P_ST));
      }
    };
    if (ntiles > 0) mbar_wait_cta(kfull0, 0);
    issue_qk(sA, 0);
    wg_commit();
    wg_wait0();
    fence_f(sA);
    if (ntiles > 0 && lane == 0) mbar_arrive(kempty0);
    #pragma unroll 1
    for (int it = 0; it < ntiles; it += 2) {
      step(sA, sB, pA, it);
      step(sB, sA, pB, it + 1);
    }
    wg_wait0();
    fence_f(o);
    fence_u4(pA[0]); fence_u4(pA[1]); fence_u4(pB[0]); fence_u4(pB[1]);
    // ---- 4c. push rows (token 2*warp + hf, head 8*hh + g) -> CTA row % C (pairs of threads trade halves: 16-byte stores)
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);
    #pragma unroll
    for (int hf = 0; hf < 2; hf++) {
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
      if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 128;\n" ::: "memory");
  }
  if (wg <= 1) cluster_wait();

