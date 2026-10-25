  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    // ---- 3g. gatherer: K and V rows of both heads R_PD tiles ahead. A K slot is regathered once both
    // consumers (the pair on that tile) finished its Q.K^T, a V landing slot once the transposer is done with it.
    if (has_new) {
      #pragma unroll 1
      for (int tl = 0; tl < min(ntiles, R_PD); tl++) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = ftk + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {
            *reinterpret_cast<uint4*>(kring + (tl % R_ST) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[fc];
            *reinterpret_cast<uint4*>(vland + (tl % R_NVL) * KSTAGE + so[k]) = reinterpret_cast<const uint4*>(newkv + (pos - s) * 256)[8 + fc];
          }
        }
      }
    }
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      cp_wait<R_PD - 1>();
      fence_async_smem();
      named_bar(1, 128);
      if (wtid == 0) mbar_arrive(kfull0 + 8 * (it % R_ST));
      const int nx = it + R_PD;
      if (nx < ntiles) {
        if (nx >= R_ST) mbar_wait_cta(kempty0 + 8 * (nx % R_ST), ((nx - R_ST) / R_ST) & 1);
        if (nx >= R_NVL) mbar_wait_cta(vlfree0 + 8 * (nx % R_NVL), ((nx - R_NVL) / R_NVL) & 1);
      }
      issue_gather(nx, true);
      issue_idx(it + 2 * R_PD);
      cp_commit();
    }
    cp_wait<0>();
    asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\n" ::: "memory");
  } else if (wg == 1) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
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
      mbar_wait_cta(kfull0 + 8 * (it % R_ST), (it / R_ST) & 1);
      if (it >= R_NVT) mbar_wait_cta(vtempty0 + 8 * (it % R_NVT), ((it - R_NVT) / R_NVT) & 1);
      const uint32_t sV = vland_u + (it % R_NVL) * KSTAGE, sVt = vt_u + (it % R_NVT) * VTS;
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
      if (lane == 0) { mbar_arrive(vtfull0 + 8 * (it % R_NVT)); mbar_arrive(vlfree0 + 8 * (it % R_NVL)); }
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\n" ::: "memory");
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
    // ---- 3c. consumers: warpgroup 2 + k takes KV head hh = k & 1 of tiles pr, pr + 2, ... (pr = k >> 1); rows
    // 16*warp + g (+8): token 2*warp (+1), head g of the KV head's group. Per tile: softmax of S (P' =
    // 2^(S*cs - m + OFFSET) in e4m3, lazy rescale), then P.V of this tile and Q.K^T of the pair's next one as
    // one wgmma group (a Q.K^T past the last tile is a dummy whose result is ignored).
    const int k = __shfl_sync(0xffffffffu, wg - 2, 0), hh = k & 1, pr = k >> 1;
    const uint64_t dq = desc_sw64(smem_u32(Q8 + hh * KT_BYTES));
    float o[36];
    #pragma unroll
    for (int i = 0; i < 36; i++) o[i] = 0.f;
    float m[2] = {-INFINITY, -INFINITY};
    float sa[32];
    uint32_t pa[2][4];
    auto issue_qk = [&](int it) {
      if (it < ntiles) mbar_wait_cta(kfull0 + 8 * (it % R_ST), (it / R_ST) & 1);
      const uint64_t dk = desc_sw64(kring_u + (it % R_ST) * KSTAGE + hh * KT_BYTES);
      fence_f(sa);
      wg_fence();
      wgmma_ss_n64(sa, dq, dk, 0);
      wgmma_ss_n64(sa, dq + 2, dk + 2, 1);
    };
    issue_qk(pr);
    wg_commit();
    wg_wait0();
    if (pr < ntiles && lane == 0) mbar_arrive(kempty0 + 8 * (pr % R_ST));
    #pragma unroll 1
    for (int it = pr; it < ntiles; it += 2) {
      fence_f(sa);
      const int pos0 = p0 + ptile(it) * TILE;
      if ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) {
        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int e = 0; e < 4; e++) {
            const int kp = pos0 + 8 * i + 2 * t + (e & 1);
            const int j = 2 * warp + (e >> 1);
            const bool ok = kp >= p0 && kp < p1 && kp <= s + j && (p.window == 0 || kp > s + j - p.window);
            if (!ok) sa[4 * i + e] = -INFINITY;
          }
      }
      float alpha[2], nm[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mx0 = fmaxf(sa[2 * hf], sa[2 * hf + 1]), mx1 = fmaxf(sa[4 + 2 * hf], sa[4 + 2 * hf + 1]);
        #pragma unroll
        for (int i = 2; i < 8; i += 2) {
          mx0 = fmaxf(mx0, fmaxf(sa[4 * i + 2 * hf], sa[4 * i + 2 * hf + 1]));
          mx1 = fmaxf(mx1, fmaxf(sa[4 * i + 4 + 2 * hf], sa[4 * i + 4 + 2 * hf + 1]));
        }
        float mx = fmaxf(mx0, mx1);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float mn = fmaxf(m[hf], mx * cs);
        alpha[hf] = (mn == m[hf]) ? 1.f : ex2(m[hf] - mn);
        m[hf] = mn;
        nm[hf] = (mn == -INFINITY) ? 0.f : OFFSET - mn;
      }
      #pragma unroll
      for (int i = 0; i < 32; i++) sa[i] = ex2(fmaf(sa[i], cs, (i & 2) ? nm[1] : nm[0]));
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = sa + 16 * kk;
        pa[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]);
        pa[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);
        pa[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]);
        pa[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);
      }
      if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
        #pragma unroll
        for (int i = 0; i < 9; i++) {
          o[4 * i] *= alpha[0]; o[4 * i + 1] *= alpha[0];
          o[4 * i + 2] *= alpha[1]; o[4 * i + 3] *= alpha[1];
        }
      }
      mbar_wait_cta(vtfull0 + 8 * (it % R_NVT), (it / R_NVT) & 1);
      const uint64_t dv = desc_sw64(vt_u + (it % R_NVT) * VTS + hh * VT_BYTES);
      fence_u4(pa[0]); fence_u4(pa[1]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pa[0], dv);
      wgmma_n72(o, pa[1], dv + 2);
      issue_qk(it + 2);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_f(sa);
      fence_u4(pa[0]); fence_u4(pa[1]);
      if (lane == 0) {
        mbar_arrive(vtempty0 + 8 * (it % R_NVT));
        if (it + 2 < ntiles) mbar_arrive(kempty0 + 8 * ((it + 2) % R_ST));
      }
    }
    // ---- 4c. pair 1 hands its partial to pair 0 (same head) through the (now idle) K ring
    named_bar(10, RN - 256);
    float* stg = reinterpret_cast<float*>(kring) + hh * 38 * 128;   // [2 heads][38][128]
    if (pr == 1) {
      #pragma unroll
      for (int i = 0; i < 36; i++) stg[i * 128 + wtid] = o[i];
      stg[36 * 128 + wtid] = m[0];
      stg[37 * 128 + wtid] = m[1];
    }
    named_bar(10, RN - 256);
    if (pr == 0) {
      float w0[2], w1[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float m1 = stg[(36 + hf) * 128 + wtid];
        const float mm = fmaxf(m[hf], m1);
        w0[hf] = (m[hf] == -INFINITY) ? 0.f : ex2(m[hf] - mm);
        w1[hf] = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
        m[hf] = mm;
      }
      #pragma unroll
      for (int i = 0; i < 36; i++) o[i] = o[i] * w0[(i >> 1) & 1] + stg[i * 128 + wtid] * w1[(i >> 1) & 1];
      // push rows (token 2*warp + hf, head 8*hh + g) -> CTA row % C (pairs of threads trade halves: 16-byte stores)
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
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 80;\n" ::: "memory");
  }
  if (wg <= 1 || wg >= 4) cluster_wait();

