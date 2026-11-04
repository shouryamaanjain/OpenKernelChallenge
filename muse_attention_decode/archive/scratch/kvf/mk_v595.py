# sub_v595.py = sub_v592.py + DRA for verify1 full (attn8g3 V1F, LR, 6-tile prologue): every CTA red.adds its in-CTA merged rows
# (x 2^m, the accumulators' fixed scale; rows' dim pairs in a CTA-rotated order to spread the L2 atomic load) straight into gpart,
# skipping the cluster push / rx / owner merge; one acq_rel ticket per head over Kp x C CTAs; the last CTA finalizes all 64 rows
# (gates read from the qkv rows, L2-resident) and re-zeroes the accumulators. Template flag DRA (default off: instances unchanged),
# host bit 57 (free on the batch-1 verify-full path), knob G3_DRA.
import sys
src = open(sys.argv[1]).read()


def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:100])
    src = src.replace(old, new)


rep("int PD3 = G3PD, int FL3 = 0, bool PGF = false>   // PGF: fast tiles with pages > 1;",
    "int PD3 = G3PD, int FL3 = 0, bool PGF = false, bool DRA = false>   // DRA: direct red.add merge (verify1 full); PGF: fast tiles with pages > 1;")

tail_anchor = "  if (!(tid < (PM3 ? 384 : 128))) cluster_wait();   // the pushing consumers waited before their pushes\n"
assert src.count(tail_anchor) == 1
i_tail = src.index(tail_anchor)
push_anchor = "      // push: row (token 2*cwp + hf, head g) -> CTA row % C (thread pairs trade halves: 16-byte stores)\n      cluster_wait();\n"
i_push = src.rindex(push_anchor, 0, i_tail)
assert i_tail - i_push < 3000, i_tail - i_push
dra_push = """      if constexpr (DRA) {   // direct red.add of the merged rows (x 2^m), dim pairs rotated per CTA
        const int rot = (int)((blockIdx.x + 3 * blockIdx.y) & 7);
        #pragma unroll
        for (int hf = 0; hf < 2; hf++) {
          const int row = (2 * cwp + hf) * 8 + g;
          float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
          const float sc = (m[hf] == -INFINITY) ? 0.f : ex2(m[hf]);
          #pragma unroll
          for (int u0 = 0; u0 < 8; u0++) {   // (k, j, e): accumulator blocks i0 = 4k + 2j, i0 + 1 hold dims d, d + 1 (the push's un-permutation)
            const int u = (u0 + rot) & 7, k = u >> 2, j = (u >> 1) & 1, e = u & 1, i0 = 4 * k + 2 * j;
            const int d = 32 * k + 16 * j + 8 * (t >> 1) + 4 * (t & 1) + 2 * e;
            red_add_v2(ga + d, o[4 * i0 + 2 * hf + e] * sc, o[4 * (i0 + 1) + 2 * hf + e] * sc);
          }
          if (t == 0) red_add_f32(ga + 64, o[32 + 2 * hf] * sc);
        }
        __threadfence();
      } else {
"""
src = src[:i_push] + dra_push + src[i_push:]
# close the else after the push loop: the push loop's last statement before the w == 0 block closes
old_end = """        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
    }
    }
  }
""" + tail_anchor
assert src.count(old_end) == 1, src.count(old_end)
dra_fin = """  if constexpr (DRA) {   // the head's last CTA of Kp x C finalizes all ROWS rows from the accumulators; re-zeroed for the next call
    __syncthreads();
    if (tid == 0) s_flag[0] = arrive_last(p.counter + (b * Hkvp + hkv) * C, Kp * C);
    __syncthreads();
    cluster_wait();
    if (s_flag[0] == 0) return;
    {
      const int row = tid >> 3, d8 = tid & 7;
      float* ga = p.gpart + ((size_t)(b * Hkvp + hkv) * ROWS + row) * PSTR;
      const uint4 graw = __ldg(reinterpret_cast<const uint4*>(p.qkv + (tok0 + (row >> 3)) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + (hkv * 8 + (row & 7)) * 64 + d8 * 8));
      const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
      const float lt = __ldcg(ga + 64);
      const float of[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (d8 == 0) ga[64] = 0.f;
      uint32_t gw[4] = {graw.x, graw.y, graw.z, graw.w};
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gw[e]));
        const __half2 hh = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * f.x)), rcp_approx(1.f + ex2(-1.4426950408889634f * f.y)));
        gw[e] = *reinterpret_cast<const uint32_t*>(&hh);
      }
      finalize_row8s(p, lt, of, vs, make_uint4(gw[0], gw[1], gw[2], gw[3]), tok0 + (row >> 3), hkv * 8 + (row & 7), d8, true);
    }
    return;
  }
"""
new_end = """        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
      }
    }
    }
  }
""" + dra_fin + tail_anchor
src = src.replace(old_end, new_end)
# host: bit 57 picks the DRA twin of the v1f LR + 6-tile-prologue instance
rep("attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 6, 0>))))",
    "(((pt_prefetch >> 57) & 1) ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 6, 0, false, true> : attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 6, 0>)))))")
rep("G3_V1F_FL = 0            # verify1 full", "G3_DRA = False           # verify1 full: direct red.add merge across the head's 60 CTAs (bit 57; template DRA)\nG3_V1F_FL = 0            # verify1 full")
rep("""                  | ((1 << 47) if (G3_W128 and headf and length == 8 and batch == 1) else 0)""",
    """                  | ((1 << 47) if (G3_W128 and headf and length == 8 and batch == 1) else 0)
                  | ((1 << 57) if (G3_DRA and headf and length == 8 and batch == 1) else 0)""")
rep('"muse_attn_v592"', '"muse_attn_v595"')
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2])
