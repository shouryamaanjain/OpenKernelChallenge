# v316 = base + attn8g3 3-way consumer merge staged in f16: consumers 1, 2 store their normalized O (f16) + (m, l)
# (80 B per thread instead of 152 B of f32 O and m): half the shared-memory traffic of the merge (H200 probe18: ~0.37 us)
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index("__global__ void __launch_bounds__(512, 1) attn8g3_kernel"); z = s.index("def _module():")
k = s[a:z]
old = """    float* stg = reinterpret_cast<float*>(ring);   // [2][38][128]
    if (w > 0) {
      float* my = stg + (w - 1) * 38 * 128;
      #pragma unroll
      for (int i = 0; i < 36; i++) my[i * 128 + wtid] = o[i];
      my[36 * 128 + wtid] = m[0];
      my[37 * 128 + wtid] = m[1];
    }
    named_bar(7, 384);
    if (w == 0) {
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mk[3], wk[3];
        mk[0] = m[hf];
        #pragma unroll
        for (int k = 1; k < 3; k++) mk[k] = stg[((k - 1) * 38 + 36 + hf) * 128 + wtid];
        const float mm = fmaxf(fmaxf(mk[0], mk[1]), mk[2]);
        #pragma unroll
        for (int k = 0; k < 3; k++) wk[k] = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - mm);
        m[hf] = mm;
        #pragma unroll
        for (int i = 0; i < 9; i++)
          #pragma unroll
          for (int e = 0; e < 2; e++) {
            const int c = 4 * i + 2 * hf + e;
            float v = o[c] * wk[0];
            #pragma unroll
            for (int k = 1; k < 3; k++) v = fmaf(stg[((k - 1) * 38 + c) * 128 + wtid], wk[k], v);
            o[c] = v;
          }
      }"""
new = """    // consumers 1, 2: O normalized by its row sum (f16, |O/l| <= max |v|), plus (m, l) per row half: 16 + 4 words
    uint32_t* stg = reinterpret_cast<uint32_t*>(ring);   // [2][20][128]
    if (w > 0) {
      uint32_t* my = stg + (w - 1) * 20 * 128;
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float lt = o[32 + 2 * hf];
        const float inv = lt > 0.f ? rcp_approx(lt) : 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++) my[(8 * hf + i) * 128 + wtid] = h2u(o[4 * i + 2 * hf] * inv, o[4 * i + 2 * hf + 1] * inv);
        my[(16 + 2 * hf) * 128 + wtid] = __float_as_uint(m[hf]);
        my[(17 + 2 * hf) * 128 + wtid] = __float_as_uint(lt);
      }
    }
    named_bar(7, 384);
    if (w == 0) {
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float mk[3], lk[3], wk[3];
        mk[0] = m[hf];
        #pragma unroll
        for (int k = 1; k < 3; k++) {
          mk[k] = __uint_as_float(stg[((k - 1) * 20 + 16 + 2 * hf) * 128 + wtid]);
          lk[k] = __uint_as_float(stg[((k - 1) * 20 + 17 + 2 * hf) * 128 + wtid]);
        }
        const float mm = fmaxf(fmaxf(mk[0], mk[1]), mk[2]);
        #pragma unroll
        for (int k = 0; k < 3; k++) wk[k] = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - mm);
        m[hf] = mm;
        // own (unnormalized) partial x wk[0] + the others' normalized partials x (l_k wk[k]): sums in the common scale
        const float w1 = lk[1] * wk[1], w2 = lk[2] * wk[2];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
          const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&stg[(8 * hf + i) * 128 + wtid]));
          const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&stg[(20 + 8 * hf + i) * 128 + wtid]));
          o[4 * i + 2 * hf] = fmaf(f2.x, w2, fmaf(f1.x, w1, o[4 * i + 2 * hf] * wk[0]));
          o[4 * i + 2 * hf + 1] = fmaf(f2.y, w2, fmaf(f1.y, w1, o[4 * i + 2 * hf + 1] * wk[0]));
        }
        const float ls = o[32 + 2 * hf] * wk[0] + w1 + w2;
        o[32 + 2 * hf] = ls;
        o[33 + 2 * hf] = ls;
      }"""
assert k.count(old) == 1, k.count(old)
k = k.replace(old, new)
s = s[:a] + k + s[z:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
