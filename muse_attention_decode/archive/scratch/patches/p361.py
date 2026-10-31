# p361: attn8g4 = attn8g3 with FOUR consumer warpgroups (640 threads, setmaxnreg: gatherer 64 / consumers 104) for verify1 full.
import sys
src_path, dst_path, mod = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(src_path).read()
a = src.index('template <bool FULL, bool V1S = false, bool V1F = false>   // full attention / sliding windows compiled apart')
b = src.index('// ================================================================ lean verify1 sliding')
k = src[a:b]
def rep(old, new, cnt=1):
    global k
    n = k.count(old)
    assert n == cnt, (old, n)
    k = k.replace(old, new)
rep('__global__ void __launch_bounds__(512, 1) attn8g3_kernel(Params p, int chunk) {',
    '__global__ void __maxnreg__(96) attn8g4_kernel(Params p, int chunk) {')
rep('// [3][72][64] e4m3 V^T + ones rows, per consumer', '// [4][72][64] e4m3 V^T + ones rows, per consumer')
rep('int* idxr = reinterpret_cast<int*>(vtp + 3 * H_VT);', 'int* idxr = reinterpret_cast<int*>(vtp + 4 * H_VT);')
rep('const bool is_gather = warp_id >= 12;   // warpgroup 3', 'const bool is_gather = warp_id >= 16;   // warpgroup 4')
rep('  if (tid == 384) {', '  if (tid == 512) {')
rep('  if (tid < 384) {   // the consumers load the prologue rows', '  if (tid < 512) {   // the consumers load the prologue rows')
rep('for (int k = u; k < NQ * 8; k += 384)', 'for (int k = u; k < NQ * 8; k += 512)')
rep('for (int k = u; k < nmine * 8; k += 384) {', 'for (int k = u; k < nmine * 8; k += 512) {')
rep('for (int k = q * 512 + tid; k < nl; k += nparts * 512)', 'for (int k = q * 640 + tid; k < nl; k += nparts * 640)')
# gatherer shrinks before its first copy
rep('''  if (is_gather) {
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup''',
    '''  if (is_gather) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 64;\\n" ::: "memory");   // 128 x 64 + 512 x 104 = the 640 x 96 pool
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");   // barrier inits (thread 512) seen by the warpgroup''')
rep('named_bar(5, 384);', 'named_bar(5, 512);', 2)
rep('for (int k = tid; k < nmine * 32; k += 384) {', 'for (int k = tid; k < nmine * 32; k += 512) {')
rep('for (int k = tid; k < L * 32; k += 384) {', 'for (int k = tid; k < L * 32; k += 512) {')
rep('named_bar(1, 512);   // the q staging (in the V^T buffers) is consumed', 'named_bar(1, 640);   // the q staging (in the V^T buffers) is consumed')
rep('for (int k = tid; k < 3 * 32; k += 512)   // V^T rows 64..71', 'for (int k = tid; k < 4 * 32; k += 640)   // V^T rows 64..71')
# gatherer: re-grow after its loop only once every consumer grew (else a deadlock)
rep('''      if (tl + GIX - G3PD < ntiles) {
        issue_idx(tl + GIX - G3PD);
        cp_commit();
        cp_async_arrive(idxb0 + 8 * ((tl + GIX - G3PD) % (2 * GS3)));
      }
    }
    cp_wait<0>();
  } else {''', '''      if (tl + GIX - G3PD < ntiles) {
        issue_idx(tl + GIX - G3PD);
        cp_commit();
        cp_async_arrive(idxb0 + 8 * ((tl + GIX - G3PD) % (2 * GS3)));
      }
    }
    cp_wait<0>();
    named_bar(14, 640);   // re-grow only after every consumer grew its registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\\n" ::: "memory");
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\\n" ::: "memory");
    named_arrive(14, 640);''')
rep('for (int it = w; it < ntiles; it += 3) {', 'for (int it = w; it < ntiles; it += 4) {')
rep('issue_qk(it + 3);', 'issue_qk(it + 4);')
rep('named_bar(7, 384);', 'named_bar(7, 512);', 2)
rep('float* stg = reinterpret_cast<float*>(ring);   // [2][38][128]', 'float* stg = reinterpret_cast<float*>(ring);   // [3][38][128]')
rep('''      my[37 * 128 + wtid] = m[1];
    }
    named_bar(7, 512);''', '''      my[37 * 128 + wtid] = m[1];
    }
    named_bar(7, 512);
    if (w > 0) asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\\n" ::: "memory");''')
rep('float mk[3], wk[3];', 'float mk[4], wk[4];')
rep('for (int k = 1; k < 3; k++) mk[k] = stg[((k - 1) * 38 + 36 + hf) * 128 + wtid];', 'for (int k = 1; k < 4; k++) mk[k] = stg[((k - 1) * 38 + 36 + hf) * 128 + wtid];')
rep('const float mm = fmaxf(fmaxf(mk[0], mk[1]), mk[2]);', 'const float mm = fmaxf(fmaxf(mk[0], mk[1]), fmaxf(mk[2], mk[3]));')
rep('for (int k = 0; k < 3; k++) wk[k] = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - mm);', 'for (int k = 0; k < 4; k++) wk[k] = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - mm);')
rep('for (int k = 1; k < 3; k++) v = fmaf(stg[((k - 1) * 38 + c) * 128 + wtid], wk[k], v);', 'for (int k = 1; k < 4; k++) v = fmaf(stg[((k - 1) * 38 + c) * 128 + wtid], wk[k], v);')
rep('''        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
    }
  }
  if (!(tid < 128)) cluster_wait();''', '''        if (t == 0) st_async_v2(dst + 32 * 4, m[hf], lt, bar);
      }
      asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\\n" ::: "memory");
    }
  }
  if (!(tid < 128)) cluster_wait();''')
rep('for (int ri = tid >> 5; ri < nmine; ri += 512 / 32) {', 'for (int ri = tid >> 5; ri < nmine; ri += 640 / 32) {')
rep('constexpr int G = 1, LPR = 8, RPR = 512 / LPR;', 'constexpr int G = 1, LPR = 8, RPR = 640 / LPR;')
rep('for (int r0 = 0; r0 < nmine; r0 += 512 / 8) {', 'for (int r0 = 0; r0 < nmine; r0 += 640 / 8) {')
src = src[:b] + k + src[b:]
# host: verify1 full on attn8g4 (640 threads, 4 V^T buffers)
old = '''    if (window == 0 && B == 1 && K == 15 && Hkv == 2 && page_shift == 0) k3 = attn8g3_kernel<true, false, true>;   // verify1 full
    cudaFuncSetAttribute(k3, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem3);'''
assert src.count(old) == 1
new = '''    if (window == 0 && B == 1 && K == 15 && Hkv == 2 && page_shift == 0) k3 = attn8g3_kernel<true, false, true>;   // verify1 full
    if (G4_V1F && window == 0 && B == 1 && K == 15 && Hkv == 2 && page_shift == 0) {   // verify1 full: four consumer warpgroups
      k3 = attn8g4_kernel<true, false, true>;
      cfg.blockDim = dim3(640, 1, 1);
      cfg.dynamicSmemBytes = smem3 + H_VT;
      cudaFuncSetAttribute(k3, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(smem3 + H_VT));
      cudaFuncSetAttribute(k3, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
      cudaLaunchKernelEx(&cfg, k3, p, (int)chunk);
      return;
    }
    cudaFuncSetAttribute(k3, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem3);'''
src = src.replace(old, new)
old = 'constexpr int G3SLOT = 2 * H_KT;'
assert src.count(old) == 1
src = src.replace(old, old + '\nconstexpr bool G4_V1F = true;                   // verify1 full on attn8g4 (four consumer warpgroups)')
import re
m = re.search(r'load_inline\("([^"]+)"', src)
src = src.replace(m.group(0), f'load_inline("{mod}"')
open(dst_path, 'w').write(src)
print("ok")
