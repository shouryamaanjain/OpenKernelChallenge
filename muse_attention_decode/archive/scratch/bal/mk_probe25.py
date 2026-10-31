s = open('sub_v393.py').read()
s = s.replace('load_inline("muse_attn_v393"', 'load_inline("muse_attn_p25"')
i0 = s.index('__global__ void __maxnreg__(96) attn8b_kernel')
i1 = s.index('// ---------------------------------------------------------------- q_len 8, one KV head per CTA\n// For sliding windows')
pre, k, post = s[:i0], s[i0:i1], s[i1:]
def sub(txt, a, b):
    n = txt.count(a); assert n == 1, (n, a[:80]); return txt.replace(a, b)
helper = 'DEVI unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }\nDEVI unsigned smid_() { unsigned r; asm volatile("mov.u32 %0, %smid;" : "=r"(r)); return r; }\n'
pre = sub(pre, 'DEVI void st_async_v4u(uint32_t raddr, uint4 v, uint32_t rbar) {', helper + 'DEVI void st_async_v4u(uint32_t raddr, uint4 v, uint32_t rbar) {')
k = sub(k, '''  const int ntiles = ntA + ntB;
''', '''  const int ntiles = ntA + ntB;
  unsigned long long* dbg = reinterpret_cast<unsigned long long*>(p.gpart + (size_t)p.B * 128 * 68) + (size_t)blockIdx.y * 12;
  if (tid == 0) { dbg[0] = gtime(); dbg[6] = ((unsigned long long)ntA << 32) | (unsigned)ntB; dbg[9] = smid_(); dbg[10] = b; dbg[11] = bB + 1; dbg[4] = 0; dbg[5] = 0; }
''')
k = sub(k, '''    cp_wait<0>();
    named_bar(14, NTQ);''', '''    cp_wait<0>();
    if (tid == 512) dbg[1] = gtime();
    named_bar(14, NTQ);''')
k = sub(k, '''        bool fastl = tl < flim;''', '''        if (tl == ntA_ && tid == 512) dbg[5] = gtime();
        bool fastl = tl < flim;''')
k = sub(k, '''      if (it == fB) flushA();''', '''      if (it == fB) { if ((tid & 127) == 0 && (tid >> 7) == 0) dbg[4] = gtime(); flushA(); }''')
k = sub(k, '''    named_bar(2, 512);   // every consumer is done with the ring (RX)''', '''    if ((tid & 127) == 0 && (tid >> 7) < 2) dbg[2 + (tid >> 7)] = gtime();
    named_bar(2, 512);   // every consumer is done with the ring (RX)''')
k = sub(k, '''  if (tid == 0) s_flag[0] = vseg[5] >= 0 ? arrive_last''', '''  if (tid == 0) dbg[8] = gtime();
  if (tid == 0) s_flag[0] = vseg[5] >= 0 ? arrive_last''')
post = sub(post, '''        gpart = torch.zeros(max(1, batch * ngrp * (1 if bal else K) * length * 16 * 68 if K > 1 else 1), dtype=torch.float32, device=dev)''',
'''        gpart = torch.zeros(max(1, batch * ngrp * (1 if bal else K) * length * 16 * 68 + 3 * 8 * 256 + 64 if K > 1 else 1), dtype=torch.float32, device=dev)''')
probe = open('scratch/bal/probe25_tail.py').read()
open('sub_probe25.py', 'w').write(pre + k + post + probe)
print("ok")
