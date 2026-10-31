# p363 (on p362): attn8g3: every warp arrives on the cluster barrier BEFORE issuing its loads (an arrive waits for the warp's
# outstanding loads/copies), except the barrier-init warp, which arrives right after its inits (it publishes rxbar).
import sys, re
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
rep('''  if constexpr (FULL) {   // the chunk's first GIX tiles of page-table entries first''', '''  constexpr int INIT_WARP = FULL ? 14 : 12;
  if (warp_id != INIT_WARP) cluster_arrive();   // nothing to publish; before any load (an arrive waits for the warp's loads)
  if constexpr (FULL) {   // the chunk's first GIX tiles of page-table entries first''')
rep('''    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }
  const int s = __ldg(p.seq_lens + b);''', '''    mbar_init(rxbar, 1);
    mbar_arrive_expect_tx(rxbar, (uint32_t)(nmine * C * 136));
  }
  if (warp_id == INIT_WARP) cluster_arrive();   // after the rxbar init (published by its fence)
  const int s = __ldg(p.seq_lens + b);''')
rep('''    l2_warm(p.counter + (b * Hkvp + hkv) * C, (uint32_t)(C * 4));
  }
  cluster_arrive();
''', '''    l2_warm(p.counter + (b * Hkvp + hkv) * C, (uint32_t)(C * 4));
  }
''')
src = src[:a] + k + src[b:]
m = re.search(r'load_inline\("([^"]+)"', src)
src = src.replace(m.group(0), f'load_inline("{mod}"')
open(dst_path, 'w').write(src)
print("ok")
