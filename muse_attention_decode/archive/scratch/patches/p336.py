# p336 (on v331b): attn8q consumer: P.V(it) is issued and committed BEFORE waiting for tile it + 2 to land (its tensor
# work overlaps the data wait); Q.K^T(it + 2) follows in its own commit group; one wait_group 0 at the end.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
old = """      if (it + 2 < ntiles) mbar_wait_cta(full0 + 8 * sl2, ((it + 2) / QS) & 1);   // tile it + 2 landed
      fence_async_smem();          // this warpgroup's V^T stores and tile it + 2's copies -> async proxy (wgmma reads)
      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's V reads done
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * sl);
      fence_u4(pr[0]); fence_u4(pr[1]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      issue_qk(sl2);
      wg_commit();
      wg_wait0();"""
new = """      fence_async_smem();          // this warpgroup's V^T stores -> async proxy (wgmma reads)
      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's V reads done
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * sl);
      fence_u4(pr[0]); fence_u4(pr[1]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      wg_commit();                 // P.V(it) runs while tile it + 2 is awaited
      if (it + 2 < ntiles) mbar_wait_cta(full0 + 8 * sl2, ((it + 2) / QS) & 1);   // tile it + 2 landed
      fence_async_smem();          // tile it + 2's copies -> async proxy
      issue_qk(sl2);
      wg_commit();
      wg_wait0();"""
assert s.count(old) == 1
s = s.replace(old, new)
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_v336"', s)
open(dst, "w").write(s)
print("ok")
