"""Apply the post() publish fix (warp barrier + release arrive) to a submission file in place."""
import sys
for p in sys.argv[1:]:
    s = open(p).read()
    old = """  if (warp == 0 && lane == 0) S.pdesc[b] = d;
  mbar_arrive_lane0(pfull, lane);  // the warp's shared stores above are performed in order before it
}"""
    if old not in s:
        print('skip (pattern not found):', p); continue
    s = s.replace(old, """  if (warp == 0 && lane == 0) S.pdesc[b] = d;
  // every lane's partial must be visible to the reducer when it sees the barrier: warp barrier, then a release
  // arrival (a relaxed one by lane 0 alone let the reducer read other lanes' stale partials, rarely)
  __syncwarp();
  if (lane == 0) mbar_arrive_release(pfull);
}""")
    open(p, 'w').write(s)
    print('fixed', p)
