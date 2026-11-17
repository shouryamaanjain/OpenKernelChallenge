"""CPU check of PL9q3's pipeline_cuts / pipeline_outboxes over every pass size (world 8)."""
import sys, types
sys.path.insert(0, "/work/serving/snap-PL9q3/python")
import sglang.srt.layers.layernorm_sp as sp

class _G: world_size = 8
for part in (10928, 16384, 8192):
    sp.get_parallel = lambda part=part: types.SimpleNamespace(layernorm_sp_pipeline_part_tokens=part, tp_group=_G())
    for chunk in (32768, 49152, 16384):
        parts_max, longest = sp.pipeline_outboxes(chunk)
        worst_parts = worst_len = 0; smallest = 10**9; kinds = {}
        for n in range(4096, chunk + 1):
            cuts = sp.pipeline_cuts(n)
            assert all(c % 8 == 0 for c in cuts), (part, n, cuts)
            b = [0, *cuts, n]
            lens = [b[i + 1] - b[i] for i in range(len(b) - 1)]
            assert len(lens) <= parts_max, (part, chunk, n, lens, parts_max)
            assert max(lens) <= longest, (part, chunk, n, lens, longest)
            assert len(lens) >= 2, (part, n)
            smallest = min(smallest, min(lens)); worst_parts = max(worst_parts, len(lens)); worst_len = max(worst_len, max(lens))
            kinds[len(lens)] = kinds.get(len(lens), 0) + 1
        print(f"part {part:6d} chunk {chunk:6d}: outboxes for {parts_max} parts of <= {longest} rows; passes 4,096..{chunk}: parts {dict(sorted(kinds.items()))}, "
              f"most parts {worst_parts}, longest part {worst_len}, shortest part {smallest}")
    print("  examples:", {n: sp.pipeline_cuts(n) for n in (4096, 6241, 8624, 15000, 20480, 32768)})
