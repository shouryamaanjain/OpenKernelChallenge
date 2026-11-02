import sys
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref, torch, inspect
print(inspect.signature(ref.generate_input))
for name, (bs, seed) in {"J8": (8, 20053), "J16": (16, 20127), "J32": (32, 20276), "J128": (128, 20221), "J256": (256, 20059)}.items():
    d = ref.generate_input(bs=bs, sharding="ep8", seed=seed)
    ids = d["topk_ids"]
    loc = ids[ids < 32]
    ne = len(torch.unique(loc))
    cnt = torch.bincount(loc.flatten(), minlength=32)
    by = ne * 28.31e6
    print(name, "experts", ne, "pairs", int(loc.numel()), "max/exp", int(cnt.max()), "MB %.0f" % (by / 1e6),
          "H100@3.0 %.1f us" % (by / 3.0e12 * 1e6), "H200@4.67 %.1f us" % (by / 4.67e12 * 1e6), flush=True)
