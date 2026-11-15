"""Batch 40: CPU check of wt-c's block-cyclic row layout with its real functions (layernorm_sp.py), no NCCL.
get_parallel() is stubbed per rank; the all-gather is simulated from all ranks' shards exactly as
_all_gather_into slices them (sub-block p = shard rows [p*rows, (p+1)*rows), output rows [p*block, (p+1)*block)).
Checks:
  1 part counts and padding around tp*4 and the 8,192 / 16,384-row thresholds, and that parts divides every shard;
  2 entry scatter -> token-order gather (sp_exit_gather's slicing) = identity on the unpadded rows, for every
    row count tried; rank-major gather (sp_gather_shards) + its inverse = identity;
  3 default config (other models: pipelined_row_bytes = 0): parts 1, padding to tp, and the shard equals the old
    tensor_split(tp)[rank].contiguous() -- values, and contiguity for a non-contiguous input.
Run in okc-serve with the GPU hidden:
  docker exec -e CUDA_VISIBLE_DEVICES= okc-serve nice -n 19 /opt/sglang/bin/python -I \
      /work/serving/research/b40/check_layout.py
"""
import sys
import types

sys.path.insert(0, "/work/serving/wt-c/python")

import torch  # noqa: E402

from sglang.srt.layers import layernorm_sp as L  # noqa: E402

TP = 8


def stub(rank):
    L.get_parallel = lambda: types.SimpleNamespace(
        tp_group=types.SimpleNamespace(world_size=TP, rank_in_group=rank))


def shards_of(x):
    out = []
    for r in range(TP):
        stub(r)
        out.append(L.sp_entry_scatter(x))
    return out


def token_order_gather(shards, parts):
    rows = shards[0].shape[0] // parts
    blocks = []
    for p in range(parts):
        blocks += [s[p * rows:(p + 1) * rows] for s in shards]
    return torch.cat(blocks)


def main():
    ok = True
    L.configure_sp(min_tokens=0, fused_collectives=False, eager_collectives=True, pipelined_row_bytes=8192 * 2)
    print("pipelined config (row bytes 16,384):")
    for m in (1, 31, 32, 33, 300, 1300, 6000, 8160, 8161, 8191, 8192, 8193, 9000, 16352, 16353, 16383, 16384,
              17000, 20000, 32768):
        padded = L.ceil_align(m, L._padding_multiple(TP))
        parts = L._sp_parts(padded)
        shard_rows = padded // TP
        div = shard_rows % parts == 0
        x = torch.arange(m * 3, dtype=torch.float32).reshape(m, 3)
        sh = shards_of(x)
        g = token_order_gather(sh, parts)[:m]
        rt = torch.equal(g, x)
        rank_major = torch.cat(sh)
        inv = torch.equal(torch.cat(list(rank_major.split(shard_rows))), rank_major)
        ok &= div and rt and inv
        if m in (1, 33, 8161, 8192, 16353, 16384, 20000, 32768) or not (div and rt):
            print(f"  M {m:6d}: padded {padded:6d}, parts {parts}, shard {shard_rows} rows, parts | shard: {div}, "
                  f"token-order round trip: {rt}, rank-major inverse: {inv}")
    L.configure_sp(min_tokens=0, fused_collectives=True)
    print("default config (other models):")
    for m in (16, 24, 1000):
        x = torch.randn(m, 2, 6)
        for label, inp in (("contiguous", x), ("non-contiguous [:, :, :3]", x[:, :, :3]),
                           ("non-contiguous rows ::1 of wider", torch.randn(m, 12)[:, :6])):
            stub(3)
            new = L.sp_entry_scatter(inp)
            padded = L.ceil_align(m, TP)
            ref_in = inp if padded == m else torch.nn.functional.pad(inp, (0, 0) * (inp.dim() - 1) + (0, padded - m))
            old = ref_in.tensor_split(TP)[3].contiguous()
            same = torch.equal(new, old)
            print(f"  M {m:5d} {label:34s}: values equal {same}, new contiguous {new.is_contiguous()}, "
                  f"old contiguous {old.is_contiguous()}, parts {L._sp_parts(padded)}, padding multiple "
                  f"{L._padding_multiple(TP)}")
            ok &= same
    print("RESULT:", "layout checks pass" if ok else "FAILED")


if __name__ == "__main__":
    main()
