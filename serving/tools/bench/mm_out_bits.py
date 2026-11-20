"""F.linear(x, W) against torch.mm(x, W.t(), out=...) (UnquantizedLinearMethod.apply_into) on the o_proj shard shapes:
bit-identical? Also into a view of a uint8 buffer at an offset, as the pipeline's outbox is."""
import torch, torch.nn.functional as F
torch.manual_seed(0)
for rows in (4096, 8192, 16384, 16385 // 8 * 8, 20480):
    x = torch.randn(rows, 1024, device="cuda").to(torch.bfloat16)
    w = (torch.randn(8192, 1024, device="cuda") * 0.03).to(torch.bfloat16)
    ref = F.linear(x, w)
    out = torch.empty_like(ref)
    torch.mm(x, w.t(), out=out)
    box = torch.zeros(2 * 1 * (rows + 4096) * 8192 * 2, dtype=torch.uint8, device="cuda")
    view = box.view(2, 1, -1)[1, 0].view(torch.bfloat16)[: rows * 8192].view(rows, 8192)
    torch.mm(x, w.t(), out=view)
    print(rows, "mm(out) == F.linear:", torch.equal(ref, out), "| into an outbox view:", torch.equal(ref, view),
          "| view ptr % 16:", view.data_ptr() % 16, flush=True)
    del x, w, ref, out, box, view
    torch.cuda.empty_cache()
