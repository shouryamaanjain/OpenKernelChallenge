# one kernel_fn launch (after warmup + L2 flush) of decode full with a host pre-bucketed (256) page table; argv: impl case nparts sort(0/1)
import sys, json, importlib.util, torch
sys.path.insert(0, "/work/muse_attention_decode")
spec = importlib.util.spec_from_file_location("reference", "/work/muse_attention_decode/reference.py")
ref = importlib.util.module_from_spec(spec); sys.modules["reference"] = ref; spec.loader.exec_module(ref)
spec = importlib.util.spec_from_file_location("impl", sys.argv[1]); impl = importlib.util.module_from_spec(spec); spec.loader.exec_module(impl)
ci, nparts, srt = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
c = {k: v for k, v in json.load(open("/work/muse_attention_decode/cases.json"))["benchmarks"][ci].items() if k not in ("load", "weight")}
d = ref.generate_input(**c, device="cuda")
pt = d["page_table"]; seq = d["seq_lens"].tolist(); mp = pt.shape[1]; chunk = -(-mp // nparts); tp = d["k_cache"].shape[0]
sh = 0
while (tp >> sh) >= 256: sh += 1
for b in range(pt.shape[0]):
    for q in range(nparts):
        a0, a1 = q * chunk, min((q + 1) * chunk, seq[b])
        if a1 > a0:
            seg = pt[b, a0:a1]
            key = (seg >> sh).long() * (1 << 22) + torch.arange(seg.numel(), device=seg.device)
            pt[b, a0:a1] = seg[torch.argsort(key)]
impl.SORT_L1 = bool(srt)
impl.kernel_fn(d); torch.cuda.synchronize()
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
flush.sum(); torch.cuda.synchronize()
impl.kernel_fn(d); torch.cuda.synchronize()
