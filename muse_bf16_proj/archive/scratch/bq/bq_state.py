import importlib.util, sys, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('m', sys.argv[1]); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = M.prepare(W)
B = 137447342197
bq = ('rd', 1, 1, 16, 1, (B & ~4) | (1 << 24)); base = ('rd', 1, 1, 16, 1, B)
plan = st["plans"][('qkv_gate', bq)]
off = 132 * 16 * 16 + 132 * 32   # v134: 12 x 256 u64 scratch words follow (no counters)
def state(tag):
    torch.cuda.synchronize()
    scr = plan[off:off + 12 * 256 * 2]
    print(f"{tag}: scratch nonzero words {int((scr != 0).sum())}", flush=True)
state("after prepare")
def run(ch, m, x):
    out = torch.empty(m, 2304, device='cuda', dtype=torch.bfloat16)
    M._run(st, 'qkv_gate', ch, x, out); torch.cuda.synchronize(); return out
x1 = torch.randn(1, 8192, device='cuda').to(torch.bfloat16)
x8 = torch.randn(8, 8192, device='cuda').to(torch.bfloat16)
print("m=8 eager equal before graphs:", torch.equal(run(bq, 8, x8), run(base, 8, x8)))
out = torch.empty(1, 2304, device='cuda', dtype=torch.bfloat16)
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    M._run(st, 'qkv_gate', bq, x1, out); M._run(st, 'qkv_gate', bq, x1, out)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
state("after side-stream warmup")
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g): M._run(st, 'qkv_gate', bq, x1, out)
state("after capture")
flush = torch.empty(256 << 20, dtype=torch.uint8, device='cuda')
for i in range(300):
    flush.fill_(i & 255); g.replay()
state("after 300 replays")
print("m=8 eager equal after graphs:", torch.equal(run(bq, 8, x8), run(base, 8, x8)))
state("end")
