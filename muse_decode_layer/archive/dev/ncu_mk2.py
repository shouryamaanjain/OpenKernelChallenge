import sys, json, torch
sys.argv = [sys.argv[0]] + sys.argv[1:]
sys.path.insert(0, "/work/muse_decode_layer/dev")
import mk2_test as M
cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
c = cases[int(sys.argv[1]) if len(sys.argv) > 1 else 0]
data = M.gen(M.ref, c, M.w, seed=c["seed"])
for _ in range(3):
    M.mk_call(data, M.st, None)
torch.cuda.synchronize()
M.flush_l2(); torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
M.mk_call(data, M.st, None)
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
print("done")
