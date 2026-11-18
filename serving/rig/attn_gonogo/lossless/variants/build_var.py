import os, sys, time
from torch.utils.cpp_extension import load
H = os.path.dirname(os.path.abspath(__file__))
def get(name):
    return load("tal_" + name, sources=[os.path.join(H, name + ".cu")], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
if __name__ == "__main__":
    t = time.time(); get(sys.argv[1]); print(sys.argv[1], "built", round(time.time() - t, 1))
