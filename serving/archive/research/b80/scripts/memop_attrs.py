import ctypes
cu = ctypes.CDLL("libcuda.so.1")
assert cu.cuInit(0) == 0
dev = ctypes.c_int()
assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
ver = ctypes.c_int(); cu.cuDriverGetVersion(ctypes.byref(ver))
name = ctypes.create_string_buffer(128); cu.cuDeviceGetName(name, 128, dev)
print("device", name.value.decode(), "driver CUDA version", ver.value)
attrs = {
 "CAN_USE_STREAM_MEM_OPS_V1(92)": 92,
 "CAN_USE_64_BIT_STREAM_MEM_OPS_V1(93)": 93,
 "CAN_USE_STREAM_WAIT_VALUE_NOR_V1(94)": 94,
 "CAN_FLUSH_REMOTE_WRITES(98)": 98,
 "CAN_USE_64_BIT_STREAM_MEM_OPS(122)": 122,
 "CAN_USE_STREAM_WAIT_VALUE_NOR(123)": 123,
 "GPU_DIRECT_RDMA_FLUSH_WRITES_OPTIONS(117)": 117,
 "GPU_DIRECT_RDMA_WRITES_ORDERING(118)": 118,
 "MULTIPROCESSOR_COUNT(16)": 16,
}
for k, a in attrs.items():
    v = ctypes.c_int(-1)
    r = cu.cuDeviceGetAttribute(ctypes.byref(v), a, dev)
    print(f"{k:45s} rc={r} value={v.value}")
