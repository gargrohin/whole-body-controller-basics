"""bf16 matmul throughput on one GPU. Loop over GPUs with CUDA_VISIBLE_DEVICES."""

import time

import torch

x = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
for _ in range(5):  # warm-up: cuBLAS init and kernel selection
    x @ x
torch.cuda.synchronize()
t = time.time()
for _ in range(50):
    x @ x
torch.cuda.synchronize()
tflops = 50 * 2 * 8192**3 / (time.time() - t) / 1e12
print(f"{torch.cuda.get_device_name()}: {tflops:.0f} bf16 TFLOPS")
