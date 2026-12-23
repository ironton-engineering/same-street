"""Short load test before long jobs: steady load, then sudden swings. python bench/load_test.py"""
import time, torch
a = torch.randn(12000, 12000, device="cuda", dtype=torch.bfloat16); torch.cuda.synchronize()
def burn(s):
    t = time.time()
    while time.time() - t < s:
        for _ in range(4): (a @ a).sum()
        torch.cuda.synchronize()
for s in (3, 6, 12): burn(s); print(f"steady {s} s ok", flush=True); time.sleep(3)
for k in range(12): burn(1.0); time.sleep(0.5 + 0.1 * (k % 4))
print("12 swings ok", flush=True)
for k in range(20): burn(0.25); time.sleep(0.25)
print("20 fast swings ok", flush=True)
x = torch.randn(256 * 2**20 // 4); t = time.time()
for _ in range(60): x.pin_memory().cuda(non_blocking=True) if _ == 0 else x.cuda()
torch.cuda.synchronize(); print(f"bus {60 * .25 / (time.time() - t):.1f} GB/s ok", flush=True)
