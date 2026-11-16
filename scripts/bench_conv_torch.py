# SPDX-License-Identifier: AGPL-3.0-or-later
import time, torch, torch.nn.functional as F
shapes = [(3,16,3,2,640),(16,32,3,2,320),(32,32,1,1,160),(32,32,3,1,160),(64,64,3,1,80),(64,128,3,2,80),
          (128,128,3,1,40),(128,256,3,2,40),(256,256,3,1,20),(128,64,1,1,80),(256,128,1,1,40),(64,80,1,1,80)]
d = "cuda"; b = 8
print(f"{'cin->cout kxk sS hw':<28} {'fwd ms':>9} {'fwd+bwd ms':>9}")
def t(f, n=20):
    for _ in range(3): f()
    torch.cuda.synchronize(); s = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - s) * 1e3 / n
for ci, co, k, s, hw in shapes:
    x = torch.rand(b, ci, hw, hw, device=d, requires_grad=True); w = torch.rand(co, ci, k, k, device=d, requires_grad=True)
    fwd = lambda: F.conv2d(x, w, stride=s, padding=k // 2).sum().item()
    def both():
        x.grad = w.grad = None; F.conv2d(x, w, stride=s, padding=k // 2).sum().backward(); torch.cuda.synchronize()
    print(f"{ci:>4}->{co:<4} {k}x{k} s{s} {hw:>3}px     {t(fwd):9.2f} {t(both):9.2f}")
