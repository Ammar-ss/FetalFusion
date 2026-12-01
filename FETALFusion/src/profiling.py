"""Model cost: parameters, state-space parameters, latency and peak training memory.

Latency is the mean forward time for one 256 x 256 image (batch 1) after warm-up.
Peak memory is the largest CUDA allocation during a few training steps at batch 8.
FLOPs are not reported: the usual FLOP counters miss the fused selective-scan kernel.
"""
import time

import torch

from .losses import FocalDiceLoss, total_loss


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def latency_ms(model, device, size=256, runs=50, warmup=10):
    model.eval()
    x = torch.randn(1, 1, size, size, device=device)
    for _ in range(warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000


@torch.no_grad()
def time_share(model, modules, device, size=256, runs=20, warmup=5):
    """Share of the forward time (one 256 x 256 image) spent inside `modules`, e.g. FETALFusion's two
    state-space blocks at 128^2. Both times are measured with the same timing hooks in place."""
    model.eval()
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    inside, started = [0.0], {}

    def pre(m, args):
        sync()
        started[m] = time.perf_counter()

    def post(m, args, out):
        sync()
        inside[0] += time.perf_counter() - started[m]

    hooks = [h for m in modules for h in (m.register_forward_pre_hook(pre), m.register_forward_hook(post))]
    x = torch.randn(1, 1, size, size, device=device)
    try:
        for _ in range(warmup):
            model(x)
        inside[0] = 0.0
        sync()
        t0 = time.perf_counter()
        for _ in range(runs):
            model(x)
        sync()
        total = time.perf_counter() - t0
    finally:
        for h in hooks:
            h.remove()
    return inside[0] / total


def peak_training_memory_gb(model, device, batch=8, size=256, steps=3):
    if device.type != "cuda":
        return None
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    crit = FocalDiceLoss()
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(steps):
        x = torch.randn(batch, 1, size, size, device=device)
        y = (torch.rand(batch, 1, size, size, device=device) > 0.5).float()
        d = torch.randint(0, 2, (batch,), device=device)
        loss, _ = total_loss(model(x, d), y, crit)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return torch.cuda.max_memory_allocated(device) / 1024 ** 3
