"""各示例共用的计时和显存统计. 在 code 目录下运行示例, 例如 python 01_elemwise_norm.py."""

import torch


def bench(fn, *args, warmup=5, iters=20):
    """CUDA event 计时, 每次调用前后同步, 返回中位数 (ms). 调用开始时 GPU 是空闲的, host 侧开销也会算进去."""
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*args)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def peak_mb(fn, *args):
    """单次调用期间显存峰值相对调用前的增量 (MiB), 包含临时张量和输出, 不含输入."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn(*args)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del out
    return peak / 2**20


def report(name, eager_fn, triton_fn, *args):
    print(f"{name}:")
    for label, fn in (("eager ", eager_fn), ("triton", triton_fn)):
        print(f"  {label} {bench(fn, *args):8.3f} ms   峰值显存 +{peak_mb(fn, *args):9.1f} MiB")
