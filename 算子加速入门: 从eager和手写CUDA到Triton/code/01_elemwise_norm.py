"""逐元素标准化: out = (x - avg) / std, std == 0 的位置为 NaN. 最简单的融合."""

import torch
import triton
import triton.language as tl

from common import report


def eager(x, avg, std):
    # 4 个 kernel: 减, 除, std == 0, masked_fill_; 中间有 x - avg 和 bool mask 两个临时张量
    out = (x - avg) / std
    out.masked_fill_(std == 0, float("nan"))
    return out


@triton.jit
def elemwise_norm_kernel(x_ptr, avg_ptr, std_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    avg = tl.load(avg_ptr + offs, mask=m)
    std = tl.load(std_ptr + offs, mask=m)
    z = tl.math.div_rn(x - avg, std)  # 正确舍入的除法, 和 torch 逐 bit 一致. Triton 的 "/" 是近似除法
    tl.store(out_ptr + offs, tl.where(std == 0, float("nan"), z), mask=m)


def fused(x, avg, std):
    assert x.shape == avg.shape == std.shape and all(t.is_contiguous() for t in (x, avg, std))
    out = torch.empty_like(x)
    n = x.numel()
    elemwise_norm_kernel[(triton.cdiv(n, 1024),)](x, avg, std, out, n, BLOCK=1024, num_warps=4)
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    T, F = 5026, 1969
    x = torch.randn(T, F, device="cuda")
    avg = torch.randn(T, F, device="cuda")
    std = torch.rand(T, F, device="cuda") + 0.1
    std[torch.rand_like(std) < 0.01] = 0.0
    a, b = eager(x, avg, std), fused(x, avg, std)
    assert torch.equal(a.isnan(), b.isnan()) and torch.equal(a[~a.isnan()], b[~b.isnan()])
    print("结果逐 bit 一致")
    report(f"T={T}, F={F}", eager, fused, x, avg, std)
    # 读 3 个输入写 1 个输出, 每个元素 16 字节, 按 A100 80GB PCIe 的 1.935 TB/s 估理论下限
    print(f"  理论下限约 {x.numel() * 16 / 1.935e12 * 1e3:.3f} ms")
