"""按列 z-score: 每列减去均值再除以标准差 (ddof = 1), 忽略 NaN.

沿行方向每 SEG 行切一段. 第一个 kernel 把每段一次装进寄存器, 算 (个数, 均值, 偏差平方和);
第二个 kernel 合并各段得到整列的均值和标准差, 再标准化自己那一段. 输入一共读两遍, 输出写一遍.
真实实现的均值拆成 "基准 + 偏移" 两个数存, 还单独数了 Inf 的个数, 这里都省掉了.
"""

import torch
import triton
import triton.language as tl

from common import report


def eager(x):
    # 原来的标准差借的 cupy.nanstd, 这里换成等价的 torch 写法, 不依赖 cupy
    avg = torch.nanmean(x, dim=0, keepdim=True)
    valid = ~x.isnan()
    n = valid.sum(0, keepdim=True)
    d = torch.where(valid, x - avg, 0.0)
    std = (d.square().sum(0, keepdim=True) / (n - 1)).sqrt()
    z = (x - avg) / std
    z.masked_fill_(std == 0, float("nan"))
    return z


@triton.jit
def partial_kernel(x_ptr, part_ptr, T, F, n_seg, SEG: tl.constexpr, BLOCK_F: tl.constexpr):
    """grid = (cdiv(F, BLOCK_F), n_seg). part: [3, n_seg, F], 每段每列存 (个数, 均值, 偏差平方和)."""
    col = tl.program_id(0) * BLOCK_F + tl.arange(0, BLOCK_F)
    seg = tl.program_id(1)
    cmask = col < F
    rows = seg * SEG + tl.arange(0, SEG)
    m = (rows < T)[:, None] & cmask[None, :]
    x = tl.load(x_ptr + rows.to(tl.int64)[:, None] * F + col[None, :], mask=m, other=float("nan"))  # [SEG, BLOCK_F]
    ok = x == x
    n = tl.sum(ok.to(tl.float32), axis=0)
    mean = tl.where(n > 0, tl.sum(tl.where(ok, x, 0.0), axis=0) / n, 0.0)
    d = tl.where(ok, x - mean[None, :], 0.0)  # 两遍法的第二遍: 数据已经在寄存器里了, 不用再读显存
    m2 = tl.sum(d * d, axis=0)
    p = part_ptr + seg.to(tl.int64) * F + col
    plane = n_seg.to(tl.int64) * F
    tl.store(p, n, mask=cmask)
    tl.store(p + plane, mean, mask=cmask)
    tl.store(p + 2 * plane, m2, mask=cmask)


@triton.jit
def apply_kernel(x_ptr, out_ptr, part_ptr, T, F, n_seg, SEG: tl.constexpr, BLOCK_F: tl.constexpr):
    """grid 同上. 先把各段的部分统计量合并成整列的均值和标准差, 再标准化自己负责的那一段."""
    col = tl.program_id(0) * BLOCK_F + tl.arange(0, BLOCK_F)
    seg = tl.program_id(1)
    cmask = col < F
    plane = n_seg.to(tl.int64) * F

    n = tl.zeros([BLOCK_F], dtype=tl.float32)
    s = tl.zeros([BLOCK_F], dtype=tl.float32)
    for k in range(0, n_seg):  # 5563 行只有 22 段, 这个循环很便宜
        p = part_ptr + k.to(tl.int64) * F + col
        nk = tl.load(p, mask=cmask, other=0.0)
        n += nk
        s += nk * tl.load(p + plane, mask=cmask, other=0.0)
    mean = s / n
    # 合并公式: 整列的偏差平方和 = sum_k (各段的偏差平方和 + 各段个数 * (段均值 - 总均值)^2)
    m2 = tl.zeros([BLOCK_F], dtype=tl.float32)
    for k in range(0, n_seg):
        p = part_ptr + k.to(tl.int64) * F + col
        nk = tl.load(p, mask=cmask, other=0.0)
        dk = tl.load(p + plane, mask=cmask, other=0.0) - mean
        m2 += tl.load(p + 2 * plane, mask=cmask, other=0.0) + nk * dk * dk
    std = tl.sqrt(m2 / (n - 1.0))

    rows = seg * SEG + tl.arange(0, SEG)
    m = (rows < T)[:, None] & cmask[None, :]
    offs = rows.to(tl.int64)[:, None] * F + col[None, :]
    x = tl.load(x_ptr + offs, mask=m, other=float("nan"))
    z = tl.where(std[None, :] > 0, (x - mean[None, :]) / std[None, :], float("nan"))
    tl.store(out_ptr + offs, z, mask=m)


SEG, BLOCK_F = 256, 32


def fused(x):
    assert x.is_contiguous() and x.dim() == 2
    T, F = x.shape
    n_seg = triton.cdiv(T, SEG)
    part = torch.empty(3 * n_seg * F, dtype=torch.float32, device=x.device)
    out = torch.empty_like(x)
    grid = (triton.cdiv(F, BLOCK_F), n_seg)  # F = 1341 时 42 x 22 = 924 个 program
    partial_kernel[grid](x, part, T, F, n_seg, SEG=SEG, BLOCK_F=BLOCK_F, num_warps=4)
    apply_kernel[grid](x, out, part, T, F, n_seg, SEG=SEG, BLOCK_F=BLOCK_F, num_warps=4)
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    T, F = 5563, 1341
    x = torch.randn(T, F, device="cuda") * 3 + 1
    x[torch.rand_like(x) < 0.05] = float("nan")
    torch.testing.assert_close(eager(x), fused(x), rtol=1e-4, atol=1e-5, equal_nan=True)
    print("结果一致")
    report(f"T={T}, F={F}", eager, fused, x)
