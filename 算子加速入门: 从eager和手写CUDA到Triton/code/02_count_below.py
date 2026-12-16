"""阈值计数: out[t, f] = sum_c (x[t, f] < p[c, f]), x 为 NaN 的位置填 fill.

eager 写法会生成 [T, C, F] 的中间张量; 融合以后比较结果只在寄存器里, 阈值块读一次被 64 行复用.
真实实现的阈值是 float64, 在 kernel 里先向上取整成 float32 再比较; 这里的阈值直接用 float32, 省掉了这一步.
"""

import torch
import triton
import triton.language as tl

from common import report


def eager(x, p, fill=50.0):
    cnt = torch.sum(x.unsqueeze(1) < p, dim=1, dtype=torch.float32)  # [T, 1, F] < [C, F] -> [T, C, F] -> [T, F]
    cnt.masked_fill_(x.isnan(), fill)
    return cnt


@triton.jit
def count_below_kernel(
    x_ptr,
    p_ptr,
    out_ptr,
    T,
    C,
    F,
    rows_per_prog,
    fill,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    offs_f = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)
    fmask = offs_f < F
    offs_c = tl.arange(0, BLOCK_C)
    cmask = offs_c < C
    # 阈值块 [BLOCK_C, BLOCK_F]: 整个 program 只读一次. 补齐的位置填 NaN, 和 NaN 比较的结果恒为 False
    p = tl.load(p_ptr + offs_c[:, None] * F + offs_f[None, :], mask=cmask[:, None] & fmask[None, :], other=float("nan"))

    row_start = tl.program_id(0) * rows_per_prog
    row_end = tl.minimum(row_start + rows_per_prog, T)
    for r0 in range(row_start, row_end, BLOCK_T):
        rows = (r0 + tl.arange(0, BLOCK_T)).to(tl.int64)
        m = (rows < row_end)[:, None] & fmask[None, :]
        x = tl.load(x_ptr + rows[:, None] * F + offs_f[None, :], mask=m, other=0.0)  # [BLOCK_T, BLOCK_F]
        cnt = tl.sum((x[:, None, :] < p[None, :, :]).to(tl.int32), axis=1)  # [BLOCK_T, BLOCK_C, BLOCK_F] 不出寄存器
        res = tl.where(x != x, fill, cnt.to(tl.float32))
        tl.store(out_ptr + rows[:, None] * F + offs_f[None, :], res, mask=m)


def fused(x, p, fill=50.0):
    T, F = x.shape
    C = p.shape[0]
    assert C <= 128 and x.is_contiguous() and p.is_contiguous() and p.shape[1] == F
    out = torch.empty_like(x)
    grid = (triton.cdiv(T, 64), triton.cdiv(F, 32))  # 每个 program 负责 64 行 x 32 列
    count_below_kernel[grid](x, p, out, T, C, F, 64, fill, BLOCK_T=4, BLOCK_C=128, BLOCK_F=32, num_warps=4)
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    T, C, F = 5026, 99, 1666
    x = torch.randn(T, F, device="cuda")
    x[torch.rand_like(x) < 0.02] = float("nan")
    p = torch.randn(C, F, device="cuda")
    a, b = eager(x, p), fused(x, p)
    assert torch.equal(a, b)
    print("结果一致")
    report(f"T={T}, C={C}, F={F}", eager, fused, x, p)
