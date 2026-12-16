"""最小的 Triton 例子: 按列求和, 忽略 NaN."""

import torch
import triton
import triton.language as tl


@triton.jit
def col_nansum_kernel(x_ptr, out_ptr, T, F, BLOCK_T: tl.constexpr, BLOCK_F: tl.constexpr):
    cols = tl.program_id(0) * BLOCK_F + tl.arange(0, BLOCK_F)  # 这个 program 负责的 BLOCK_F 列
    cmask = cols < F
    acc = tl.zeros([BLOCK_F], dtype=tl.float32)
    for t0 in range(0, T, BLOCK_T):  # 沿行方向一块一块往下走
        rows = t0 + tl.arange(0, BLOCK_T)
        m = (rows < T)[:, None] & cmask[None, :]
        x = tl.load(x_ptr + rows[:, None] * F + cols[None, :], mask=m, other=0.0)  # [BLOCK_T, BLOCK_F]
        acc += tl.sum(tl.where(x == x, x, 0.0), axis=0)  # NaN != NaN, 用它判断 NaN
    tl.store(out_ptr + cols, acc, mask=cmask)


def col_nansum(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and x.dtype == torch.float32 and x.is_contiguous() and x.dim() == 2
    T, F = x.shape
    out = torch.empty(F, dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(F, 32),)  # 每个 program 负责 32 列
    col_nansum_kernel[grid](x, out, T, F, BLOCK_T=64, BLOCK_F=32, num_warps=4)
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(5000, 1000, device="cuda")
    x[torch.rand_like(x) < 0.1] = float("nan")
    torch.testing.assert_close(col_nansum(x), torch.nansum(x, dim=0), rtol=1e-4, atol=1e-3)
    print("col_nansum: 结果与 torch.nansum 一致")
