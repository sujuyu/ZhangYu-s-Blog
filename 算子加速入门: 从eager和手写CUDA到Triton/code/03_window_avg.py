"""滑动窗口均值: 取最近 window 天 (前 window - 1 天历史 + 当天) 求均值, NaN / Inf / |x| > 1e12 不计入.

eager 写法先 cat 再算, 一路生成临时张量; 融合以后直接读原来的两个输入, 按天循环, 和与个数都在寄存器里.
每轮循环一次读 UNROLL 天, 让多个读请求同时在路上 (正文 "延迟隐藏" 一节).
"""

import torch
import triton
import triton.language as tl

from common import report


def eager(hist, today, window):
    total = torch.cat([hist, today[None]], dim=0)  # 把 N + 1 天拼成一个新张量
    bad = torch.isinf(total) | (total.abs() > 1e12)
    total.masked_fill_(bad, float("nan"))
    used = total[-window:]
    nan_mask = used.isnan()
    s = used.nan_to_num(0).sum(0)
    cnt = (~nan_mask).sum(0)
    avg = s / (cnt + 1e-6)
    avg.masked_fill_(cnt < max(window // 2, 1), float("nan"))
    return avg


@triton.jit
def add_day(x, s, cnt):
    ok = tl.abs(x) <= 1e12  # NaN 和 Inf 都不满足, 一次比较就判断了有效性
    return s + tl.where(ok, x, 0.0), cnt + ok.to(tl.int32)


@triton.jit
def window_avg_kernel(
    hist_ptr, today_ptr, avg_ptr, n, n_hist, day_stride, min_count, BLOCK: tl.constexpr, UNROLL: tl.constexpr
):
    """n = T * F. hist_ptr 指向窗口里最早的一天, 相邻两天相隔 day_stride 个元素."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    today = tl.load(today_ptr + offs, mask=m)
    s, cnt = add_day(today, tl.zeros_like(today), tl.zeros([BLOCK], dtype=tl.int32))
    step = day_stride.to(tl.int64)
    n_main = n_hist // UNROLL * UNROLL
    p = hist_ptr + offs
    for _ in range(0, n_main, UNROLL):
        for u in tl.static_range(UNROLL):  # 编译期展开: 一次发出 UNROLL 天的读请求
            s, cnt = add_day(tl.load(p + u * step, mask=m), s, cnt)
        p += UNROLL * step
    for _ in range(n_main, n_hist):  # 不足 UNROLL 天的零头
        s, cnt = add_day(tl.load(p, mask=m), s, cnt)
        p += step
    avg = s / (cnt.to(tl.float32) + 1e-6)
    tl.store(avg_ptr + offs, tl.where(cnt < min_count, float("nan"), avg), mask=m)


def fused(hist, today, window, unroll=4):
    N, T, F = hist.shape
    assert 1 <= window <= N + 1 and hist.is_contiguous() and today.is_contiguous() and today.shape == (T, F)
    n_hist = window - 1
    first = hist[N - n_hist :] if n_hist > 0 else hist  # 窗口里最早的一天, 不拷贝
    out = torch.empty_like(today)
    n = T * F
    window_avg_kernel[(triton.cdiv(n, 512),)](
        first, today, out, n, n_hist, T * F, max(window // 2, 1), BLOCK=512, UNROLL=unroll, num_warps=4
    )
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    N, T, F, window = 19, 5563, 600, 20
    hist = torch.randn(N, T, F, device="cuda")
    hist[torch.rand_like(hist) < 0.05] = float("nan")
    today = torch.randn(T, F, device="cuda")
    a, b = eager(hist, today, window), fused(hist, today, window)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6, equal_nan=True)
    print("结果一致 (求和顺序不同, 只差最后几位)")
    report(f"N={N}, T={T}, F={F}, window={window}", eager, fused, hist, today, window)
    for unroll in (1, 4):
        from common import bench

        print(f"  UNROLL={unroll}: {bench(fused, hist, today, window, unroll):.3f} ms")
