"""radix select: 每列找第 r 小的数, 只数数, 不排序.

float32 先按位转成保序的 uint32 key, 再从高到低每轮确定 8 位: 用直方图数每个桶里有几个候选,
看第 r 个落在哪个桶, 下一轮只看这个桶里的数. 4 轮之后 32 位全部确定.
真实的分位数实现同时选两个分位点, 再按 torch 的规则插值, 还处理了 +0.0 / -0.0; 这里只演示选第 r 小.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def float_to_key(x):
    bits = x.to(tl.uint32, bitcast=True)
    key = tl.where((bits >> 31) != 0, ~bits, bits | 0x80000000)  # 负数按位取反, 非负数把符号位置 1
    return tl.where(x == x, key, 0xFFFFFFFF)  # NaN 排到最后


@triton.jit
def key_to_float(k):
    bits = tl.where((k & 0x80000000) != 0, k & 0x7FFFFFFF, ~k)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def pick_bucket(h, r):
    """直方图 h 里第 r 个 (从 0 开始) 元素落在哪个桶, 以及它在桶内排第几."""
    c = tl.cumsum(h, axis=0)
    b = tl.sum((c <= r).to(tl.int32), axis=0)
    r = r - tl.sum(tl.where(tl.arange(0, h.shape[0]) < b, h, 0), axis=0)
    return b, r


@triton.jit
def select(key, r):
    """key: [BT] uint32, 返回第 r 小的 key."""
    d = ((key >> 24) & 255).to(tl.int32)
    b, r = pick_bucket(tl.histogram(d, 256), r)  # 第 1 轮: 所有数都是候选
    prefix = b.to(tl.uint32) << 24  # 已经确定的高位
    known = tl.full((), 255, tl.uint32) << 24  # 哪些位已经确定
    for i in range(1, 4):
        lo = (24 - 8 * i).to(tl.uint32)
        d = ((key >> lo) & 255).to(tl.int32)
        h = tl.histogram(d, 256, mask=(key & known) == prefix)  # 只统计高位和答案相同的数
        b, r = pick_bucket(h, r)
        prefix = prefix | (b.to(tl.uint32) << lo)
        known = known | (tl.full((), 255, tl.uint32) << lo)
    return prefix


@triton.jit(do_not_specialize=["r"])
def kth_kernel(x_ptr, out_ptr, T, F, r, BT: tl.constexpr):
    """一个 program 负责一列, 整列 (补齐到 BT) 装进寄存器."""
    f = tl.program_id(0)
    rows = tl.arange(0, BT)
    x = tl.load(x_ptr + rows.to(tl.int64) * F + f, mask=rows < T, other=float("nan"))
    tl.store(out_ptr + f, key_to_float(select(float_to_key(x), r)))


def kth_smallest(x, r):
    """x: [T, F], 返回每列第 r 小 (从 0 开始) 的数."""
    T, F = x.shape
    out = torch.empty(F, dtype=torch.float32, device=x.device)
    kth_kernel[(F,)](x, out, T, F, r, BT=triton.next_power_of_2(T), num_warps=8)
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    T, F = 5563, 1110
    x = torch.randn(T, F, device="cuda") * 100
    for r in (0, 55, T // 2, T - 56, T - 1):
        assert torch.equal(kth_smallest(x, r), torch.sort(x, dim=0).values[r]), r
    print("与排序后取第 r 个的结果逐 bit 一致")
