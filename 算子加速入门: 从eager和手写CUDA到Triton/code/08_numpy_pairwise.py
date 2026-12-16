"""浮点加法不满足结合律, 以及 numpy 的求和顺序 (只用 CPU).

numpy 沿内存连续的方向求和时, 用的是 pairwise summation (numpy 源码 loops_utils.h.src 里的 pairwise_sum):
- n < 8: 从 -0.0 开始依次加;
- 8 <= n <= 128: 8 路累加器, 每 8 个一组按位置累加, 再按 ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)) 合并, 最后加上尾巴;
- n > 128: 从中间 (向下取到 8 的倍数) 分成两半, 分别递归再相加.
归约的结果再加到初值 +0.0 上. 照这个顺序用 float32 一步一步加, 就能和 np.sum 逐 bit 一致.
GPU 上的实现是同样的顺序: 每个 <= 128 的小段一个 program, 段之间按二叉树合并.
(数组的长度超过 numpy 的缓冲区大小 np.getbufsize() 时, 老版本 numpy 会分块调用, 顺序又不一样; 这里只演示短数组.)
"""

import numpy as np


def pairwise_sum(a):
    n = a.shape[0]
    if n < 8:
        res = np.float32(-0.0)
        for v in a:
            res = np.float32(res + v)
        return res
    if n <= 128:
        r = a[:8].copy()
        n8 = n - n % 8
        for i in range(8, n8, 8):
            r = (r + a[i : i + 8]).astype(np.float32)
        res = np.float32(np.float32(r[0] + r[1]) + np.float32(r[2] + r[3]))
        res = np.float32(res + np.float32(np.float32(r[4] + r[5]) + np.float32(r[6] + r[7])))
        for v in a[n8:]:
            res = np.float32(res + v)
        return res
    n2 = n // 2
    n2 -= n2 % 8
    return np.float32(pairwise_sum(a[:n2]) + pairwise_sum(a[n2:]))


def sequential_sum(a):
    res = np.float32(0.0)
    for v in a:
        res = np.float32(res + v)
    return res


if __name__ == "__main__":
    big = np.float32(1e8)
    print("(1e8 + 1) - 1e8 =", (big + np.float32(1)) - big, "  (1e8 - 1e8) + 1 =", (big - big) + np.float32(1))

    rng = np.random.default_rng(0)
    a = (rng.standard_normal(5000) * 1e3 + 1.0).astype(np.float32)  # 一维连续数组
    ref = np.sum(a)
    mine = np.float32(np.float32(0.0) + pairwise_sum(a))
    seq = sequential_sum(a)
    to_bits = lambda v: hex(np.float32(v).view(np.uint32))  # noqa: E731
    print(f"np.sum        {ref!r:>14} {to_bits(ref)}")
    print(f"照 numpy 顺序 {mine!r:>14} {to_bits(mine)}  逐 bit 一致: {mine.view(np.uint32) == ref.view(np.uint32)}")
    print(f"从头加到尾    {seq!r:>14} {to_bits(seq)}")
