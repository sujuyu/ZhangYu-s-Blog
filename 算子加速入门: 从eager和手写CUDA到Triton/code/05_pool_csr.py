"""分组统计 (简化版): 先求每个池的 nan 均值, 再对每只股票所属各池的结果取平均.

真实实现还有门槛, 标准差, 加权平均, 大池切段和合并, 这里只留 CSR 的主干. 两步用的是同一个 kernel,
只是换了一份 CSR: "池 -> 成员股票" 和 "股票 -> 所属的池".
"""

import weakref

import numpy as np
import torch
import triton
import triton.language as tl

from common import report


def eager_dense(feat, mask):
    """只用来说明语义: [G, T, F] 的中间张量在真实规模下 (3600 x 5500 x 1000) 根本放不下."""
    m = mask[:, :, None] & ~feat.isnan()[None]  # [G, T, F]
    pool_mean = torch.where(m, feat[None], 0.0).sum(1) / m.sum(1)  # [G, F]
    ok = ~pool_mean.isnan()
    member = mask.T[:, :, None] & ok[None]  # [T, G, F]
    return torch.where(member, pool_mean[None], 0.0).sum(1) / member.sum(1)  # [T, F]


# ---------------------------------------------------------------------------
# CSR
# ---------------------------------------------------------------------------


def row_offsets(sorted_rows, n_rows):
    """排好序的行号 -> row_ptr (长度 n_rows + 1)."""
    bounds = torch.arange(n_rows + 1, device=sorted_rows.device)
    return torch.searchsorted(sorted_rows, bounds).to(torch.int32)


def build_csr(mask):
    """mask: [G, T] bool. nonzero 的输出长度要等算完才知道, 会让 host 和 GPU 同步一次."""
    G, T = mask.shape
    pairs = mask.nonzero()  # [nnz, 2], 每行是 (池, 股票), 已经按池排好序
    pool_ids, stock_ids = pairs[:, 0], pairs[:, 1]
    g_row_ptr = row_offsets(pool_ids, G)  # 池 -> 成员股票
    g_col = stock_ids.to(torch.int32)
    sorted_stock, order = torch.sort(stock_ids, stable=True)  # 按股票重新排序, 得到 股票 -> 所属的池
    t_row_ptr = row_offsets(sorted_stock, T)
    t_col = pool_ids[order].to(torch.int32)
    return g_row_ptr, g_col, t_row_ptr, t_col


_csr_cache = {}  # 真实实现是 LRU, 最多 16 项


def get_csr(mask):
    """成员表很少变, CSR 按张量的身份缓存. 只用地址做 key 不安全: 旧 mask 释放后, 同一块显存可能分给新 mask."""
    root = mask._base if mask._base is not None else mask  # 每次传进来的可能是新的视图对象, 认它的根张量
    key = (id(root), mask.data_ptr(), tuple(mask.shape), tuple(mask.stride()), str(mask.device), root._version)
    hit = _csr_cache.get(key)
    if hit is not None and hit[0]() is root:  # 弱引用确认根张量还是同一个对象
        return hit[1]
    csr = build_csr(mask)
    _csr_cache[key] = (weakref.ref(root), csr)
    return csr


# ---------------------------------------------------------------------------
# kernel
# ---------------------------------------------------------------------------


@triton.jit
def csr_nanmean_kernel(
    src_ptr,  # [n_src, F] float32
    row_ptr,  # [n_rows + 1] int32
    col_ptr,  # [nnz] int32, 每个成员在 src 里的行号
    out_ptr,  # [n_rows, F] float32
    F,
    BLOCK_K: tl.constexpr,
    BLOCK_F: tl.constexpr,
):
    row = tl.program_id(0)  # CSR 的第几行 (第 1 步是池, 第 2 步是股票)
    offs_f = tl.program_id(1) * BLOCK_F + tl.arange(0, BLOCK_F)  # 的这 BLOCK_F 列特征
    fmask = offs_f < F
    start = tl.load(row_ptr + row)
    end = tl.load(row_ptr + row + 1)
    total = tl.zeros([BLOCK_F], dtype=tl.float32)
    count = tl.zeros([BLOCK_F], dtype=tl.float32)
    for k0 in range(start, end, BLOCK_K):  # 只遍历成员, 每次 BLOCK_K 个
        offs_k = k0 + tl.arange(0, BLOCK_K)
        kmask = offs_k < end
        src_row = tl.load(col_ptr + offs_k, mask=kmask, other=0).to(tl.int64)  # 这几个成员的行号, 是跳着的
        # [BLOCK_K, BLOCK_F]: 每个成员读同一行里连续的 BLOCK_F 列, 访存是合并的
        x = tl.load(
            src_ptr + src_row[:, None] * F + offs_f[None, :], mask=kmask[:, None] & fmask[None, :], other=float("nan")
        )
        valid = x == x
        total += tl.sum(tl.where(valid, x, 0.0), axis=0)
        count += tl.sum(valid.to(tl.float32), axis=0)
    tl.store(out_ptr + row.to(tl.int64) * F + offs_f, total / count, mask=fmask)  # 没有有效值时 0 / 0 = NaN


def pool_avg(feat, mask):
    T, F = feat.shape
    G = mask.shape[0]
    g_row_ptr, g_col, t_row_ptr, t_col = get_csr(mask)
    pool_mean = torch.empty(G, F, dtype=torch.float32, device=feat.device)
    csr_nanmean_kernel[(G, triton.cdiv(F, 128))](feat, g_row_ptr, g_col, pool_mean, F, BLOCK_K=16, BLOCK_F=128)
    out = torch.empty(T, F, dtype=torch.float32, device=feat.device)
    csr_nanmean_kernel[(T, triton.cdiv(F, 128))](pool_mean, t_row_ptr, t_col, out, F, BLOCK_K=16, BLOCK_F=128)
    return out


def chan_merge(na, mean_a, m2_a, nb, mean_b, m2_b):
    """合并两段的 (个数, 均值, 偏差平方和), 不用回头再读数据. 大池切段, 按列 z-score 合并各段都用它."""
    n = na + nb
    delta = mean_b - mean_a
    return n, mean_a + delta * nb / n, m2_a + m2_b + delta * delta * na * nb / n


if __name__ == "__main__":
    # 合并公式的检查
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(300), rng.standard_normal(500) + 2
    n, mean, m2 = chan_merge(len(a), a.mean(), ((a - a.mean()) ** 2).sum(), len(b), b.mean(), ((b - b.mean()) ** 2).sum())
    ab = np.concatenate([a, b])
    assert np.isclose(mean, ab.mean()) and np.isclose(m2 / (n - 1), ab.var(ddof=1))

    # 小规模和稠密写法对比 (稠密写法的中间张量是 G x T x F)
    torch.manual_seed(0)
    G, T, F = 300, 2000, 64
    feat = torch.randn(T, F, device="cuda")
    feat[torch.rand_like(feat) < 0.05] = float("nan")
    mask = torch.rand(G, T, device="cuda") < 0.02
    torch.testing.assert_close(eager_dense(feat, mask), pool_avg(feat, mask), rtol=1e-5, atol=1e-5, equal_nan=True)
    print("结果一致")
    report(f"G={G}, T={T}, F={F}, 密度 2%", eager_dense, pool_avg, feat, mask)
