"""百分位排名: 两次 argsort 改成一次 argsort + scatter, 纯 torch.

第一次 argsort 得到 order, order[k] 是第 k 小的元素的位置. 要的 rank 是它的逆排列: rank[order[k]] = k + 1.
求逆排列不用再排一次序, 一次 scatter 就行.
"""

import torch

from common import report


def _prepare(x, n_devisor):
    T = x.shape[0]
    nan_mask = x.isnan()
    cnt = (~nan_mask).sum(0, keepdim=True)
    return T, nan_mask | (cnt < T // n_devisor), cnt, x.masked_fill(nan_mask, float("inf"))  # NaN 当 +Inf 排在最后


def eager(x, n_devisor=10):
    T, bad, cnt, xx = _prepare(x, n_devisor)
    rank = xx.argsort(dim=0).argsort(dim=0) + 1
    return (rank / cnt).masked_fill_(bad, float("nan"))


def faster(x, n_devisor=10):
    T, bad, cnt, xx = _prepare(x, n_devisor)
    order = xx.argsort(dim=0)
    ranks = torch.arange(1, T + 1, device=x.device).view(T, 1).expand_as(order)
    rank = torch.empty_like(order).scatter_(0, order, ranks)  # rank[order[k]] = k + 1
    return (rank / cnt).masked_fill_(bad, float("nan"))


if __name__ == "__main__":
    torch.manual_seed(0)
    T, F = 5563, 1397
    x = torch.randn(T, F, device="cuda")
    x[torch.rand_like(x) < 0.05] = float("nan")
    a, b = eager(x), faster(x)
    assert torch.equal(a.isnan(), b.isnan()) and torch.equal(a[~a.isnan()], b[~b.isnan()])
    print("结果逐 bit 一致")
    report(f"T={T}, F={F}", eager, faster, x)
