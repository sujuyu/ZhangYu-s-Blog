"""文中的数值例子, 全部在 CPU 上用 numpy 复现: python numeric_demos.py

np.cumsum 是严格逐个累加的, 用它模拟 kernel 里 "一个累加器从头加到尾" 的写法;
np.sum 内部是分块的 pairwise 求和, 不是顺序累加, 下面需要顺序累加的地方都不用它.
"""

import numpy as np

f16, f32, f64 = np.float16, np.float32, np.float64


def sample():
    """5000 个数, 均值 1, 标准差 3e-5: 数值本身不小, 彼此之间的差别很小."""
    return (1.0 + 3e-5 * np.random.default_rng(0).standard_normal(5000)).astype(f32)


def seq_sum(x, dtype=f32):
    """从头到尾顺序累加, 累加器类型为 dtype."""
    return np.cumsum(x, dtype=dtype)[-1]


def kahan_sum(x):
    total, comp = f32(0), f32(0)
    for v in x:
        y = v + comp  # 把上一次丢掉的零头加回来
        t = total + y
        comp = y - (t - total)  # 这一次丢掉的零头
        total = t
    return total


def two_pass_var(x, sum_fn, corrected):
    """两遍法求总体方差, 全程 FP32. corrected 时减去 (Σd)²/n, 抵消均值本身的误差."""
    n = f32(x.size)
    d = x - sum_fn(x) / n
    m2 = sum_fn(d * d)
    if corrected:
        ds = sum_fn(d)
        m2 = m2 - ds * (ds / n)
    return m2 / n


def demo_ulp():
    print("== 1. fp32: 数越大, 相邻两个数的间距越大")
    for v in [1.0, 100.0, 1e4, 1e6, 16777216.0]:
        print(f"  {v:>12g} 附近的间距: {float(np.spacing(f32(v))):.3g}")


def demo_variance():
    print("== 2. 一遍法 vs 两遍法求方差 (5000 个数, 均值 1, 标准差 3e-5)")
    x = sample()
    n = x.size
    ref = np.var(x.astype(f64))  # FP64 参考值

    # 一遍法, FP32 累加: E[x^2] - E[x]^2
    s, sq = seq_sum(x), seq_sum(x * x)
    one_f32 = sq / n - (s / n) ** 2
    # 一遍法, FP64 累加器, 但平方先在 FP32 里算好再累加
    s64, sq64 = seq_sum(x, f64), seq_sum((x * x).astype(f64), f64)
    one_f64 = sq64 / n - (s64 / n) ** 2
    # 两遍法, 全程 FP32: 先求均值, 再累加 (x - mean)^2
    two_f32 = two_pass_var(x, seq_sum, corrected=False)
    two_corr = two_pass_var(x, seq_sum, corrected=True)

    print(f"  参考值 (FP64)          {ref:.6e}")
    rows = [
        ("一遍法 FP32", one_f32),
        ("一遍法 FP64 累加器", one_f64),
        ("两遍法 FP32", two_f32),
        ("修正两遍法 FP32", two_corr),
    ]
    for name, v in rows:
        print(f"  {name:<18} {float(v):+.6e}   相对误差 {abs(float(v) - ref) / ref:.1e}")


def demo_pivot():
    print("== 3. 均值存成一个 fp32 vs 存成 基准 + 偏移 (z-score, 同样的数据)")
    x = sample()
    x64 = x.astype(f64)
    mu, sd = x64.mean(), x64.std()
    z_ref = (x64 - mu) / sd
    sd32 = f32(sd)  # 标准差直接用准确值, 只看均值的影响

    mean32 = f32(mu)  # 均值哪怕算得完全准确, 存成 fp32 也要舍入一次
    z1 = (x - mean32) / sd32

    p = x[0]  # 基准: 直接取一个真实存在的数据
    mo = seq_sum(x - p) / f32(x.size)  # 偏移: (x - p) 的均值, 全程 FP32
    z2 = ((x - p) - mo) / sd32

    print(f"  均值舍入成 fp32 的误差: {abs(f64(mean32) - mu):.1e}, 标准差 {sd:.1e}")
    print(f"  一个 fp32:   z 的最大误差 {np.abs(z1 - z_ref).max():.1e}")
    print(f"  基准 + 偏移: z 的最大误差 {np.abs(z2 - z_ref).max():.1e}")

    print("== 3b. 5000 个 0.1 (常数) 的标准差")
    c = np.full(5000, f32(0.1))
    mean = seq_sum(c) / f32(c.size)
    std_naive = np.sqrt(seq_sum((c - mean) ** 2) / f32(c.size))
    p = c[0]
    mo = seq_sum(c - p) / f32(c.size)
    std_pivot = np.sqrt(seq_sum(((c - p) - mo) ** 2) / f32(c.size))
    print(f"  先求均值: mean = {float(mean):.9f}, std = {float(std_naive):.2e}")
    print(f"  基准取 c[0]: std = {float(std_pivot)}")


def demo_absorb():
    print("== 4. 大数吃小数")
    big = f32(16777216)
    print(f"  16777216 + 1 = {float(big + f32(1)):.0f}")
    n = 10_000_000
    x = np.full(n, f32(0.1))
    exact = n * f64(f32(0.1))  # f32(0.1) 本身就不是 0.1, 参考值按它算
    block_sums = x.reshape(-1, 16).sum(axis=1, dtype=f32)  # 每 16 个一块, 块内两两相加 (树形)
    results = [
        ("顺序累加", seq_sum(x)),
        ("整体树形 (pairwise)", np.sum(x, dtype=f32)),
        ("块内树形 + 块间顺序", seq_sum(block_sums)),
        ("块内树形 + 块间 Kahan", kahan_sum(block_sums)),
    ]
    print(f"  {n} 个 0.1 求和, 准确值 {exact:.4f}")
    for name, v in results:
        print(f"  {name:<20} {float(v):>16.4f}   相对误差 {abs(float(v) - exact) / exact:.1e}")

    print("== 4b. 回到第 2 节的方差: 每一步都换掉以后")
    x = sample()
    ref = np.var(x.astype(f64))
    rows = [
        ("两遍法, 顺序累加", two_pass_var(x, seq_sum, corrected=False)),
        ("修正两遍法, 顺序累加", two_pass_var(x, seq_sum, corrected=True)),
        ("修正两遍法, Kahan 累加", two_pass_var(x, kahan_sum, corrected=True)),
    ]
    for name, v in rows:
        print(f"  {name:<20} 相对误差 {abs(float(v) - ref) / ref:.1e}")


def demo_compare():
    print("== 5. float32 数据和 float64 阈值比较")
    x = f32(0.1)
    p = f64(x) + 1e-12  # 阈值比 x 稍大一点点
    p_near = f32(p)  # 就近舍入到 fp32, 正好等于 x
    p_up = p_near if f64(p_near) >= p else np.nextafter(p_near, f32(np.inf))  # 向上取整
    print(f"  x < p (按 float64 比): {bool(f64(x) < p)}")
    print(f"  x < 就近舍入的 p:      {bool(x < p_near)}")
    print(f"  x < 向上取整的 p:      {bool(x < p_up)}")


def to_tf32(a):
    """模拟 TF32: fp32 只保留 10 位尾数 (就近舍入, 平局不做向偶处理, 示意用)."""
    b = a.astype(f32).view(np.uint32)
    return ((b + np.uint32(0x1000)) & np.uint32(0xFFFFE000)).view(f32)


def to_bf16(a):
    b = a.astype(f32).view(np.uint32)
    return ((b + np.uint32(0x8000)) & np.uint32(0xFFFF0000)).view(f32)


def demo_scale():
    print("== 6. 乘 2 的幂再转 fp16 (y = X @ W, 沿 K 求和)")
    rng = np.random.default_rng(1)
    b, k, o = 256, 4096, 256
    x = rng.standard_normal((b, k)).astype(f32)
    x[rng.random((b, k)) < 1e-3] *= 1e5  # 少量离群值, 超出 fp16 上限 65504
    w = (rng.standard_normal((k, o)) / np.sqrt(k)).astype(f32)
    ref = x.astype(f64) @ w.astype(f64)

    def err(y):
        return np.linalg.norm(y.astype(f64) - ref) / np.linalg.norm(ref)

    with np.errstate(over="ignore", invalid="ignore"):
        y_fp16 = x.astype(f16).astype(f32) @ w.astype(f16).astype(f32)
    y_tf32 = to_tf32(x) @ to_tf32(w)
    y_bf16 = to_bf16(x) @ to_bf16(w)
    # 每行一个 2 的幂系数 (沿求和方向 K 不变), 让行最大值落进 (2^14, 2^15]
    s = np.exp2(15.0 - np.ceil(np.log2(np.abs(x).max(axis=1, keepdims=True)))).astype(f32)
    y_scaled = ((x * s).astype(f16).astype(f32) @ w.astype(f16).astype(f32)) / s

    print(f"  |x| 最大值 {np.abs(x).max():.1e}")
    print(f"  直接转 fp16: 输出里有 {np.count_nonzero(~np.isfinite(y_fp16))} 个 inf/nan")
    for name, y in [("TF32", y_tf32), ("bf16", y_bf16), ("fp16 + 2 的幂缩放", y_scaled)]:
        print(f"  {name:<18} 相对 L2 误差 {err(y):.2e}")


if __name__ == "__main__":
    demo_ulp()
    demo_variance()
    demo_pivot()
    demo_absorb()
    demo_compare()
    demo_scale()
