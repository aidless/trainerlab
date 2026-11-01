"""探索性仿射成本模型、留出误差和配对符号检验；仅依赖标准库。"""
import math
import statistics as stats


def fit_affine(points):
    """OLS: t = intercept + slope * bytes。保留非物理系数以暴露模型失配。"""
    if len(points) < 2 or any(not math.isfinite(x) or not math.isfinite(y)
                              or x < 0 or y <= 0 for x, y in points):
        raise ValueError('need >=2 finite nonnegative byte sizes and positive timings')
    xs, ys = zip(*points)
    mx, my = stats.mean(xs), stats.mean(ys)
    denominator = sum((x - mx) ** 2 for x in xs)
    if denominator == 0:
        raise ValueError('need distinct byte sizes')
    slope = sum((x - mx) * (y - my) for x, y in points) / denominator
    intercept = my - slope * mx
    return dict(intercept_s=intercept, slope_s_per_byte=slope,
                physical_valid=intercept >= 0 and slope >= 0,
                training_min_bytes=min(xs), training_max_bytes=max(xs))


def evaluate(fit, points):
    if not points:
        raise ValueError('empty evaluation set')
    ys = [y for _, y in points]
    residuals = [y - (fit['intercept_s'] + fit['slope_s_per_byte'] * x)
                 for x, y in points]
    sse = sum(r * r for r in residuals)
    variance_sum = sum((y - stats.mean(ys)) ** 2 for y in ys)
    return dict(n=len(points), rmse_s=math.sqrt(sse / len(points)),
                mape=sum(abs(r) / y for r, y in zip(residuals, ys)) / len(ys),
                r2=1 - sse / variance_sum if variance_sum > 0 else None,
                test_variance_s2=variance_sum / len(ys),
                test_range_s=max(ys) - min(ys), residuals_s=residuals)


def summarize(values):
    if len(values) < 2 or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('need >=2 positive finite durations')
    quartiles = stats.quantiles(values, n=4, method='inclusive')
    return dict(n=len(values), median_s=stats.median(values), min_s=min(values),
                max_s=max(values), q25_s=quartiles[0], q75_s=quartiles[2])


def paired_summary(a, b):
    """同round的a-b；精确双侧符号检验。round独立性不足时仅作探索性读数。"""
    if len(a) != len(b) or not a:
        raise ValueError('nonempty paired arrays required')
    differences = [x - y for x, y in zip(a, b)]
    nonzero = [d for d in differences if d != 0]
    n = len(nonzero)
    positive = sum(d > 0 for d in nonzero)
    tail = sum(math.comb(n, k) for k in range(min(positive, n - positive) + 1)) / 2 ** n
    return dict(pairs=len(a), nonzero_pairs=n, positive=positive,
                median_difference_s=stats.median(differences),
                two_sided_p=min(1., 2 * tail), differences_s=differences)


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted = [0.] * len(order)
    running = 0.
    for i, original in enumerate(order):
        running = max(running, min(1., (len(order) - i) * pvalues[original]))
        adjusted[original] = running
    return adjusted
