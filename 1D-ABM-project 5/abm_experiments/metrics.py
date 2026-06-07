"""
Stylized-fact and outcome metrics for the 1D ABM shock experiments.

Every statistic the paper reports comes from one of the functions below, computed on
price/return series produced by simulations run in this session. Nothing here fabricates
data: the functions only transform real simulated series.

Definitions
-----------
* log return            r_t = ln(p_t / p_{t-1})
* rolling volatility     rolling standard deviation of log returns
* excess kurtosis        Fisher kurtosis (0 for a Gaussian)
* Hill tail exponent     alpha_hat = 1 / [ (1/k) sum_{i=1..k} ln X_(i) - ln X_(k+1) ]
                         on the upper order statistics of |returns|
* volatility clustering  autocorrelation of |returns| (and squared returns), vs raw returns
* reversion / recovery   iterations until |price - fundamental|/fundamental stays <= tol
"""
from __future__ import annotations

import numpy as np
from scipy import stats

try:
    from statsmodels.tsa.stattools import acf as _sm_acf
except Exception:  # pragma: no cover - statsmodels always present per requirements
    _sm_acf = None


# --------------------------------------------------------------------------- returns

def log_returns(prices) -> np.ndarray:
    """Log returns r_t = ln(p_t / p_{t-1}); length len(prices) - 1.

    Non-positive prices (which the order-book model does not normally produce) are
    guarded by masking the offending steps to 0 so the series stays finite.
    """
    p = np.asarray(prices, dtype=float)
    if p.size < 2:
        return np.array([])
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.log(p[1:] / p[:-1])
    r[~np.isfinite(r)] = 0.0
    return r


def simple_returns(prices) -> np.ndarray:
    p = np.asarray(prices, dtype=float)
    if p.size < 2:
        return np.array([])
    prev = p[:-1]
    r = np.where(prev != 0, (p[1:] - prev) / prev, 0.0)
    return r


def rolling_volatility(returns, window: int) -> np.ndarray:
    """Rolling standard deviation of returns. result[i] uses returns[i-window+1 : i+1];
    the first window-1 entries are NaN. ddof=1 (sample std)."""
    r = np.asarray(returns, dtype=float)
    n = r.size
    out = np.full(n, np.nan)
    for i in range(window - 1, n):
        w = r[i - window + 1: i + 1]
        out[i] = np.std(w, ddof=1) if w.size > 1 else np.nan
    return out


def realized_volatility(returns) -> float:
    """Standard deviation of the (log) returns over the whole series, ddof=1."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    return float(np.std(r, ddof=1)) if r.size > 1 else np.nan


# ----------------------------------------------------------------- fat tails / shape

def excess_kurtosis(returns) -> float:
    """Fisher (excess) kurtosis: 0 for a Gaussian, > 0 for fat tails."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 4:
        return np.nan
    return float(stats.kurtosis(r, fisher=True, bias=False))


def skewness(returns) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < 3:
        return np.nan
    return float(stats.skew(r, bias=False))


def hill_estimator(data, tail_fraction: float = 0.05):
    """Hill estimator of the tail index alpha on the upper tail of |data|.

    Returns (alpha_hat, k, std_error) where k is the number of upper order statistics
    used and the asymptotic standard error is alpha_hat / sqrt(k). A heavier tail gives
    a smaller alpha; empirical financial returns sit around alpha ~ 3.
    """
    x = np.abs(np.asarray(data, dtype=float))
    x = x[np.isfinite(x)]
    x = x[x > 0]
    if x.size < 10:
        return np.nan, 0, np.nan
    x = np.sort(x)[::-1]  # descending order statistics
    n = x.size
    k = int(round(tail_fraction * n))
    k = max(2, min(k, n - 1))
    threshold = x[k]  # (k+1)-th largest value
    if threshold <= 0:
        return np.nan, k, np.nan
    h = np.mean(np.log(x[:k])) - np.log(threshold)
    if h <= 0:
        return np.nan, k, np.nan
    alpha = 1.0 / h
    se = alpha / np.sqrt(k)
    return float(alpha), int(k), float(se)


def hill_sensitivity(data, tail_fractions) -> dict:
    """Hill alpha across several tail fractions (Phase-3 sensitivity check)."""
    out = {}
    for f in tail_fractions:
        alpha, k, se = hill_estimator(data, f)
        out[f] = {'alpha': alpha, 'k': k, 'se': se}
    return out


# ----------------------------------------------------------- volatility clustering

def autocorrelation(x, nlags: int = 40) -> np.ndarray:
    """ACF for lags 1..nlags (lag 0 dropped). Uses statsmodels when available."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size <= nlags + 1:
        nlags = max(1, x.size - 2)
    if _sm_acf is not None:
        vals = _sm_acf(x, nlags=nlags, fft=True)
        return np.asarray(vals[1:])
    # manual fallback
    x = x - x.mean()
    var = np.dot(x, x)
    return np.array([np.dot(x[:-k], x[k:]) / var for k in range(1, nlags + 1)])


def acf_confidence_band(n: int, conf: float = 0.95) -> float:
    """Approximate ACF white-noise confidence half-width: z_{conf} / sqrt(n)."""
    z = stats.norm.ppf(0.5 + conf / 2.0)
    return float(z / np.sqrt(n))


def clustering_score(returns, nlags: int = 20) -> dict:
    """Mean ACF of |returns| and squared returns over lags 1..nlags, with the raw-return
    ACF as a control. Large positive abs/sq values with ~0 raw values = volatility
    clustering with little linear return predictability."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < nlags + 5:
        return {'abs_acf_mean': np.nan, 'sq_acf_mean': np.nan, 'raw_acf_mean': np.nan,
                'abs_acf_lag1': np.nan, 'raw_acf_lag1': np.nan}
    abs_acf = autocorrelation(np.abs(r), nlags)
    sq_acf = autocorrelation(r ** 2, nlags)
    raw_acf = autocorrelation(r, nlags)
    return {
        'abs_acf_mean': float(np.mean(abs_acf)),
        'sq_acf_mean': float(np.mean(sq_acf)),
        'raw_acf_mean': float(np.mean(raw_acf)),
        'abs_acf_lag1': float(abs_acf[0]),
        'raw_acf_lag1': float(raw_acf[0]),
    }


# ------------------------------------------------------------------- event windows

def price_jump(prices, it: int, window: int = 5):
    """Price-jump size around a shock at iteration ``it``.

    Returns a dict with the immediate single-step change (prices[it]-prices[it-1],
    relevant for instantaneous shocks) and the level shift from the pre-shock window
    mean to the post-shock window mean (robust for gradual shocks):
        level_jump   = mean(prices[it : it+window]) - mean(prices[it-window : it])
        log_jump     = ln(mean_post / mean_pre)
    """
    p = np.asarray(prices, dtype=float)
    n = p.size
    if it is None or it <= 0 or it >= n:
        return {'step_jump': np.nan, 'rel_step_jump': np.nan,
                'level_jump': np.nan, 'log_jump': np.nan}
    pre = p[max(0, it - window): it]
    post = p[it: min(n, it + window)]
    pre_mean = float(np.mean(pre)) if pre.size else np.nan
    post_mean = float(np.mean(post)) if post.size else np.nan
    step = p[it] - p[it - 1]
    return {
        'step_jump': float(step),
        'rel_step_jump': float(step / p[it - 1]) if p[it - 1] else np.nan,
        'level_jump': post_mean - pre_mean,
        'log_jump': float(np.log(post_mean / pre_mean)) if pre_mean and post_mean > 0 else np.nan,
    }


def event_window_volatility(returns, it: int, pre: int = 20, post: int = 20):
    """Volatility (std of log returns) in the pre-shock, immediately-after and later
    windows around a shock at iteration ``it`` (indexing on the returns series).

    Windows: pre = returns[it-pre : it]; immediate = returns[it : it+post];
    later = returns[it+post : it+2*post]."""
    r = np.asarray(returns, dtype=float)
    n = r.size
    if it is None or it <= 0 or it >= n:
        return {'pre': np.nan, 'immediate': np.nan, 'later': np.nan}

    def _std(a):
        a = a[np.isfinite(a)]
        return float(np.std(a, ddof=1)) if a.size > 1 else np.nan

    return {
        'pre': _std(r[max(0, it - pre): it]),
        'immediate': _std(r[it: min(n, it + post)]),
        'later': _std(r[min(n, it + post): min(n, it + 2 * post)]),
    }


# ---------------------------------------------------- reversion to fundamental (H2)

def relative_gap(prices, fundamentals) -> np.ndarray:
    """|price - fundamental| / |fundamental| per iteration."""
    p = np.asarray(prices, dtype=float)
    f = np.asarray(fundamentals, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        g = np.abs(p - f) / np.abs(f)
    g[~np.isfinite(g)] = np.nan
    return g


def recovery_time(prices, fundamentals, start: int, tol: float = 0.03, sustain: int = 5):
    """Iterations after ``start`` until the relative gap to the fundamental stays
    <= ``tol`` for ``sustain`` consecutive iterations. NaN if it never does."""
    if start is None:
        return np.nan
    g = relative_gap(prices, fundamentals)
    n = g.size
    if start >= n:
        return np.nan
    for idx in range(start, n - sustain + 1):
        w = g[idx: idx + sustain]
        if np.all(np.isfinite(w)) and np.all(w <= tol):
            return int(idx - start)
    return np.nan


def reversion_half_life(prices, fundamentals, start: int, horizon: int = 120):
    """Half-life of mean reversion after a shock, from an exponential fit of the
    absolute price-fundamental gap g_t = g_0 * exp(-lambda * t) over [start, start+horizon].
    Returns (half_life, lambda). Half-life = ln(2)/lambda. NaN if no decay is detected."""
    p = np.asarray(prices, dtype=float)
    f = np.asarray(fundamentals, dtype=float)
    n = p.size
    if start is None or start >= n - 5:
        return np.nan, np.nan
    end = min(n, start + horizon)
    gap = np.abs(p[start:end] - f[start:end])
    t = np.arange(gap.size, dtype=float)
    mask = gap > 1e-9
    if mask.sum() < 5:
        return np.nan, np.nan
    # linear fit on log gap: ln g = ln g0 - lambda t
    coef = np.polyfit(t[mask], np.log(gap[mask]), 1)
    lam = -coef[0]
    if lam <= 0:
        return np.nan, float(lam)
    return float(np.log(2) / lam), float(lam)


# --------------------------------------------------------------------- aggregation

def mean_ci(values, conf: float = 0.95):
    """Mean and half-width of a normal-approx confidence interval (z * sd / sqrt(n))."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    n = a.size
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    mean = float(np.mean(a))
    if n == 1:
        return mean, 0.0, np.nan, 1
    sd = float(np.std(a, ddof=1))
    se = sd / np.sqrt(n)
    z = stats.norm.ppf(0.5 + conf / 2.0)
    return mean, float(z * se), float(se), int(n)
