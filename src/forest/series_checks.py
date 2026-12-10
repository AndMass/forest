"""Statistics for the time-series checks of increment 37 (docs/serie-storiche.md) that no
library provides as such: tail index, long memory, fractional differencing, breaks in the
variance, Newey-West errors, the market share of a panel's variance, the noise band of a
correlation matrix and the persistence of a ranking. numpy and pandas only, so the CI can
test them; scripts/check_time_series.py uses them next to statsmodels and arch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def hill_index(x: np.ndarray, share: float = 0.05) -> float:
    """Hill estimator of the tail index of the positive values of `x`, from their largest
    `share` (at least 10). On daily returns 5% of the positive values is about 2.5% of all."""
    x = np.sort(x[x > 0])[::-1]
    k = min(max(int(share * len(x)), 10), len(x) - 1)
    return float(1.0 / np.mean(np.log(x[:k] / x[k])))


def gph(x: np.ndarray, power: float = 0.5) -> float:
    """Geweke and Porter-Hudak estimate of the memory parameter d: regression of the log
    periodogram on log(4 sin^2(lambda/2)) over the first n**power Fourier frequencies."""
    n = len(x)
    m = int(n**power)
    f = np.fft.fft(x - x.mean())
    lam = 2 * np.pi * np.arange(1, m + 1) / n
    periodogram = np.abs(f[1 : m + 1]) ** 2 / (2 * np.pi * n)
    slope = np.polyfit(np.log(4 * np.sin(lam / 2) ** 2), np.log(periodogram), 1)[0]
    return float(-slope)


def ffd_weights(d: float, threshold: float = 1e-4, max_len: int = 3000) -> np.ndarray:
    """Weights of (1 - L)^d, cut where they fall below `threshold` (fixed-width window
    fractional differencing, Lopez de Prado 2018, chapter 5)."""
    w = [1.0]
    for k in range(1, max_len):
        nxt = -w[-1] * (d - k + 1) / k
        if abs(nxt) < threshold:
            break
        w.append(nxt)
    return np.array(w)


def ffd(x: np.ndarray, d: float, threshold: float = 1e-4) -> np.ndarray:
    """Fractionally differenced series: one value for each day with a full window."""
    return np.convolve(x, ffd_weights(d, threshold), mode="valid")


def newey_west_t(x: pd.Series | np.ndarray, lags: int) -> float:
    """t statistic of the mean of `x` with the Newey-West (Bartlett) long-run variance."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n))


def kappa2_breaks(x: np.ndarray, min_segment: int = 60, critical: float = 1.405) -> list[int]:
    """Breaks in the unconditional variance of a zero-mean series, by binary segmentation
    with the kappa-2 test of Sanso, Arago and Carrion (2004): the CUSUM of the squares
    divided by a Bartlett long-run variance of the squares, so fat tails and GARCH do not
    make breaks. The default 1.405 is the 5% critical value used in increment 37; the
    asymptotic one, the 95% quantile of the largest absolute value of a Brownian bridge, is
    1.358. Returns the first index of each new segment, in order."""

    def best(seg: np.ndarray) -> tuple[float, int]:
        t = len(seg)
        a = seg**2
        c = np.cumsum(a)
        g = (c - np.arange(1, t + 1) / t * c[-1]) / np.sqrt(t)
        e = a - a.mean()
        m = int(4 * (t / 100) ** 0.25)
        omega = e @ e / t
        for j in range(1, m + 1):
            omega += 2 * (1 - j / (m + 1)) * (e[j:] @ e[:-j]) / t
        stat = np.abs(g) / np.sqrt(omega)
        stat[:min_segment] = 0
        stat[-min_segment:] = 0
        i = int(np.argmax(stat))
        return float(stat[i]), i

    breaks, todo = [], [(0, len(x))]
    while todo:
        a, b = todo.pop()
        if b - a < 2 * min_segment:
            continue
        stat, i = best(x[a:b])
        if stat > critical:
            breaks.append(a + i + 1)
            todo += [(a, a + i + 1), (a + i + 1, b)]
    return sorted(breaks)


def market_share(y: pd.DataFrame, mask: pd.DataFrame) -> float:
    """Share of the pooled variance of `y` (dates x stocks, where `mask`) that is the mean
    of each day, common to every stock: the part that does not change a day's ranking."""
    v = y.where(mask & y.notna())
    day_mean = v.mean(axis=1)
    count = v.count(axis=1)
    grand = np.nansum(v.to_numpy()) / count.sum()
    between = float((count * (day_mean - grand) ** 2).sum())
    total = float(np.nansum((v.to_numpy() - grand) ** 2))
    return between / total


def eigen_stats(returns: pd.DataFrame) -> dict:
    """Correlation structure of complete columns (dates x stocks): mean correlation, share
    of the first eigenvalue, eigenvalues above the Marchenko-Pastur noise edge
    (1 + sqrt(N/T))^2, the number of independent bets N / (1 + (N - 1) mean corr) and the
    effective number of dimensions N^2 / sum(eigenvalue^2), about N / (1 + N/T) for noise.
    The bets formula assumes one common correlation: it does not apply once the mean of
    each day is removed, which makes the mean correlation -1/(N - 1) by construction."""
    t, n = returns.shape
    c = np.corrcoef(returns.to_numpy().T)
    ev = np.sort(np.linalg.eigvalsh(c))[::-1]
    edge = (1 + np.sqrt(n / t)) ** 2
    mean_corr = float(c[np.triu_indices(n, 1)].mean())
    return {
        "N": n,
        "T": t,
        "mean_corr": mean_corr,
        "pc1_share": float(ev[0] / n),
        "above_noise": int((ev > edge).sum()),
        "noise_edge": float(edge),
        "independent_bets": float(n / (1 + (n - 1) * mean_corr)),
        "effective_n": float(n**2 / np.sum(ev**2)),
        "effective_n_noise": float(n / (1 + n / t)),
    }


def rank_persistence(signal: pd.DataFrame, mask: pd.DataFrame, lag: int) -> float:
    """Mean over days of the rank correlation across stocks between a signal and the same
    signal `lag` days before, each where `mask` held on its day."""
    now = signal.where(mask).rank(axis=1)
    before = signal.shift(lag).where(mask.shift(lag, fill_value=False)).rank(axis=1)
    return float(now.corrwith(before, axis=1).dropna().mean())
