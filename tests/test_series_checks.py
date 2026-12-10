import numpy as np
import pandas as pd

from forest.series_checks import (
    eigen_stats,
    ffd,
    ffd_weights,
    gph,
    hill_index,
    kappa2_breaks,
    market_share,
    newey_west_t,
    rank_persistence,
)

RNG = np.random.default_rng(0)


def test_hill_recovers_the_tail_index_of_a_pareto_sample():
    for alpha in (2.0, 3.0, 4.0):
        x = RNG.pareto(alpha, 200_000) + 1  # P(X > x) = x^-alpha for x >= 1
        assert abs(hill_index(x) - alpha) < 0.1 * alpha


def test_hill_reads_only_the_positive_values():
    x = RNG.pareto(3.0, 100_000) + 1
    assert hill_index(np.concatenate([x, -x])) == hill_index(x)


def fractional_noise(d: float, n: int) -> np.ndarray:
    """(1 - L)^-d applied to white noise, with the MA weights cut at 5,000 lags."""
    k = np.arange(1, 5000)
    psi = np.concatenate([[1.0], np.cumprod((k - 1 + d) / k)])
    e = RNG.standard_normal(n + len(psi))
    return np.convolve(e, psi, mode="valid")[:n]


def test_gph_finds_no_memory_in_white_noise_and_the_memory_of_fractional_noise():
    assert abs(gph(RNG.standard_normal(20_000))) < 0.1
    assert abs(gph(fractional_noise(0.3, 20_000)) - 0.3) < 0.1


def test_ffd_weights_of_integer_orders_are_the_usual_differences():
    assert np.allclose(ffd_weights(1.0), [1.0, -1.0])
    assert np.allclose(ffd_weights(0.0), [1.0])
    assert np.allclose(ffd_weights(0.5)[:3], [1.0, -0.5, -0.125])


def test_ffd_with_order_one_is_the_first_difference():
    x = np.cumsum(RNG.standard_normal(100))
    assert np.allclose(ffd(x, 1.0), np.diff(x))


def test_newey_west_without_lags_is_the_plain_t_and_shrinks_with_overlap():
    x = RNG.standard_normal(5_000) + 0.05
    plain = x.mean() / (x.std() / np.sqrt(len(x)))
    assert np.isclose(newey_west_t(x, 0), plain)
    overlapping = pd.Series(x).rolling(5).sum().dropna()  # like a 5-day target every day
    naive = overlapping.mean() / (overlapping.std() / np.sqrt(len(overlapping)))
    assert newey_west_t(overlapping, 10) < 0.6 * naive


def test_kappa2_finds_no_break_without_one_and_the_break_where_the_variance_doubles():
    calm = RNG.standard_normal(3_000)
    assert kappa2_breaks(calm) == []
    shifted = np.concatenate([RNG.standard_normal(1_500), 2 * RNG.standard_normal(1_500)])
    breaks = kappa2_breaks(shifted)
    assert len(breaks) == 1 and abs(breaks[0] - 1_500) < 100


def test_kappa2_ignores_volatility_clustering_without_a_break():
    n, omega, alpha, beta = 4_000, 0.05, 0.08, 0.9  # stationary GARCH(1,1)
    x, var = np.empty(n), omega / (1 - alpha - beta)
    for t in range(n):
        x[t] = np.sqrt(var) * RNG.standard_normal()
        var = omega + alpha * x[t] ** 2 + beta * var
    assert len(kappa2_breaks(x)) <= 1


def test_market_share_splits_common_and_individual_variance():
    days, stocks = 2_000, 50
    common = RNG.standard_normal((days, 1))
    own = RNG.standard_normal((days, stocks))
    y = pd.DataFrame(common + own)
    mask = pd.DataFrame(True, index=y.index, columns=y.columns)
    assert abs(market_share(y, mask) - 0.5) < 0.03
    assert market_share(pd.DataFrame(own), mask) < 0.03


def test_eigen_stats_sees_one_factor_and_no_structure_in_noise():
    days, stocks = 1_000, 40
    noise = pd.DataFrame(RNG.standard_normal((days, stocks)))
    stats = eigen_stats(noise)
    assert stats["above_noise"] == 0
    assert abs(stats["effective_n"] / stats["effective_n_noise"] - 1) < 0.05
    factor = pd.DataFrame(RNG.standard_normal((days, 1)) + noise.to_numpy())
    stats = eigen_stats(factor)
    assert stats["above_noise"] == 1
    assert abs(stats["mean_corr"] - 0.5) < 0.05
    assert stats["independent_bets"] < 2.1
    assert stats["effective_n"] < 5


def test_rank_persistence_of_a_fixed_and_of_a_random_signal():
    days, stocks = 100, 30
    mask = pd.DataFrame(True, index=range(days), columns=range(stocks))
    fixed = pd.DataFrame(np.tile(np.arange(stocks, dtype=float), (days, 1)))
    assert np.isclose(rank_persistence(fixed, mask, 5), 1.0)
    noise = pd.DataFrame(RNG.standard_normal((days, stocks)))
    assert abs(rank_persistence(noise, mask, 5)) < 0.1
