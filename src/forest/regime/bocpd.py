"""Bayesian Online Changepoint Detection (Adams and MacKay, 2007), strictly online.

Observations are daily log returns, modelled within each regime as Gaussian with
unknown mean and variance under a Normal-Inverse-Gamma prior, so the predictive of
the next return is a Student t. The hazard is constant: a new regime starts on any
day with probability 1 / expected_run_days.

After the return of day t is seen, the run length l (number of returns in the current
regime, today's included) has posterior p(l | x_1..x_t). A new regime contains only
today's return (l = 1); otherwise the regime of yesterday grows by one day.

Everything reported for day t uses only x_1..x_t. Run lengths beyond `max_run_length`
are merged into the last bin, which then keeps the statistics of the most recent
`max_run_length` returns: it only bounds the cost, it never looks ahead.

The loop runs over days, while run lengths and series (one column per series, e.g.
one per stock) are vectorized with numpy: one index over 18 years takes well under a
second on a laptop CPU, no GPU needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

LOG_PI = math.log(math.pi)


@dataclass(frozen=True)
class BocpdParams:
    expected_run_days: float  # constant hazard H = 1 / expected_run_days
    max_run_length: int  # run lengths above this are merged into the last bin
    prior_mean: float  # mu0: prior mean of the daily return
    prior_kappa: float  # kappa0: pseudo-observations behind mu0
    prior_alpha: float  # alpha0 > 1: shape of the inverse-gamma prior on the variance
    prior_daily_vol: float  # prior expected daily volatility: E[sigma^2] = vol^2
    recent_days: int = 20  # run lengths counted as "regime started recently"

    @property
    def hazard(self) -> float:
        return 1.0 / self.expected_run_days

    @property
    def prior_beta(self) -> float:
        # E[sigma^2] = beta0 / (alpha0 - 1) = prior_daily_vol^2
        return self.prior_daily_vol**2 * (self.prior_alpha - 1)

    def validate(self) -> None:
        errors = []
        if self.expected_run_days <= 1:
            errors.append("expected_run_days must be > 1")
        if self.max_run_length < 2:
            errors.append("max_run_length must be >= 2")
        if self.prior_kappa <= 0:
            errors.append("prior kappa must be > 0")
        if self.prior_alpha <= 1:
            errors.append("prior alpha must be > 1 (finite expected variance)")
        if self.prior_daily_vol <= 0:
            errors.append("prior daily_vol must be > 0")
        if not 1 <= self.recent_days <= self.max_run_length:
            errors.append("recent_days must be in [1, max_run_length]")
        if errors:
            raise ValueError("; ".join(errors))


@dataclass
class BocpdResult:
    """Summaries of the run-length posterior after each day's return.

    Arrays have the shape of the input: (days,) for one series, (days, series) for many.
    Days before a series' first return are NaN.
    """

    regime_mean: np.ndarray  # posterior mean of the current regime's mean daily return
    regime_vol: np.ndarray  # sqrt of the posterior mean of the current regime's variance
    expected_run: np.ndarray  # E[l]: expected days since the regime started
    map_run: np.ndarray  # most probable run length
    p_recent: np.ndarray  # P(l <= recent_days): the regime started recently
    p_new: np.ndarray  # P(l = 1): a new regime started today


def _student_t_logpdf(x, mu, beta, kappa, alpha, lgamma_term):
    """Predictive log density of x under the NIG posterior (mu, kappa, alpha, beta).

    Student t with 2 alpha degrees of freedom, location mu and scale^2 =
    beta (kappa + 1) / (alpha kappa). `lgamma_term` = lgamma(alpha + 1/2) - lgamma(alpha).
    """
    nu = 2.0 * alpha
    scale2 = beta * (kappa + 1.0) / (alpha * kappa)
    z = (x - mu) ** 2 / (nu * scale2)
    return lgamma_term - 0.5 * (np.log(nu * scale2) + LOG_PI) - (alpha + 0.5) * np.log1p(z)


def bocpd(x: np.ndarray, params: BocpdParams) -> BocpdResult:
    """Run BOCPD on one series (days,) or many (days, series). NaN = no observation:
    that series' state is left unchanged and its outputs repeat the previous day."""
    params.validate()
    x = np.asarray(x, dtype=float)
    one = x.ndim == 1
    obs = x[:, None] if one else x
    n_days, n_series = obs.shape
    R = params.max_run_length

    # Bin k holds run length l = k + 1, so kappa and alpha depend only on k.
    run = np.arange(1, R + 1, dtype=float)
    kappa = params.prior_kappa + run
    alpha = params.prior_alpha + run / 2.0
    lg = np.array([math.lgamma(a + 0.5) - math.lgamma(a) for a in alpha])
    var_factor = 1.0 / (alpha - 1.0)  # E[sigma^2] = beta / (alpha - 1)
    mu0, k0, a0, b0 = params.prior_mean, params.prior_kappa, params.prior_alpha, params.prior_beta
    lg0 = math.lgamma(a0 + 0.5) - math.lgamma(a0)
    log_h, log_1mh = math.log(params.hazard), math.log1p(-params.hazard)
    recent = params.recent_days

    log_r = np.full((n_series, R), -np.inf)
    mu = np.full((n_series, R), mu0)
    beta = np.full((n_series, R), b0)
    started = np.zeros(n_series, dtype=bool)
    width = 0  # bins that can hold mass in any series

    out = {
        name: np.full((n_days, n_series), np.nan)
        for name in ("regime_mean", "regime_vol", "expected_run", "map_run", "p_recent", "p_new")
    }
    last = {name: np.full(n_series, np.nan) for name in out}

    for t in range(n_days):
        xt = obs[t]
        valid = np.isfinite(xt)
        if valid.any():
            width = min(width + 1, R)
            w = width
            xv = np.where(valid, xt, 0.0)[:, None]
            m, b, lr = mu[:, :w], beta[:, :w], log_r[:, :w]

            # Predictive of today's return under each run length of yesterday (bins 0..w-2,
            # the last bin w-1 too when it is the merged one) and under a new regime.
            lp = _student_t_logpdf(xv, m, b, kappa[:w], alpha[:w], lg[:w])
            lp0 = _student_t_logpdf(xv[:, 0], mu0, b0, k0, a0, lg0)

            growth = lr + lp + log_1mh
            new_lr = np.empty_like(lr)
            new_lr[:, 0] = np.where(started, log_h, 0.0) + lp0
            new_lr[:, 1:] = growth[:, :-1]
            if width == R:  # merged tail: the longest regime keeps growing in place
                new_lr[:, -1] = np.logaddexp(growth[:, -2], growth[:, -1])
            top = new_lr.max(axis=1, keepdims=True)
            new_lr -= top + np.log(np.exp(new_lr - top).sum(axis=1, keepdims=True))

            # Conjugate update: bin k today = bin k-1 yesterday plus today's return.
            k_prev = np.r_[k0, kappa[: w - 1]]
            m_prev = np.concatenate([np.full((n_series, 1), mu0), m[:, : w - 1]], axis=1)
            b_prev = np.concatenate([np.full((n_series, 1), b0), b[:, : w - 1]], axis=1)
            new_mu = (k_prev * m_prev + xv) / (k_prev + 1.0)
            new_beta = b_prev + k_prev * (xv - m_prev) ** 2 / (2.0 * (k_prev + 1.0))

            v = valid[:, None]
            log_r[:, :w] = np.where(v, new_lr, lr)
            mu[:, :w] = np.where(v, new_mu, m)
            beta[:, :w] = np.where(v, new_beta, b)
            started |= valid

            prob = np.exp(log_r[:, :w])
            mean = (prob * mu[:, :w]).sum(axis=1)
            var = (prob * beta[:, :w] * var_factor[:w]).sum(axis=1)
            stats = {
                "regime_mean": mean,
                "regime_vol": np.sqrt(var),
                "expected_run": prob @ run[:w],
                "map_run": prob.argmax(axis=1) + 1.0,
                "p_recent": prob[:, : min(recent, w)].sum(axis=1),
                "p_new": prob[:, 0],
            }
            for name, value in stats.items():
                last[name] = np.where(valid, value, last[name])
        for name in out:
            out[name][t] = last[name]

    if one:
        out = {name: a[:, 0] for name, a in out.items()}
    return BocpdResult(**out)
