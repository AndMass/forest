"""Statistical checks behind docs/serie-storiche.md (increment 37): every number of the
document, recomputed from the development data and the LSTM predictions already saved.
No network is trained and the holdout is never read. Under a minute.

Usage:
    uv run python scripts/check_time_series.py
    uv run python scripts/check_time_series.py --out docs/serie-storiche   # as in the PR

Reads data/processed/ through load_development and the LSTM predictions from the open at 5
days, artifacts/models_from_open/lstm/<settings>/h5/ (--lstm when there is more than one).
Writes to --out (default artifacts/reports/time_series/):
- prove.md: each claim of the document with the method and the numbers that prove it;
- per_titolo.csv: the tests of every stock, one row each;
- risultati.json: every number, as computed;
- acf.png, correlazione.png, notte_giorno.png, ic_annuale.png: the charts of the document.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per process: the pool does the rest
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from arch import arch_model  # noqa: E402
from arch.unitroot import VarianceRatio, ZivotAndrews  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch  # noqa: E402
from statsmodels.tsa.stattools import acf, adfuller, kpss  # noqa: E402

from forest.backtest.baselines import momentum_scores  # noqa: E402
from forest.backtest.panel import build_panel, future_price  # noqa: E402
from forest.data.prepare import (  # noqa: E402
    load_development,
    load_development_benchmark,
    load_development_etfs,
)
from forest.features import daily_ic  # noqa: E402
from forest.paths import ARTIFACTS_DIR, HOLDOUT_DIR, PROCESSED_DIR  # noqa: E402
from forest.series_checks import (  # noqa: E402
    eigen_stats,
    ffd,
    gph,
    hill_index,
    kappa2_breaks,
    market_share,
    newey_west_t,
    rank_persistence,
)

warnings.filterwarnings("ignore")  # KPSS p-values outside its table, GARCH start values
MIN_OBS = 1000  # returns needed for the tests of one stock
NW_LAGS = 10  # Newey-West lags for daily ICs of 5-day targets: twice the overlap
SIGNAL_START = "2009-01-01"  # before 2009 almost no stock is tradable (2 years of history)


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(prices / prices.shift(1))


# -- one stock ---------------------------------------------------------------------------------
def min_ffd_d(logp: np.ndarray) -> tuple[float, float]:
    """Smallest d on a 0.05 grid for which the ADF (constant, 1 lag) rejects a unit root at 5%
    on the fractionally differenced log price, and its correlation with the log price."""
    for d in np.round(np.arange(0.0, 1.01, 0.05), 2):
        y = ffd(logp, d) if d > 0 else logp
        if len(y) < 500:
            continue
        if adfuller(y, maxlag=1, regression="c", autolag=None)[1] < 0.05:
            return float(d), float(np.corrcoef(y, logp[-len(y) :])[0, 1]) if d > 0 else 1.0
    return np.nan, np.nan


def stock_tests(job: tuple) -> dict:
    ticker, logp, r, overnight, intraday, turnover, tradable_share = job
    out = {
        "ticker": ticker,
        "n": len(r),
        "median_turnover": turnover,
        "tradable_share": tradable_share,
    }
    out["adf_p_logp_ct"] = adfuller(logp, regression="ct", autolag="AIC")[1]
    out["kpss_p_logp_ct"] = kpss(logp, regression="ct", nlags="auto")[1]
    out["adf_p_ret"] = adfuller(r, regression="c", autolag="AIC")[1]
    out["kpss_p_ret"] = kpss(r, regression="c", nlags="auto")[1]
    out["kpss_p_ret2"] = kpss(r**2, regression="c", nlags="auto")[1]
    out["kpss_p_logabs"] = kpss(np.log(np.abs(r[r != 0])), regression="c", nlags="auto")[1]
    out["mean_ann"] = r.mean() * 252
    out["vol_ann"] = r.std() * np.sqrt(252)
    out["arith_mean_simple_ann"] = np.expm1(r).mean() * 252
    out["skew"] = stats.skew(r)
    out["exkurt"] = stats.kurtosis(r)
    out["jb_p"] = stats.jarque_bera(r).pvalue
    out["zero_share"] = float((r == 0).mean())
    for q in (5, 10, 20):
        m = len(r) // q
        out[f"exkurt_{q}d"] = stats.kurtosis(r[: m * q].reshape(m, q).sum(axis=1))
    out["hill_left"] = hill_index(-r)
    out["hill_right"] = hill_index(r)
    a = acf(r, nlags=5, fft=True)
    for k in range(1, 6):
        out[f"acf_r_{k}"] = a[k]
    out["lb_p_r10"] = acorr_ljungbox(r, lags=[10])["lb_pvalue"].iloc[0]
    vr = VarianceRatio(logp, lags=5, robust=True)
    out["vr5"], out["vr5_p"] = vr.vr, vr.pvalue
    aa = acf(np.abs(r), nlags=250, fft=True)
    for k in (1, 5, 20, 60, 120, 250):
        out[f"acf_abs_{k}"] = aa[k]
    out["lb_p_r2_10"] = acorr_ljungbox(r**2, lags=[10])["lb_pvalue"].iloc[0]
    out["archlm_p5"] = het_arch(r, nlags=5)[1]
    out["gph_abs"] = gph(np.abs(r))
    out["gph_r"] = gph(r)
    res = arch_model(100 * r, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fit(
        disp="off", show_warning=False
    )
    p = res.params
    out.update(g_alpha=p["alpha[1]"], g_gamma=p["gamma[1]"], g_beta=p["beta[1]"], g_nu=p["nu"])
    persistence = p["alpha[1]"] + p["beta[1]"] + p["gamma[1]"] / 2
    out["g_persist"] = persistence
    out["g_halflife"] = np.log(0.5) / np.log(persistence) if 0 < persistence < 1 else np.inf
    z = np.asarray(res.std_resid)
    z = z[np.isfinite(z)]
    out["exkurt_garch_resid"] = stats.kurtosis(z)
    out["hill_left_garch"] = hill_index(-z)
    out["archlm_p5_garch"] = het_arch(z, nlags=5)[1]
    out["ffd_d"], out["ffd_corr"] = min_ffd_d(logp)
    ok = np.isfinite(overnight) & np.isfinite(intraday)
    on, day = overnight[ok], intraday[ok]
    out["on_mean_ann"], out["intra_mean_ann"] = on.mean() * 252, day.mean() * 252
    out["on_var_share"] = on.var() / (on + day).var()
    out["corr_intra_next_on"] = np.corrcoef(day[:-1], on[1:])[0, 1]
    return out


def per_stock(panel) -> pd.DataFrame:
    adj = panel.adj_close
    r_all = log_returns(adj)
    adj_open = panel.open * adj / panel.close
    on_all = np.log(adj_open / adj.shift(1))
    day_all = np.log(panel.close / panel.open)
    turnover = (panel.close * panel.volume).median()
    tradable_share = panel.tradable.mean()
    jobs = []
    for t in adj.columns:
        r = r_all[t].dropna().to_numpy()  # a return across a gap is missing: dropped
        if len(r) < MIN_OBS:
            continue
        jobs.append(
            (
                t,
                np.log(adj[t].dropna()).to_numpy(),
                r,
                on_all[t].to_numpy(),
                day_all[t].to_numpy(),
                float(turnover[t]),
                float(tradable_share[t]),
            )
        )
    with ProcessPoolExecutor() as ex:
        return pd.DataFrame(list(ex.map(stock_tests, jobs, chunksize=4)))


# -- summaries ---------------------------------------------------------------------------------
def ic_summary(ic: pd.Series) -> dict:
    by_year = ic.groupby(ic.index.year).mean()
    a = acf(ic.to_numpy(), nlags=5, fft=True)
    return {
        "mean": float(ic.mean()),
        "days": int(len(ic)),
        "t_naive": float(ic.mean() / ic.std() * np.sqrt(len(ic))),
        "t_nw": newey_west_t(ic, NW_LAGS),
        "acf1": float(a[1]),
        "years_positive": int((by_year > 0).sum()),
        "years": int(len(by_year)),
        "by_year": {int(k): float(v) for k, v in by_year.items()},
        "days_by_year": {int(k): int(v) for k, v in ic.groupby(ic.index.year).size().items()},
        "year_to_year_corr": float(by_year.autocorr(1)),
    }


def cagr(s: pd.Series) -> float:
    s = s.dropna()
    return float((s.iloc[-1] / s.iloc[0]) ** (365.25 / (s.index[-1] - s.index[0]).days) - 1)


def share(x: pd.Series) -> float:
    return float(x.mean())


def summarize_stocks(ps: pd.DataFrame) -> dict:
    def q(col):
        s = ps[col].replace(np.inf, np.nan).dropna()
        return {
            k: float(s.quantile(v))
            for k, v in (("p10", 0.1), ("p25", 0.25), ("median", 0.5), ("p75", 0.75), ("p90", 0.9))
        }

    cols = [c for c in ps.columns if c not in ("ticker",)]
    out = {
        "stocks": int(len(ps)),
        "median_n": float(ps.n.median()),
        "quantiles": {c: q(c) for c in cols},
        "max_exkurt": float(ps.exkurt.max()),
    }
    rej = {
        c: share(ps[c] < 0.05)
        for c in ps.columns
        if c.endswith("_p") or "_p_" in c or c.endswith("_p5") or c.endswith("_p5_garch")
    }
    out["reject_5pct"] = rej
    band = 2 / np.sqrt(ps.n)
    out["acf1_significant_negative"] = share(ps.acf_r_1 < -band)
    out["acf1_significant_positive"] = share(ps.acf_r_1 > band)
    q_stat = float(((ps.acf_r_1 - ps.acf_r_1.mean()) ** 2 * ps.n).sum())
    out["acf1_homogeneity"] = {
        "Q": q_stat,
        "df": int(len(ps) - 1),
        "p": float(stats.chi2.sf(q_stat, len(ps) - 1)),
    }
    out["hill_left_below_4"] = share(ps.hill_left < 4)
    out["hill_left_below_3"] = share(ps.hill_left < 3)
    out["persist_at_least_099"] = share(ps.g_persist >= 0.99)
    out["halflife_infinite"] = share(np.isinf(ps.g_halflife))
    out["halflife_quartiles_finite"] = {
        k: float(ps.g_halflife.replace(np.inf, np.nan).quantile(v))
        for k, v in (("p25", 0.25), ("median", 0.5), ("p75", 0.75))
    }
    out["ffd_d_counts"] = {str(k): int(v) for k, v in ps.ffd_d.value_counts().sort_index().items()}
    terciles = pd.qcut(ps.median_turnover, 3, labels=["basso", "medio", "alto"])
    cols = [
        "acf_r_1",
        "zero_share",
        "tradable_share",
        "on_var_share",
        "g_nu",
        "on_mean_ann",
        "intra_mean_ann",
    ]
    out["liquidity_terciles"] = ps.groupby(terciles, observed=True)[cols].median().to_dict("index")
    out["share_arith_pos_log_neg"] = share((ps.arith_mean_simple_ann > 0) & (ps.mean_ann < 0))
    out["share_log_neg"] = share(ps.mean_ann < 0)
    return out


def index_tests(name: str, x: pd.Series) -> dict:
    v = x.to_numpy()
    level = np.cumsum(v)
    a = acf(v, nlags=5, fft=True)
    out = {"acf": [float(c) for c in a[1:3]], "vol_ann": float(v.std() * np.sqrt(252))}
    for q in (2, 5, 10, 20):
        vr = VarianceRatio(level, lags=q, robust=True)
        out[f"vr{q}"] = [float(vr.vr), float(vr.pvalue)]
    za = ZivotAndrews(level, trend="ct")
    out["zivot_andrews"] = {"stat": float(za.stat), "p": float(za.pvalue)}
    g = arch_model(100 * v, vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off")
    out["gjr"] = {k: float(g.params[k]) for k in ("alpha[1]", "gamma[1]", "beta[1]", "nu")}
    next5 = pd.Series(np.abs(v)).rolling(5).sum().shift(-5).to_numpy()
    out["corr_r_next5_abs"] = float(np.corrcoef(v[:-5], next5[:-5])[0, 1])
    for key, critical in (("variance_segments", 1.405), ("variance_segments_asymptotic", 1.358)):
        edges = [0, *kappa2_breaks(v - v.mean(), critical=critical), len(v)]
        out[key] = [
            {
                "start": str(x.index[edges[j]].date()),
                "end": str(x.index[edges[j + 1] - 1].date()),
                "vol_ann": float(v[edges[j] : edges[j + 1]].std() * np.sqrt(252)),
            }
            for j in range(len(edges) - 1)
        ]
    return out


def lstm_predictions(folder: Path, columns: pd.Index) -> dict[str, pd.DataFrame]:
    """Saved predictions per window: files <test year>_<training start>.parquet; expanding
    folds all start on the first training day, rolling ones 5 years before the test (the
    first year is shared)."""
    files = sorted(folder.glob("*.parquet"))
    keys = [f.stem.split("_") for f in files]
    first_year, first_start = min(y for y, _ in keys), min(s for _, s in keys)
    parts = {"expanding": [], "rolling": []}
    for f, (year, start) in zip(files, keys, strict=True):
        if start == first_start:
            parts["expanding"].append(pd.read_parquet(f))
        if start != first_start or year == first_year:
            parts["rolling"].append(pd.read_parquet(f))
    return {w: pd.concat(p).sort_index().reindex(columns=columns) for w, p in parts.items()}


def top_replaced(score: pd.DataFrame, mask: pd.DataFrame, every: int, n: int = 10) -> float:
    """Mean share of the top `n` stocks by score that change from one rebalance to the next,
    rebalancing every `every` days on the stocks of `mask`."""
    previous, changes = None, []
    for day in score.index[::every]:
        s = score.loc[day].where(mask.loc[day]).dropna()
        if len(s) < 2 * n:
            continue
        top = set(s.nlargest(n).index)
        if previous is not None:
            changes.append(1 - len(top & previous) / n)
        previous = top
    return float(np.mean(changes))


def compute(panel, bench, etf, lstm_dir: Path, progress) -> tuple[dict, pd.DataFrame]:
    R: dict = {}
    adj = panel.adj_close
    r = log_returns(adj)
    trad = panel.tradable
    dates = panel.dates

    progress("test titolo per titolo")
    ps = per_stock(panel)
    R["stocks"] = summarize_stocks(ps)

    progress("universo e sopravvivenza")
    R["first_date"], R["last_date"] = str(dates[0].date()), str(dates[-1].date())
    R["days"] = int(len(dates))
    R["stocks_with_data_by_year"] = {
        int(k): int(v) for k, v in adj.notna().groupby(dates.year).any().sum(axis=1).items()
    }
    R["tradable_mean_by_year"] = {
        int(k): float(v) for k, v in trad.sum(axis=1).groupby(dates.year).mean().items()
    }
    first = adj.apply(lambda s: s.first_valid_index())
    R["listed_after_mid_2007"] = int((first > pd.Timestamp("2007-06-30")).sum())
    R["stocks_total"] = int(adj.shape[1])
    ftse = bench.set_index("date")["close"].reindex(dates).ffill()
    csmib = etf[etf.ticker == "CSMIB.MI"].set_index("date")["adj_close"].dropna()
    ew_simple = np.expm1(r).where(trad).mean(axis=1).fillna(0)
    ew_level = (1 + ew_simple).cumprod()
    R["survivorship"] = {
        "ftse_mib_price_cagr_2007_2024": cagr(ftse["2007":]),
        "csmib_first_day": str(csmib.index[0].date()),
        "csmib_cagr": cagr(csmib),
        "ew_tradable_cagr_same_period": cagr(ew_level[csmib.index[0] :]),
    }

    progress("indici")
    ew = r.where(trad).mean(axis=1)
    ew = ew.where(ew.notna(), r.mean(axis=1)).dropna()  # before 2009 no stock is tradable
    rf = np.log(ftse / ftse.shift(1)).dropna()
    R["index"] = {"ftse_mib": index_tests("ftse_mib", rf), "equal_weight": index_tests("ew", ew)}
    turn = (panel.close * panel.volume).median()
    big, small = turn >= turn.quantile(2 / 3), turn <= turn.quantile(1 / 3)
    rb = r.loc[:, big].where(trad.loc[:, big]).mean(axis=1)
    rs = r.loc[:, small].where(trad.loc[:, small]).mean(axis=1)
    ll = pd.concat([rb, rs], axis=1, keys=["big", "small"]).dropna()
    R["lead_lag"] = {
        "big_yesterday_small_today": float(ll.big.shift(1).corr(ll.small)),
        "small_yesterday_big_today": float(ll.small.shift(1).corr(ll.big)),
    }

    progress("notte e giorno")
    adj_open = panel.open * adj / panel.close
    on = np.log(adj_open / adj.shift(1))
    day = np.log(panel.close / panel.open)
    years = range(2009, 2025)
    R["night_day"] = {
        "overnight_pct": float(on.where(trad).stack().mean() * 100),
        "intraday_pct": float(day.where(trad).stack().mean() * 100),
        "by_year_pct": {
            y: [
                float(on.where(trad).loc[str(y)].stack().mean() * 100),
                float(day.where(trad).loc[str(y)].stack().mean() * 100),
            ]
            for y in years
        },
    }
    for name, df in (("csmib", etf[etf.ticker == "CSMIB.MI"]), ("ftse_mib", bench)):
        d = df.sort_values("date").set_index("date")
        o = np.log(d.open * d.adj_close / d.close / d.adj_close.shift(1))
        i = np.log(d.close / d.open)
        ok = np.isfinite(o) & np.isfinite(i)
        R["night_day"][name] = [float(o[ok].mean() * 252 * 100), float(i[ok].mean() * 252 * 100)]
    stale = (panel.open == panel.close.shift(1)) & panel.open.notna()
    R["stale_open"] = {
        "tradable": float(stale.where(trad).stack().mean()),
        "not_tradable": float(stale.where(~trad & adj.notna()).stack().mean()),
    }
    valid = r.notna()["2007":]
    R["not_tradable_share_of_returns"] = float(
        (valid & ~trad["2007":]).sum().sum() / valid.sum().sum()
    )

    progress("obiettivo")
    target = {h: np.log(future_price(panel, h, "from_open") / adj) for h in (5, 10)}
    close5 = np.log(adj.shift(-5) / adj)
    m = trad & target[5].notna()
    R["target_h5"] = {
        "mean_from_open_pct": float(target[5].where(m).stack().mean() * 100),
        "mean_close_to_close_pct": float(close5.where(m).stack().mean() * 100),
        "first_night_pct": float(on.shift(-1).where(m).stack().mean() * 100),
        "night_after_target_pct": float(on.shift(-6).where(m).stack().mean() * 100),
    }
    y = target[5].where(adj.notna()).to_numpy().ravel()
    y = y[np.isfinite(y)]
    z = (y - y.mean()) / y.std()
    sq = np.sort(z**2)[::-1]
    R["target_h5"].update(
        {
            "exkurt": float(stats.kurtosis(y)),
            "share_abs_z_above_1": float((np.abs(z) > 1).mean()),
            "top1pct_share_of_squares": float(sq[: len(sq) // 100].sum() / sq.sum()),
            "top10pct_share_of_squares": float(sq[: len(sq) // 10].sum() / sq.sum()),
        }
    )
    vol_stock = r.std()
    hi = vol_stock >= vol_stock.quantile(0.9)
    t5 = target[5].where(adj.notna())
    R["scale"] = {
        "vol_ann_p10": float(vol_stock.quantile(0.1) * np.sqrt(252)),
        "vol_ann_p90": float(vol_stock.quantile(0.9) * np.sqrt(252)),
        "top_decile_share_of_samples": float(t5.loc[:, hi].count().sum() / t5.count().sum()),
        "top_decile_share_of_squares": float(
            ((t5.loc[:, hi] - y.mean()) ** 2).sum().sum() / ((t5 - y.mean()) ** 2).sum().sum()
        ),
        "cs_median_vol_by_year": {
            int(k): float(v)
            for k, v in (r.groupby(dates.year).std().median(axis=1) * np.sqrt(252)).items()
        },
    }

    progress("parte trasversale")
    R["market_share"] = {
        "daily": market_share(r, trad),
        "h5": market_share(target[5], trad),
        "h10": market_share(target[10], trad),
        "h5_by_year": {y: market_share(target[5].loc[str(y)], trad.loc[str(y)]) for y in years},
    }
    R["dispersion_h5_by_year"] = {
        y: float(target[5].where(trad).loc[str(y)].std(axis=1).mean()) for y in years
    }
    by_year, demeaned = {}, {}
    for yr in years:
        rr = r.loc[str(yr)].where(trad.loc[str(yr)])
        rr = rr.loc[:, rr.notna().mean() > 0.97].fillna(0.0)
        by_year[yr] = eigen_stats(rr)
        demeaned[yr] = eigen_stats(rr.sub(rr.mean(axis=1), axis=0))
    R["cross_by_year"], R["cross_by_year_demeaned"] = by_year, demeaned
    rolling = []
    for i in range(300, len(dates) - 63, 21):
        rr = r.iloc[i : i + 63].where(trad.iloc[i : i + 63])
        rr = rr.loc[:, rr.notna().all()]
        if rr.shape[1] >= 20:
            rolling.append({"date": dates[i + 62], "mean_corr": eigen_stats(rr)["mean_corr"]})
    rolling = pd.DataFrame(rolling)
    R["rolling_corr"] = {
        "min": float(rolling.mean_corr.min()),
        "min_date": str(rolling.loc[rolling.mean_corr.idxmin(), "date"].date()),
        "max": float(rolling.mean_corr.max()),
        "max_date": str(rolling.loc[rolling.mean_corr.idxmax(), "date"].date()),
        "median": float(rolling.mean_corr.median()),
    }
    x = r["2007":].to_numpy()
    known = np.isfinite(x)
    pairs_n = known.T.astype(float) @ known.astype(float)
    zx = np.where(known, (x - np.nanmean(x, axis=0)) / np.nanstd(x, axis=0), 0.0)
    rho = (zx.T @ zx) / np.maximum(pairs_n, 1)
    iu = np.triu_indices(len(rho), 1)
    keep = pairs_n[iu] >= 500
    n = len(rho)
    R["pesaran_cd"] = {
        "cd": float(
            np.sqrt(2 / (n * (n - 1))) * np.sum(np.sqrt(pairs_n[iu][keep]) * rho[iu][keep])
        ),
        "mean_corr": float(rho[iu][keep].mean()),
        "pairs": int(keep.sum()),
    }
    ewi = r.mean(axis=1)
    weeks = r.resample("W-FRI").sum(min_count=3)
    r2d = [
        pd.concat([r[t], ewi], axis=1).dropna().corr().iloc[0, 1] ** 2
        for t in r.columns
        if r[t].count() > 500
    ]
    r2w = [
        pd.concat([weeks[t], weeks.mean(axis=1)], axis=1).dropna().corr().iloc[0, 1] ** 2
        for t in r.columns
        if weeks[t].count() > 100
    ]
    R["market_r2"] = {"daily_median": float(np.median(r2d)), "weekly_median": float(np.median(r2w))}
    zew = (ew - ew.mean()) / ew.std()
    cond = {}
    for name, sel in (("down", zew < -1), ("normal", zew.abs() <= 1), ("up", zew > 1)):
        days = sel[sel].index[sel[sel].index >= SIGNAL_START]
        rr = r.loc[days].where(trad.loc[days])
        rr = rr.loc[:, rr.notna().mean() > 0.95]
        c = rr.corr(min_periods=50).to_numpy()
        cond[name] = float(np.nanmean(c[np.triu_indices(len(c), 1)]))
    R["conditional_corr"] = cond

    progress("ergodicità e volatilità")
    R["ergodicity"] = {
        "median_arith_ann": R["stocks"]["quantiles"]["arith_mean_simple_ann"]["median"],
        "median_log_ann": R["stocks"]["quantiles"]["mean_ann"]["median"],
        "share_arith_pos_log_neg": R["stocks"]["share_arith_pos_log_neg"],
        "share_log_neg": R["stocks"]["share_log_neg"],
    }
    vol20 = r.rolling(20, min_periods=20).std()
    rank = vol20.where(trad).rank(axis=1, pct=True)
    simple5 = np.expm1(target[5])
    quint = []
    for k in range(5):
        qm = trad & (rank > k / 5) & (rank <= (k + 1) / 5) & target[5].notna()
        quint.append(
            {
                "quintile": k + 1,
                "vol_ann": float(vol20.where(qm).stack().mean() * np.sqrt(252)),
                "mean_simple_pct": float(simple5.where(qm).stack().mean() * 100),
                "mean_log_pct": float(target[5].where(qm).stack().mean() * 100),
                "median_pct": float(simple5.where(qm).stack().median() * 100),
            }
        )
    R["vol_quintiles_h5"] = quint

    progress("segnali semplici")
    signals = {
        "lowvol20": -vol20,
        "mom_12_1": np.log(adj.shift(21) / adj.shift(252)),
        "rev_night": -on,
        "rev5": -np.log(adj / adj.shift(5)),
        "rev1": -r,
        "rev20": -np.log(adj / adj.shift(20)),
        "rev_day": -day,
    }
    tmask = trad.mul(dates >= SIGNAL_START, axis=0).astype(bool)
    R["signals_h5_from_open"] = {
        k: ic_summary(daily_ic(s, target[5], tmask, 5)) for k, s in signals.items()
    }
    R["signals_h5_close"] = {
        k: float(daily_ic(signals[k], close5, tmask, 5).mean())
        for k in ("rev1", "rev_day", "rev_night")
    }

    progress("previsioni salvate dell'LSTM")
    preds = lstm_predictions(lstm_dir, adj.columns)
    actual = future_price(panel, 5, "from_open")
    R["lstm_h5"] = {}
    ics = {}
    for window, p in preds.items():
        cur = adj.reindex(p.index)
        pred_ret = p / cur - 1
        act = actual.reindex(p.index) / cur - 1
        mask = trad.reindex(p.index).fillna(False) & (p > 0)
        ic = daily_ic(pred_ret, act, mask, 5)
        ics[window] = ic
        d = ic_summary(ic)
        d["rank_corr_with"] = {
            k: float(daily_ic(pred_ret, s.reindex(p.index), mask, 5).mean())
            for k, s in signals.items()
        }
        cols = ["rev1", "rev5", "rev20", "lowvol20", "mom_12_1"]
        ranks = {k: signals[k].reindex(p.index).where(mask).rank(axis=1) for k in cols}
        pr = pred_ret.where(mask).rank(axis=1)
        rows = []
        for t in p.index:
            xd = np.column_stack([ranks[k].loc[t] for k in cols] + [pr.loc[t]])
            ok = np.isfinite(xd).all(axis=1)
            if ok.sum() < 20:
                continue
            a = np.column_stack([np.ones(ok.sum()), xd[ok, :-1]])
            beta = np.linalg.lstsq(a, xd[ok, -1], rcond=None)[0]
            rows.append(pd.Series(xd[ok, -1] - a @ beta, index=pr.columns[ok], name=t))
        resid = pd.DataFrame(rows)
        ic_res = daily_ic(resid, act.reindex(resid.index), mask.reindex(resid.index), 5)
        d["ic_without_simple_signals"] = float(ic_res.mean())
        d["t_nw_without_simple_signals"] = newey_west_t(ic_res, NW_LAGS)
        R["lstm_h5"][window] = d
    pe = preds["expanding"]
    pmask = trad.reindex(pe.index).fillna(False)
    pred_ret = pe / adj.reindex(pe.index) - 1
    R["lstm_h5"]["signals_same_days"] = {
        k: float(v["mean"])
        for k, v in (
            (
                k,
                ic_summary(
                    daily_ic(
                        signals[k].reindex(pe.index),
                        actual.reindex(pe.index) / adj.reindex(pe.index) - 1,
                        pmask,
                        5,
                    )
                ),
            )
            for k in ("lowvol20", "mom_12_1")
        )
    }
    R["persistence_5d"] = {
        "lstm": rank_persistence(pred_ret, pmask, 5),
        **{
            k: rank_persistence(signals[k].reindex(pe.index), pmask, 5)
            for k in ("mom_12_1", "lowvol20", "rev5")
        },
    }
    R["top10_replaced_every_5d"] = {  # the 12-month momentum of the backtests (baselines)
        "lstm": top_replaced(pred_ret.where(pe > 0), pmask, 5),
        "momentum_252": top_replaced(momentum_scores(panel, 252).reindex(pe.index), pmask, 5),
        **{
            k: top_replaced(signals[k].reindex(pe.index), pmask, 5)
            for k in ("mom_12_1", "lowvol20")
        },
    }
    se = ics["expanding"].mean() / newey_west_t(ics["expanding"], NW_LAGS)
    R["ic_power"] = {
        "se_full": float(se),
        "days": int(len(ics["expanding"])),
        "se_3_years": float(se * np.sqrt(len(ics["expanding"]) / (3 * 252))),
        "yearly_std": float(ics["expanding"].groupby(ics["expanding"].index.year).mean().std()),
    }
    curves = []
    for f in sorted(lstm_dir.glob("*.json")):
        j = json.loads(f.read_text())
        first_val = j["curve"][0]["val_loss"]
        curves.append(
            {
                "best_epoch": j["best_epoch"],
                "gain_pct": 100 * (first_val - j["best_val_loss"]) / first_val,
            }
        )
    curves = pd.DataFrame(curves)
    R["lstm_training"] = {
        "folds": int(len(curves)),
        "best_epoch_1_or_2": int((curves.best_epoch <= 2).sum()),
        "median_gain_pct": float(curves.gain_pct.median()),
    }
    R["_rolling_corr_series"] = rolling.assign(date=rolling.date.astype(str)).to_dict("list")
    R["_overnight_cum"] = {
        "dates": [str(d.date()) for d in on["2009":].index],
        "night": on.where(trad)["2009":].mean(axis=1).fillna(0).cumsum().tolist(),
        "day": day.where(trad)["2009":].mean(axis=1).fillna(0).cumsum().tolist(),
    }
    acf_r, acf_abs = [], []
    for t in r.columns:
        v = r[t].dropna().to_numpy()
        if len(v) >= MIN_OBS:
            acf_r.append(acf(v, nlags=250, fft=True)[1:])
            acf_abs.append(acf(np.abs(v), nlags=250, fft=True)[1:])
    R["_acf_median"] = {
        "r": np.median(acf_r, axis=0).tolist(),
        "abs": np.median(acf_abs, axis=0).tolist(),
    }
    return R, ps


# -- charts ------------------------------------------------------------------------------------
BLUE, ORANGE, AQUA, TEXT, TEXT2, GRID = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#191919",
    "#666666",
    "#e6e6e6",
)
MONTHS = "gen feb mar apr mag giu lug ago set ott nov dic".split()


def _title(ax, text: str, sub: str) -> None:
    ax.set_title(text, loc="left", color=TEXT, fontsize=10.5, fontweight="bold", pad=18)
    ax.text(0, 1.02, sub, transform=ax.transAxes, color=TEXT2, fontsize=8.5)


def _end_label(ax, x, y, text: str) -> None:
    ax.annotate(
        text,
        (x, y),
        xytext=(6, 0),
        textcoords="offset points",
        va="center",
        color=TEXT,
        fontsize=8.5,
    )


def charts(R: dict, out: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT2,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "figure.dpi": 150,
        }
    )

    a, b = np.array(R["_acf_median"]["r"]), np.array(R["_acf_median"]["abs"])
    lags = np.arange(1, len(a) + 1)
    band = 2 / np.sqrt(R["stocks"]["median_n"])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.axhspan(-band, band, color="#f2f2f2", lw=0)
    ax.plot(lags, b, color=BLUE)
    ax.plot(lags, a, color=ORANGE)
    _end_label(ax, lags[-1], b[-1] + 0.012, "|rendimento|")
    _end_label(ax, lags[-1], a[-1] - 0.012, "rendimento")
    ax.set_xlim(0, 285)
    ax.set_xlabel("ritardo (sedute)")
    ax.set_ylabel("autocorrelazione")
    _title(
        ax,
        "Autocorrelazione dei rendimenti giornalieri e del loro valore assoluto",
        f"mediana su {R['stocks']['stocks']} titoli, {R['first_date'][:4]}-"
        f"{R['last_date'][:4]}; banda grigia = ±2/√T",
    )
    fig.tight_layout()
    fig.savefig(out / "acf.png")
    plt.close(fig)

    rc = pd.DataFrame(R["_rolling_corr_series"])
    rc["date"] = pd.to_datetime(rc.date)
    c = rc.mean_corr.to_numpy()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(rc.date, c, color=BLUE)
    tops = sorted(
        (i for i in range(1, len(c) - 1) if c[i] >= c[i - 1] and c[i] >= c[i + 1] and c[i] > 0.43),
        key=lambda i: -c[i],
    )
    peaks = []
    for i in tops:  # highest first, at least 8 windows (about 8 months) apart
        if all(abs(i - j) >= 8 for j in peaks):
            peaks.append(i)
    for i in peaks:
        near = [j for j in peaks if j != i and abs(j - i) < 16]
        ha, dx = ("center", 0) if not near else (("left", 3) if i > near[0] else ("right", -3))
        d = rc.date[i]
        ax.annotate(
            f"{MONTHS[d.month - 1]} {d.year}",
            (d, c[i]),
            xytext=(dx, 6),
            textcoords="offset points",
            ha=ha,
            color=TEXT,
            fontsize=8,
        )
    ax.set_ylim(0, 0.65)
    ax.set_ylabel("correlazione media tra coppie")
    _title(
        ax,
        "Correlazione media tra i titoli acquistabili, finestre di 63 sedute",
        "rendimenti giornalieri, una finestra ogni 21 sedute",
    )
    fig.tight_layout()
    fig.savefig(out / "correlazione.png")
    plt.close(fig)

    nd = R["_overnight_cum"]
    x = pd.to_datetime(nd["dates"])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(x, nd["night"], color=BLUE)
    ax.plot(x, nd["day"], color=ORANGE)
    ax.axhline(0, color="#bdbdbd", lw=1)
    _end_label(ax, x[-1], nd["night"][-1], "notte\n(apertura su chiusura\ndi ieri)")
    _end_label(ax, x[-1], nd["day"][-1], "giorno\n(chiusura su\napertura)")
    ax.set_xlim(x[0], x[-1] + pd.Timedelta(days=1500))
    ticks = range(x[0].year + 1, x[-1].year + 1, 2)
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in ticks], [str(y) for y in ticks])
    ax.set_ylabel("somma dei rendimenti logaritmici")
    _title(
        ax,
        "Rendimento cumulato di notte e di giorno, media dei titoli acquistabili",
        f"prezzi aperture e chiusure Yahoo, aggiustati per i dividendi; {x[0].year}-{x[-1].year}",
    )
    fig.tight_layout()
    fig.savefig(out / "notte_giorno.png")
    plt.close(fig)

    lstm = R["lstm_h5"]["expanding"]["by_year"]
    years = sorted(lstm)
    series = [
        ("LSTM (expanding, h5)", lstm, BLUE),
        ("bassa volatilità 20 g", R["signals_h5_from_open"]["lowvol20"]["by_year"], ORANGE),
        ("momentum 12-1 mesi", R["signals_h5_from_open"]["mom_12_1"]["by_year"], AQUA),
    ]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.axhline(0, color="#bdbdbd", lw=1)
    handles = []
    for name, d, color in series:
        handles += ax.plot(
            years,
            [d[y] for y in years],
            color=color,
            marker="o",
            markersize=4,
            markeredgecolor="white",
            markeredgewidth=1,
            label=name,
        )
    ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=8.5, ncol=3)
    ax.set_ylim(-0.02, 0.13)
    ax.set_xticks(years[::2])
    ax.set_ylabel("IC medio dell'anno")
    _title(
        ax,
        "IC annuale con l'obiettivo dall'apertura a 5 giorni",
        "titoli acquistabili; i segnali semplici non usano reti",
    )
    fig.tight_layout()
    fig.savefig(out / "ic_annuale.png")
    plt.close(fig)


# -- appendix of proofs ------------------------------------------------------------------------
def num(x: float, d: int = 2) -> str:
    """Italian number: 1.234,56."""
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def pct(x: float, d: int = 1) -> str:
    return num(100 * x, d) + "%"


def table(head: list[str], rows: list[list]) -> str:
    """Markdown table; a | inside a cell (as in |r|) is escaped."""
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(lines)


SIGNAL_NAMES = {
    "lowvol20": "Bassa volatilità: meno la deviazione degli ultimi 20 rendimenti",
    "mom_12_1": "Momentum 12-1 mesi: log(chiusura di 21 sedute fa / di 252 sedute fa)",
    "rev_night": "Inversione della notte di oggi: meno log(apertura / chiusura di ieri)",
    "rev5": "Inversione a 5 giorni: meno il rendimento delle ultime 5 sedute",
    "rev1": "Inversione del giorno: meno il rendimento di oggi",
    "rev20": "Inversione a 20 giorni: meno il rendimento delle ultime 20 sedute",
    "rev_day": "Inversione della parte di giorno: meno log(chiusura / apertura) di oggi",
}


def proofs(R: dict) -> str:
    S, Q, rej = R["stocks"], R["stocks"]["quantiles"], R["stocks"]["reject_5pct"]

    def q3(col: str, d: int = 2) -> list[str]:
        return [num(Q[col]["median"], d), num(Q[col]["p10"], d), num(Q[col]["p90"], d)]

    parts = [
        "# Prove dei numeri di serie-storiche.md",
        "File generato da `scripts/check_time_series.py --out docs/serie-storiche`: non va "
        "modificato a mano. Dati di sviluppo dal "
        f"{R['first_date']} al {R['last_date']} ({num(R['days'], 0)} sedute, "
        f"{R['stocks_total']} titoli), letti con `load_development`; l'holdout non è letto. "
        "Previsioni dell'LSTM: quelle già salvate in "
        "`artifacts/models_from_open/lstm/<impostazioni>/h5/`; nessuna rete è addestrata.",
        "Ogni sezione dice dove il documento usa i numeri, come sono calcolati e il risultato di "
        'questa esecuzione. Rendimenti logaritmici della chiusura aggiustata; "acquistabili" sono '
        "i titoli con `tradable` vero quel giorno; test al 5%. I risultati di ogni titolo sono in "
        "[per_titolo.csv](per_titolo.csv), tutti i numeri in [risultati.json](risultati.json). "
        "Le statistiche scritte a mano (indice di Hill, GPH, differenze frazionarie, Newey-West, "
        "κ₂, quota del mercato, autovalori, persistenza dei ranghi) sono in "
        "`src/forest/series_checks.py`, verificate su dati simulati in "
        "`tests/test_series_checks.py`; gli altri test vengono da statsmodels e arch. Le "
        "derivazioni delle formule e le affermazioni sul codice sono nella "
        "[sezione 8](../serie-storiche.md#8-prove-delle-formule-e-delle-affermazioni-sul-codice) "
        "del documento.",
    ]

    def section(n: int, title: str, where: str, method: str, *body: str) -> None:
        parts.append(
            f'<a id="p{n}"></a>\n\n## P{n}. {title}\n\n*Nel documento: {where}.*\n\n'
            f"**Metodo.** {method}\n\n" + "\n\n".join(body)
        )

    years_all = sorted(R["stocks_with_data_by_year"])
    section(
        1,
        "Universo",
        "sezioni 2 e 4.1",
        "Titoli con almeno un prezzo nell'anno; media giornaliera dei titoli acquistabili; data "
        f"del primo prezzo. I test titolo per titolo usano i titoli con almeno {num(MIN_OBS, 0)} "
        "rendimenti (un rendimento a cavallo di un buco nei dati è scartato).",
        table(
            ["Anno", "Titoli con dati", "Acquistabili, media giornaliera"],
            [
                [y, R["stocks_with_data_by_year"][y], num(R["tradable_mean_by_year"][y], 0)]
                for y in years_all
            ],
        ),
        f"- Titoli: {R['stocks_total']}; con almeno {num(MIN_OBS, 0)} rendimenti: {S['stocks']}, "
        f"mediana {num(S['median_n'], 0)} rendimenti.\n"
        f"- Primo prezzo dopo il 30 giugno 2007: {R['listed_after_mid_2007']} titoli.",
    )
    sv = R["survivorship"]
    section(
        2,
        "Sopravvivenza",
        "sezione 4.1 e lacuna 9",
        "Crescita composta annua = (ultimo / primo)^(365,25 / giorni) − 1. FTSE MIB: indice di "
        "prezzo (`benchmark.parquet`). CSMIB.MI: chiusura aggiustata dell'ETF, con i dividendi "
        "reinvestiti. Pesi uguali: media dei rendimenti semplici dei titoli acquistabili di ogni "
        "giorno, composta (ribilanciata ogni giorno, senza costi), dal primo giorno dell'ETF.",
        f"- FTSE MIB, prezzo, 2007-{R['last_date'][:4]}: "
        f"{pct(sv['ftse_mib_price_cagr_2007_2024'])} l'anno.\n"
        f"- ETF CSMIB dal {sv['csmib_first_day']}: {pct(sv['csmib_cagr'])} l'anno.\n"
        f"- Titoli acquistabili a pesi uguali, stesso periodo: "
        f"{pct(sv['ew_tradable_cagr_same_period'])} l'anno.",
    )
    ix = R["index"]
    section(
        3,
        "Prezzi: radice unitaria",
        "sezione 4.2",
        "Per ogni titolo, sul log-prezzo: ADF con costante e trend e ritardi scelti con l'AIC "
        "(`statsmodels` `adfuller`); KPSS attorno al trend con ritardi automatici (`kpss`). "
        "Zivot-Andrews con una rottura in costante e trend (`arch.unitroot.ZivotAndrews`) sul "
        "log del FTSE MIB e sulla somma dei rendimenti medi dei titoli acquistabili (prima del "
        "2009, quando quasi nessun titolo è acquistabile, di tutti i titoli).",
        table(
            ["Test", "Quota dei titoli che rifiuta al 5%"],
            [
                ["ADF sul log-prezzo (nulla: radice unitaria)", pct(rej["adf_p_logp_ct"])],
                [
                    "KPSS sul log-prezzo (nulla: stazionario attorno al trend)",
                    pct(rej["kpss_p_logp_ct"]),
                ],
            ],
        ),
        f"Zivot-Andrews: FTSE MIB statistica {num(ix['ftse_mib']['zivot_andrews']['stat'])}, "
        f"p {num(ix['ftse_mib']['zivot_andrews']['p'])}; pesi uguali "
        f"{num(ix['equal_weight']['zivot_andrews']['stat'])}, "
        f"p {num(ix['equal_weight']['zivot_andrews']['p'])}. Con {S['stocks']} titoli e tutti "
        "con radice unitaria ci si aspetta il 5% di rifiuti dell'ADF, con un errore standard di "
        f"{pct(np.sqrt(0.05 * 0.95 / S['stocks']))} se i titoli fossero indipendenti.",
    )
    vol, mean = Q["vol_ann"]["median"], Q["mean_ann"]["median"]
    section(
        4,
        "Rendimenti: stazionarietà in media e in varianza",
        "sezione 4.3",
        "ADF con costante (ritardi con l'AIC) sui rendimenti; KPSS attorno a una costante sui "
        "rendimenti, sui loro quadrati e su log|r| (senza i rendimenti nulli). Volatilità annua "
        "= deviazione × √252; media annua = media × 252.",
        table(
            ["Test", "Quota dei titoli che rifiuta al 5%"],
            [
                ["ADF sui rendimenti", pct(rej["adf_p_ret"])],
                ["KPSS sui rendimenti", pct(rej["kpss_p_ret"])],
                ["KPSS sui quadrati", pct(rej["kpss_p_ret2"])],
                ["KPSS su log|r|", pct(rej["kpss_p_logabs"])],
            ],
        ),
        f"Titolo mediano: volatilità {pct(vol)}, rendimento logaritmico medio {pct(mean)} "
        f"l'anno. Errore standard della media annua stimata su 5 anni: {pct(vol)} / √5 = "
        f"{pct(vol / np.sqrt(5))}.",
    )
    ll, fm, ew = R["lead_lag"], ix["ftse_mib"], ix["equal_weight"]

    def vrs(d: dict) -> str:
        return ", ".join(
            f"{num(d[f'vr{q}'][0])} (p {num(d[f'vr{q}'][1], 3)})" for q in (2, 5, 10, 20)
        )

    section(
        5,
        "Dipendenza lineare",
        "sezione 4.4, prima tabella",
        "Autocorrelazione (`statsmodels` `acf`); significativa se fuori da ±2/√n. Ljung-Box a "
        "10 ritardi. Rapporto di varianza robusto all'eteroschedasticità di Lo e MacKinlay "
        "(`arch.unitroot.VarianceRatio`, `robust=True`) sul log-prezzo; per gli indici sul "
        "livello logaritmico. Grandi e piccoli: terzili del controvalore giornaliero mediano "
        "(chiusura × volumi); rendimento medio dei titoli acquistabili di ogni gruppo; "
        "correlazione tra quello di ieri di un gruppo e quello di oggi dell'altro.",
        table(
            ["Misura", "Valore"],
            [
                [
                    "Autocorrelazione al ritardo 1, mediana (10°-90° percentile)",
                    f"{q3('acf_r_1', 3)[0]} ({q3('acf_r_1', 3)[1]} / {q3('acf_r_1', 3)[2]})",
                ],
                [
                    "Titoli con autocorrelazione al ritardo 1 significativa",
                    f"{pct(S['acf1_significant_negative'])} negativa, "
                    f"{pct(S['acf1_significant_positive'])} positiva",
                ],
                ["Ljung-Box a 10 ritardi che rifiuta", pct(rej["lb_p_r10"])],
                [
                    "Rapporto di varianza a 5 giorni che rifiuta; mediana",
                    f"{pct(rej['vr5_p'])}; {num(Q['vr5']['median'], 3)}",
                ],
                ["FTSE MIB: VR a 2, 5, 10, 20 giorni", vrs(fm)],
                ["Pesi uguali: VR a 2, 5, 10, 20 giorni", vrs(ew)],
                [
                    "Pesi uguali: autocorrelazione ai ritardi 1 e 2",
                    f"{num(ew['acf'][0], 3)}, {num(ew['acf'][1], 3)}",
                ],
                [
                    "FTSE MIB: autocorrelazione ai ritardi 1 e 2",
                    f"{num(fm['acf'][0], 3)}, {num(fm['acf'][1], 3)}",
                ],
                ["Grandi ieri, piccoli oggi", num(ll["big_yesterday_small_today"], 3)],
                ["Piccoli ieri, grandi oggi", num(ll["small_yesterday_big_today"], 3)],
            ],
        ),
    )
    lt, hq = S["liquidity_terciles"], S["acf1_homogeneity"]
    section(
        6,
        "Liquidità ed eterogeneità",
        "sezione 4.4, seconda tabella, e lacuna 5",
        "Terzili dei titoli per controvalore giornaliero mediano; in ogni terzile la mediana "
        "di: autocorrelazione al ritardo 1, quota di giorni a rendimento zero, quota di giorni "
        "acquistabili, quota della varianza dovuta alla notte Var(notte) / Var(notte + giorno), "
        "gradi di libertà della t del GJR-GARCH. Apertura ferma: apertura uguale alla chiusura "
        "del giorno prima. Omogeneità: se tutti i titoli avessero la stessa autocorrelazione, "
        "con Var(ρ̂ᵢ) ≈ 1/nᵢ la statistica Q = Σ nᵢ (ρ̂ᵢ − ρ̄)² sarebbe un χ² con N − 1 gradi "
        "di libertà.",
        table(
            [
                "Terzile",
                "Autocorr. ritardo 1",
                "Giorni a rendimento zero",
                "Giorni acquistabili",
                "Varianza dovuta alla notte",
                "Gradi di libertà t",
            ],
            [
                [
                    k,
                    num(v["acf_r_1"], 3),
                    pct(v["zero_share"]),
                    pct(v["tradable_share"]),
                    pct(v["on_var_share"], 0),
                    num(v["g_nu"], 1),
                ]
                for k, v in lt.items()
            ],
        ),
        f"- Aperture ferme: {pct(R['stale_open']['not_tradable'])} dei giorni non acquistabili, "
        f"{pct(R['stale_open']['tradable'])} di quelli acquistabili.\n"
        f"- Rendimenti validi 2007-{R['last_date'][:4]} in giorni non acquistabili: "
        f"{pct(R['not_tradable_share_of_returns'])}.\n"
        f"- Omogeneità: Q = {num(hq['Q'], 1)} con {hq['df']} gradi di libertà, p "
        + ("< 10⁻¹⁵." if hq["p"] < 1e-15 else f"= {num(hq['p'], 3)}."),
    )
    vrow = [
        ["Autocorrelazione di |r| al ritardo " + str(k), *q3(f"acf_abs_{k}", 3)]
        for k in (1, 5, 20, 60, 120, 250)
    ]
    vrow += [
        [name, *q3(col, d)]
        for name, col, d in (
            ("GJR-GARCH: α", "g_alpha", 2),
            ("GJR-GARCH: γ", "g_gamma", 2),
            ("GJR-GARCH: β", "g_beta", 2),
            ("Persistenza α + β + γ/2", "g_persist", 3),
            ("Gradi di libertà della t", "g_nu", 1),
            ("d di GPH su |r|", "gph_abs", 2),
            ("d di GPH su r", "gph_r", 2),
        )
    ]
    hl = S["halflife_quartiles_finite"]
    g = fm["gjr"]
    section(
        7,
        "Volatilità",
        "sezione 4.5",
        "Autocorrelazione dei valori assoluti. ARCH-LM a 5 ritardi (`het_arch`). GJR-GARCH(1,1) "
        "con media costante e innovazioni t di Student su 100 × r (`arch_model(..., p=1, o=1, "
        'q=1, dist="t")`). Persistenza α + β + γ/2: con innovazioni simmetriche lo shock '
        "negativo capita metà delle volte. Emivita = ln 0,5 / ln(persistenza), per i titoli con "
        "persistenza minore di 1. ARCH-LM sui residui standardizzati del GARCH. d di GPH: "
        "regressione del log-periodogramma sulle prime √n frequenze. Effetto leva sul FTSE MIB: "
        "correlazione tra il rendimento di oggi e la somma dei valori assoluti dei 5 giorni dopo.",
        table(["Misura", "Mediana", "10° percentile", "90° percentile"], vrow),
        f"- ARCH-LM che rifiuta: {pct(rej['archlm_p5'])} dei titoli; sui residui del GARCH "
        f"{pct(rej['archlm_p5_garch'])}.\n"
        f"- Ljung-Box sui quadrati a 10 ritardi che rifiuta: {pct(rej['lb_p_r2_10'])}.\n"
        f"- Emivita, quartili: {num(hl['p25'], 1)}, {num(hl['median'], 1)}, "
        f"{num(hl['p75'], 1)} sedute; persistenza ≥ 0,99 per il {pct(S['persist_at_least_099'])} "
        f"dei titoli, uguale a 1 (emivita infinita) per il {pct(S['halflife_infinite'])}.\n"
        f"- FTSE MIB: α = {num(g['alpha[1]'], 3)}, γ = {num(g['gamma[1]'], 3)}, "
        f"β = {num(g['beta[1]'], 3)}, gradi di libertà {num(g['nu'], 1)}; correlazione con i "
        f"valori assoluti dei 5 giorni dopo {num(fm['corr_r_next5_abs'], 3)}.",
    )
    t5 = R["target_h5"]
    section(
        8,
        "Code",
        "sezione 4.6 e lacuna 6",
        "Curtosi in eccesso dei rendimenti giornalieri e delle somme di 5, 10, 20 giorni non "
        "sovrapposte. Indice di Hill sul 5% più grande dei valori positivi di −r (coda sinistra) "
        "e di r (coda destra), almeno 10 osservazioni. Jarque-Bera. Le stesse misure sui residui "
        "standardizzati del GJR-GARCH. Obiettivo a 5 giorni dall'apertura: tutti i campioni con "
        "un prezzo, standardizzati con una sola media e una sola deviazione come nel training; "
        "quota con |z| > 1 e quota della somma dei z² portata dall'1% e dal 10% dei z² più grandi.",
        table(
            ["Misura", "Mediana", "10° percentile", "90° percentile"],
            [
                ["Curtosi in eccesso, 1 giorno", *q3("exkurt", 1)],
                ["Curtosi in eccesso, 5 giorni", *q3("exkurt_5d", 1)],
                ["Curtosi in eccesso, 10 giorni", *q3("exkurt_10d", 1)],
                ["Curtosi in eccesso, 20 giorni", *q3("exkurt_20d", 1)],
                ["Indice di Hill, coda sinistra", *q3("hill_left")],
                ["Indice di Hill, coda destra", *q3("hill_right")],
                ["Curtosi in eccesso dei residui GARCH", *q3("exkurt_garch_resid", 1)],
                ["Indice di Hill dei residui GARCH, coda sinistra", *q3("hill_left_garch")],
            ],
        ),
        f"- Indice sinistro sotto 4: {pct(S['hill_left_below_4'])} dei titoli; sotto 3: "
        f"{pct(S['hill_left_below_3'])}.\n"
        f"- Jarque-Bera che rifiuta: {pct(rej['jb_p'])}. Curtosi massima: "
        f"{num(S['max_exkurt'], 0)}.\n"
        f"- Obiettivo a 5 giorni: curtosi in eccesso {num(t5['exkurt'], 1)}; |z| > 1 nel "
        f"{pct(t5['share_abs_z_above_1'])} dei campioni; l'1% dei z² più grandi fa il "
        f"{pct(t5['top1pct_share_of_squares'], 0)} della somma, il 10% il "
        f"{pct(t5['top10pct_share_of_squares'], 0)}.",
    )

    def segments(d: dict, key: str) -> str:
        return "; ".join(
            f"dal {s['start']} al {s['end']}, volatilità {pct(s['vol_ann'], 1)}" for s in d[key]
        )

    cs = R["scale"]["cs_median_vol_by_year"]
    section(
        9,
        "Varianza: rotture o memoria lunga?",
        "sezione 4.7 e lacuna 10",
        "Test κ₂ di Sansó, Aragó e Carrion sui rendimenti logaritmici giornalieri meno la loro "
        "media, con segmentazione binaria (segmenti di almeno 60 sedute, valore critico al 5% "
        "1,405; poi con il valore asintotico 1,358, il 95° percentile del massimo in valore "
        "assoluto di un ponte browniano), e volatilità di ogni segmento. Volatilità annua "
        "mediana tra i titoli, anno per anno. Cambi attesi dal BOCPD: con un tasso di cambio "
        "costante di 1/250 a seduta, sedute / 250.",
        f"- FTSE MIB, soglia 1,405: {segments(fm, 'variance_segments')}.\n"
        f"- FTSE MIB, soglia 1,358: {segments(fm, 'variance_segments_asymptotic')}.\n"
        f"- Pesi uguali, soglia 1,405: {segments(ew, 'variance_segments')}.\n"
        f"- Pesi uguali, soglia 1,358: {segments(ew, 'variance_segments_asymptotic')}.\n"
        f"- BOCPD: {num(R['days'], 0)} sedute / 250 = {num(R['days'] / 250, 1)} cambi attesi.",
        table(["Anno", "Volatilità mediana dei titoli"], [[y, num(v, 2)] for y, v in cs.items()]),
    )
    section(
        10,
        "Memoria e differenze frazionarie",
        "sezione 4.8 e lacuna 8",
        "Per ogni titolo, per d = 0; 0,05; ...; 1: pesi di (1 − L)^d tagliati sotto 10⁻⁴ "
        "(al massimo 3.000), serie differenziata a finestra fissa, ADF con costante e un ritardo; "
        "il d più piccolo con p < 0,05 (serie di almeno 500 valori), e la correlazione della "
        "serie così ottenuta con il log-prezzo.",
        table(
            ["d minimo", "Titoli"], [[num(float(k), 2), v] for k, v in S["ffd_d_counts"].items()]
        ),
        f"Mediana di d {num(Q['ffd_d']['median'])}; correlazione con il log-prezzo: mediana "
        f"{num(Q['ffd_corr']['median'], 3)}, 10°-90° percentile "
        f"{num(Q['ffd_corr']['p10'], 3)} / {num(Q['ffd_corr']['p90'], 3)}.",
    )
    nd = R["night_day"]
    by = nd["by_year_pct"]
    section(
        11,
        "Notte e giorno",
        "sezione 4.9 e lacuna 4",
        "Notte = log(apertura aggiustata / chiusura aggiustata del giorno prima), con apertura "
        "aggiustata = apertura × chiusura aggiustata / chiusura; giorno = log(chiusura / "
        "apertura). Medie su tutte le coppie titolo-giorno acquistabili. ETF e FTSE MIB: media "
        "× 252, sui giorni con entrambe le parti. Obiettivo a 5 giorni: dall'apertura "
        "log(chiusura agg. tra 5 sedute / apertura agg. di domani), come `future_price` con "
        "`from_open`; dalla chiusura log(chiusura agg. tra 5 / di oggi); prima notte = notte di "
        "domani; notte dopo l'obiettivo = notte tra 6 sedute (quella che il backtest incassa "
        "vendendo all'apertura).",
        table(
            ["Anno", "Notte", "Giorno"],
            [[y, pct(v[0] / 100, 3), pct(v[1] / 100, 3)] for y, v in by.items()],
        ),
        f"- {min(by)}-{max(by)}: notte {pct(nd['overnight_pct'] / 100, 3)}, "
        f"giorno {pct(nd['intraday_pct'] / 100, 3)} a seduta; notti positive in "
        f"{sum(v[0] > 0 for v in by.values())} anni su {len(by)}, giorni negativi in "
        f"{sum(v[1] < 0 for v in by.values())}.\n"
        f"- ETF CSMIB: notte {pct(nd['csmib'][0] / 100)}, giorno {pct(nd['csmib'][1] / 100)} "
        f"l'anno. FTSE MIB: notte {pct(nd['ftse_mib'][0] / 100)}, giorno "
        f"{pct(nd['ftse_mib'][1] / 100)}.\n"
        "- Obiettivo a 5 giorni, acquistabili: dall'apertura "
        f"{pct(t5['mean_from_open_pct'] / 100, 3)}, "
        f"dalla chiusura {pct(t5['mean_close_to_close_pct'] / 100, 3)}, prima notte "
        f"{pct(t5['first_night_pct'] / 100, 3)}, notte dopo l'obiettivo "
        f"{pct(t5['night_after_target_pct'] / 100, 3)}.\n"
        "- Correlazione tra il giorno di oggi e la notte di domani, titolo mediano: "
        f"{num(Q['corr_intra_next_on']['median'], 3)}.",
    )
    sig, close = R["signals_h5_from_open"], R["signals_h5_close"]
    section(
        12,
        "Segnali dalla chiusura e dall'apertura",
        "sezione 4.9, ultima tabella, e lacuna 4",
        f"IC giornaliero (correlazione di rango tra i titoli acquistabili, almeno 5) dal "
        f"{SIGNAL_START[:4]}, con l'obiettivo a 5 giorni dalla chiusura e dall'apertura; t di "
        f"Newey-West con {NW_LAGS} ritardi. Segnali come in P19.",
        table(
            [
                "Segnale",
                "IC dalla chiusura",
                "IC dall'apertura",
                "t dall'apertura",
                "Anni positivi dall'apertura",
            ],
            [
                [
                    SIGNAL_NAMES[k].split(":")[0],
                    num(close[k], 3),
                    num(sig[k]["mean"], 3),
                    num(sig[k]["t_nw"], 1),
                    f"{sig[k]['years_positive']}/{sig[k]['years']}",
                ]
                for k in ("rev1", "rev_day", "rev_night")
            ],
        ),
    )
    cy, cd = R["cross_by_year"], R["cross_by_year_demeaned"]
    section(
        13,
        "Struttura trasversale anno per anno",
        "sezione 4.10, tabella, e lacuna 2",
        "Per ogni anno, i titoli acquistabili con un rendimento in almeno il 97% dei giorni (i "
        "mancanti a zero). Matrice di correlazione: correlazione media fuori dalla diagonale "
        "ρ̄; quota del primo autovalore λ₁/N; autovalori oltre il bordo di Marchenko-Pastur "
        "(1 + √(N/T))²; scommesse indipendenti N / (1 + (N − 1) ρ̄); dimensioni effettive "
        "N² / Σλ². Poi la stessa matrice dopo aver tolto a ogni rendimento la media del giorno: "
        "lì ρ̄ è circa −1/(N − 1) per costruzione e la formula delle scommesse non vale, quindi "
        "si confrontano le dimensioni effettive con quelle di N serie indipendenti, circa "
        "N / (1 + N/T).",
        table(
            [
                "Anno",
                "N",
                "T",
                "ρ̄",
                "λ₁/N",
                "Oltre MP",
                "Scommesse",
                "Dimensioni",
                "ρ̄ senza media",
                "λ₁/N senza media",
                "Oltre MP senza media",
                "Dimensioni senza media",
                "Dimensioni del rumore",
            ],
            [
                [
                    y,
                    v["N"],
                    v["T"],
                    num(v["mean_corr"]),
                    pct(v["pc1_share"], 0),
                    v["above_noise"],
                    num(v["independent_bets"], 1),
                    num(v["effective_n"], 1),
                    num(cd[y]["mean_corr"], 3),
                    pct(cd[y]["pc1_share"], 0),
                    cd[y]["above_noise"],
                    num(cd[y]["effective_n"], 1),
                    num(cd[y]["effective_n_noise"], 1),
                ]
                for y, v in cy.items()
            ],
        ),
    )
    rc, cc, pc, r2 = R["rolling_corr"], R["conditional_corr"], R["pesaran_cd"], R["market_r2"]
    section(
        14,
        "Dipendenza tra titoli e correlazioni che cambiano",
        "sezione 4.10, elenco",
        "CD di Pesaran = √(2 / (N(N − 1))) Σᵢ<ⱼ √Tᵢⱼ ρᵢⱼ sulle coppie con almeno 500 giorni in "
        "comune dal 2007 (correlazioni con media e deviazione di tutto il campione di ogni "
        "titolo); sotto l'indipendenza è una normale standard. R²: per i titoli con più di 500 "
        "giorni, quadrato della correlazione con la media di tutti i titoli, giornaliera e sulle "
        "somme settimanali. Correlazione mobile: finestre di 63 sedute ogni 21, titoli "
        "acquistabili senza buchi nella finestra, almeno 20. Correlazioni condizionate: giorni "
        f"dal {SIGNAL_START[:4]} divisi per lo z della media dei titoli acquistabili (< −1, tra "
        "−1 e 1, > 1); correlazioni tra i titoli presenti in più del 95% di quei giorni.",
        f"- CD = {num(pc['cd'], 0)}; correlazione media {num(pc['mean_corr'], 3)} su "
        f"{num(pc['pairs'], 0)} coppie.\n"
        f"- R² mediano: {num(r2['daily_median'], 2)} giornaliero, {num(r2['weekly_median'], 2)} "
        "settimanale.\n"
        f"- Correlazione mobile: minimo {num(rc['min'], 3)} ({rc['min_date']}), massimo "
        f"{num(rc['max'], 3)} ({rc['max_date']}), mediana {num(rc['median'], 3)}; grafico "
        "[correlazione.png](correlazione.png).\n"
        f"- Condizionate: giorni di ribasso {num(cc['down'], 3)}, normali {num(cc['normal'], 3)}, "
        f"di rialzo {num(cc['up'], 3)}.",
    )
    ms = R["market_share"]
    section(
        15,
        "Il fattore di mercato nell'obiettivo",
        "sezione 4.10 e lacuna 2",
        "Sulle coppie titolo-giorno acquistabili con un valore, la somma dei quadrati attorno "
        "alla media generale si divide esattamente in una parte tra i giorni, Σₜ nₜ (ȳₜ − ȳ)², "
        "e una dentro il giorno, Σ (yᵢₜ − ȳₜ)²; la quota è la prima sul totale. La prima è "
        "uguale per tutti i titoli di un giorno e non cambia la classifica.",
        f"Rendimenti giornalieri {pct(ms['daily'], 0)}, obiettivo a 5 giorni dall'apertura "
        f"{pct(ms['h5'], 0)}, a 10 giorni {pct(ms['h10'], 0)}.",
        table(
            ["Anno", "Quota del mercato, 5 giorni"],
            [[y, pct(v, 0)] for y, v in ms["h5_by_year"].items()],
        ),
    )
    section(
        16,
        "Dispersione dell'obiettivo",
        "sezione 4.10, elenco",
        "Deviazione standard dell'obiettivo a 5 giorni dall'apertura tra i titoli acquistabili "
        "di ogni giorno, media dell'anno.",
        table(
            ["Anno", "Dispersione"], [[y, pct(v, 1)] for y, v in R["dispersion_h5_by_year"].items()]
        ),
    )
    sc = R["scale"]
    section(
        17,
        "Scala tra titoli",
        "sezione 4.11 e lacuna 6",
        "Volatilità giornaliera × √252 di ogni titolo su tutta la sua storia (tutti i titoli); "
        "10% dei titoli più volatili; quota dei campioni dell'obiettivo a 5 giorni (tutti i "
        "titoli con un prezzo) e della somma dei quadrati attorno alla media generale.",
        f"10° percentile {pct(sc['vol_ann_p10'], 0)}, 90° {pct(sc['vol_ann_p90'], 0)}; il 10% "
        f"più volatile ha il {pct(sc['top_decile_share_of_samples'])} dei campioni e il "
        f"{pct(sc['top_decile_share_of_squares'])} della somma dei quadrati.",
    )
    er, vq = R["ergodicity"], R["vol_quintiles_h5"]
    gap_log = vq[0]["mean_log_pct"] - vq[-1]["mean_log_pct"]
    gap_simple = vq[0]["mean_simple_pct"] - vq[-1]["mean_simple_pct"]
    section(
        18,
        "Ergodicità e perdita da volatilità",
        "sezione 4.12 e lacuna 7",
        "Per ogni titolo: media semplice annua = media di (eʳ − 1) × 252; crescita "
        "logaritmica = media di r × 252. Quintili: ogni giorno i titoli acquistabili ordinati "
        "per deviazione degli ultimi 20 rendimenti; per quintile la volatilità media, la media "
        "del rendimento semplice a 5 giorni dall'apertura (e^y − 1), la media del logaritmico y e "
        "la mediana.",
        f"- Titolo mediano: media semplice {pct(er['median_arith_ann'])}, crescita "
        f"{pct(er['median_log_ann'])} l'anno.\n"
        f"- Media semplice positiva e crescita negativa: {pct(er['share_arith_pos_log_neg'], 0)} "
        f"dei titoli; crescita negativa: {pct(er['share_log_neg'], 0)}.",
        table(
            ["Quintile", "Volatilità annua", "Media semplice", "Media logaritmica", "Mediana"],
            [
                [
                    v["quintile"],
                    pct(v["vol_ann"], 0),
                    pct(v["mean_simple_pct"] / 100, 2),
                    pct(v["mean_log_pct"] / 100, 2),
                    pct(v["median_pct"] / 100, 2),
                ]
                for v in vq
            ],
        ),
        f"Distanza tra il primo e l'ultimo quintile: {num(gap_simple, 2)} punti in media "
        f"semplice, {num(gap_log, 2)} in media logaritmica; la differenza è il "
        f"{pct((gap_log - gap_simple) / gap_log, 0)} della distanza logaritmica.",
    )
    pairs = len(sig["mom_12_1"]["by_year"]) - 1
    t_crit = stats.t.ppf(0.975, pairs - 2)
    sig_years = sorted(sig["mom_12_1"]["by_year"])
    section(
        19,
        "Segnali semplici e relazioni che cambiano",
        "sezione 4.13 e lacune 3 e 8",
        f"Segnali calcolati con i soli prezzi fino a oggi. IC giornaliero come in P12, dal "
        f"{SIGNAL_START[:4]}: prima quasi nessun titolo è acquistabile (servono due anni di "
        f"storia; nel 2008 in media {num(R['tradable_mean_by_year'][2008], 1)} titoli al "
        f"giorno). t di Newey-West con {NW_LAGS} ritardi; autocorrelazione dell'IC giornaliero "
        f"al ritardo 1; correlazione tra gli IC di anni consecutivi ({pairs} coppie: è "
        f"significativa al 5% sopra r = t/√(t² + {pairs - 2}) con t = {num(t_crit, 2)}, cioè "
        f"{num(t_crit / np.sqrt(t_crit**2 + pairs - 2), 2)}).\n\n"
        + "\n".join(f"- `{k}`: {v}" for k, v in SIGNAL_NAMES.items()),
        table(
            [
                "Segnale",
                "IC medio",
                "Giorni",
                "t ingenuo",
                "t di Newey-West",
                "Anni positivi",
                "Autocorr. IC",
                "Corr. tra anni",
            ],
            [
                [
                    k,
                    num(v["mean"], 4),
                    num(v["days"], 0),
                    num(v["t_naive"], 1),
                    num(v["t_nw"], 1),
                    f"{v['years_positive']}/{v['years']}",
                    num(v["acf1"], 2),
                    num(v["year_to_year_corr"], 2),
                ]
                for k, v in sig.items()
            ],
        ),
        table(
            ["Anno", *sig], [[y, *(num(sig[k]["by_year"][y], 3) for k in sig)] for y in sig_years]
        ),
        "Grafico: [ic_annuale.png](ic_annuale.png).",
    )
    lx, lr = R["lstm_h5"]["expanding"], R["lstm_h5"]["rolling"]
    rows = [
        ["IC medio", num(lx["mean"], 4), num(lr["mean"], 4)],
        ["Giorni", num(lx["days"], 0), num(lr["days"], 0)],
        ["t ingenuo", num(lx["t_naive"], 1), num(lr["t_naive"], 1)],
        [f"t di Newey-West ({NW_LAGS} ritardi)", num(lx["t_nw"], 1), num(lr["t_nw"], 1)],
        ["Autocorrelazione dell'IC, ritardo 1", num(lx["acf1"], 2), num(lr["acf1"], 2)],
        [
            "Anni positivi",
            f"{lx['years_positive']}/{lx['years']}",
            f"{lr['years_positive']}/{lr['years']}",
        ],
    ]
    rows += [
        [
            f"Correlazione di rango con `{k}`",
            num(lx["rank_corr_with"][k], 2),
            num(lr["rank_corr_with"][k], 2),
        ]
        for k in SIGNAL_NAMES
    ]
    rows += [
        [
            "IC senza i 5 segnali (rev1, rev5, rev20, lowvol20, mom_12_1)",
            *(
                f"{num(w['ic_without_simple_signals'], 4)} "
                f"(t {num(w['t_nw_without_simple_signals'], 1)})"
                for w in (lx, lr)
            ),
        ]
    ]
    rows += [
        [f"IC {y}", num(lx["by_year"][y], 3), num(lr["by_year"][y], 3)]
        for y in sorted(lx["by_year"])
    ]
    ps5, top, pw, tr = (
        R["persistence_5d"],
        R["top10_replaced_every_5d"],
        R["ic_power"],
        R["lstm_training"],
    )
    same = R["lstm_h5"]["signals_same_days"]
    section(
        20,
        "Cosa ha imparato l'LSTM",
        "sezioni 1, 4.14 e lacune 1 e 3",
        "Previsione salvata (un prezzo) → rendimento previsto previsione / chiusura agg. − 1; "
        'realizzato `future_price(panel, 5, "from_open")` / chiusura agg. − 1; titoli '
        "acquistabili con previsione; IC giornaliero come in P12. Expanding: i fold che partono "
        "dal primo giorno di training; rolling: gli altri più il primo anno, che è in comune. "
        "Correlazione di rango con un segnale: correlazione di rango tra previsione e segnale, "
        "media dei giorni. IC senza i segnali: ogni giorno (almeno 20 titoli) regressione dei "
        "ranghi della previsione sui ranghi dei 5 segnali con una costante, e IC dei residui. "
        "Persistenza: correlazione di rango tra il segnale di oggi e quello di 5 sedute prima. "
        "Primi 10 cambiati: ogni 5 sedute i 10 titoli con il segnale più alto, quota che non "
        "c'era al ribilanciamento prima. Errore standard dell'IC = IC / t di Newey-West; su 3 "
        "anni = quello × √(giorni / (3 × 252)). Training: dai file json dei fold, epoca migliore "
        "e guadagno della perdita di validazione migliore sulla prima epoca.",
        table(["LSTM, 5 giorni dall'apertura", "Expanding", "Rolling"], rows),
        f"- Stessi giorni dell'expanding: bassa volatilità {num(same['lowvol20'], 4)}, momentum "
        f"12-1 {num(same['mom_12_1'], 4)}.\n"
        f"- Persistenza a 5 sedute: LSTM {num(ps5['lstm'], 2)}, momentum 12-1 "
        f"{num(ps5['mom_12_1'], 2)}, bassa volatilità {num(ps5['lowvol20'], 2)}, inversione a 5 "
        f"giorni {num(ps5['rev5'], 2)}.\n"
        f"- Primi 10 cambiati a ogni ribilanciamento di 5 sedute: LSTM {pct(top['lstm'], 0)}, "
        f"momentum a 12 mesi dei backtest {pct(top['momentum_252'], 0)}, momentum 12-1 "
        f"{pct(top['mom_12_1'], 0)}, bassa volatilità {pct(top['lowvol20'], 0)}; con 252/5 "
        f"ribilanciamenti l'anno sono {num(top['lstm'] * 252 / 5, 0)} e "
        f"{num(top['momentum_252'] * 252 / 5, 0)} portafogli interi cambiati l'anno.\n"
        f"- Errore standard dell'IC expanding: {num(pw['se_full'], 4)} su {num(pw['days'], 0)} "
        f"giorni; su 3 anni {num(pw['se_3_years'], 4)}; deviazione dell'IC annuale "
        f"{num(pw['yearly_std'], 4)}.\n"
        f"- Training: {tr['folds']} fold; epoca migliore 1 o 2 in {tr['best_epoch_1_or_2']}; "
        f"guadagno mediano sulla prima epoca {num(tr['median_gain_pct'], 2)}%.",
    )
    return "\n\n".join(parts) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "reports" / "time_series")
    parser.add_argument(
        "--lstm", type=Path, help="folder of the LSTM predictions from the open, h5"
    )
    args = parser.parse_args()
    lstm = args.lstm
    if lstm is None:
        found = sorted((ARTIFACTS_DIR / "models_from_open" / "lstm").glob("*/h5"))
        if len(found) != 1:
            parser.error(f"{len(found)} folders of LSTM predictions: choose one with --lstm")
        lstm = found[0]

    dev = load_development(PROCESSED_DIR, HOLDOUT_DIR)
    bench = load_development_benchmark(PROCESSED_DIR, HOLDOUT_DIR)
    etf = load_development_etfs(PROCESSED_DIR, HOLDOUT_DIR)
    R, ps = compute(build_panel(dev, bench), bench, etf, lstm, lambda s: print(s, flush=True))

    args.out.mkdir(parents=True, exist_ok=True)
    charts(R, args.out)
    ps.round(6).to_csv(args.out / "per_titolo.csv", index=False)
    kept = {k: v for k, v in R.items() if not k.startswith("_")}
    (args.out / "risultati.json").write_text(json.dumps(kept, indent=1, default=float) + "\n")
    (args.out / "prove.md").write_text(proofs(R))
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
