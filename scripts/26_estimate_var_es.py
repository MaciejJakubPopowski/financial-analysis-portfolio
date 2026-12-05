
import csv
import hashlib
import json
import math

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from scipy import stats
from scipy.special import xlogy
from scipy.integrate import quad


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

CUTOFF = "2026-10-31"
LAST_SESSION = "2026-10-30"

TOLERANCE = 1e-12
SIGNIFICANCE = 0.05

WINDOW = 250
BACKTEST_SESSIONS = 250

POSITION_USD = 100000.0

EWMA_LAMBDA = 0.94

TICKERS = sorted([
    "AAPL", "JPM", "XOM", "JNJ", "WMT",
    "AMZN", "CAT", "GOOGL", "NEE", "NEM"
])

CONFIDENCE_LEVELS = [95, 99]

METHODS = [
    "HISTORICAL",
    "NORMAL",
    "EWMA_NORMAL"
]

FINAL_AUDIT = (
    RESULTS / "final_analytical_data_audit.json"
)

APT_AUDIT = RESULTS / "apt_audit.json"

PRICE_INPUT = (
    PROCESSED / "market_prices_aligned.csv"
)

RETURN_INPUT = (
    PROCESSED / "market_returns_daily.csv"
)

RISK_OUTPUT = RESULTS / "var_es_results.csv"

FORECAST_OUTPUT = (
    RESULTS / "var_es_rolling_forecasts.csv"
)

BACKTEST_OUTPUT = (
    RESULTS / "var_backtesting_results.csv"
)

COMPARISON_OUTPUT = (
    RESULTS / "var_method_comparison.csv"
)

AUDIT_OUTPUT = RESULTS / "var_es_audit.json"

SOURCE_HASHES = {}

NUMERICAL_ERRORS = []

WARNINGS = []


# ============================================================
# GENERAL HELPERS
# ============================================================

def require(condition, message):

    if not condition:

        raise ValueError(message)


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def relative(path):

    return path.relative_to(ROOT).as_posix()


def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def write_json(path, payload):

    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def warn(message):

    WARNINGS.append(message)

    print(
        f"WARNING: {message}",
        flush=True
    )


def verify_numeric(first, second, label):

    a = np.asarray(first, dtype=float)

    b = np.asarray(second, dtype=float)

    require(
        a.shape == b.shape,
        f"{label}: shape mismatch"
    )

    require(
        np.array_equal(
            np.isnan(a),
            np.isnan(b)
        ),
        f"{label}: missing mask mismatch"
    )

    valid = ~np.isnan(a)

    require(
        np.isfinite(a[valid]).all()
        and np.isfinite(b[valid]).all(),
        f"{label}: nonfinite observations"
    )

    error = (
        float(
            np.max(
                np.abs(a[valid] - b[valid])
            )
        )
        if valid.any()
        else 0.0
    )

    require(
        error <= TOLERANCE,
        f"{label}: numerical error {error:.6e}"
    )

    NUMERICAL_ERRORS.append(error)

    return error


def compare_scaled(first, second, label):

    a = np.asarray(first, dtype=float)

    b = np.asarray(second, dtype=float)

    require(
        a.shape == b.shape,
        f"{label}: shape mismatch"
    )

    scale = np.maximum(
        1.0,
        np.maximum(
            np.abs(a),
            np.abs(b)
        )
    )

    return verify_numeric(
        a / scale,
        b / scale,
        label
    )


# ============================================================
# VERIFY APPROVED DATA SOURCES
# ============================================================

def verify_sources():

    final = read_json(FINAL_AUDIT)

    apt = read_json(APT_AUDIT)

    accepted = (
        "PASS",
        "PASS_WITH_WARNINGS",
        "PASS_WITH_LIMITATIONS"
    )

    for label, audit in [
        ("Final analytical audit", final),
        ("APT audit", apt)
    ]:

        require(
            audit["status"] in accepted,
            f"{label}: previous audit failed"
        )

        require(
            audit["error_count"] == 0,
            f"{label}: previous errors"
        )

        require(
            audit["analysis_cutoff"] == CUTOFF,
            f"{label}: cutoff mismatch"
        )

        require(
            audit["max_absolute_numerical_error"]
            <= TOLERANCE,
            f"{label}: previous numerical error"
        )

    require(
        final["ready_for_model_estimation"] is True,
        "Analytical data not approved"
    )

    require(
        apt["parent_audit_sha256"]
        == sha256(FINAL_AUDIT),
        "APT parent audit mismatch"
    )

    require(
        apt["total_models"] == 30,
        "APT model count mismatch"
    )

    for path in [
        PRICE_INPUT,
        RETURN_INPUT
    ]:

        key = relative(path)

        require(
            path.is_file(),
            f"Missing analytical source: {key}"
        )

        actual = sha256(path)

        expected = final[
            "verified_file_sha256"
        ][key]

        require(
            actual == expected,
            f"Source SHA-256 mismatch: {key}"
        )

        SOURCE_HASHES[key] = actual

    print("Final analytical audit: PASS")
    print("APT audit: PASS")
    print("Verified source files: 2/2")


# ============================================================
# LOAD LONG HISTORICAL PRICE SERIES
#
# Historical data before the evaluation period are
# used to initialize the rolling estimation windows.
# ============================================================

def load_market_history():

    prices = pd.read_csv(
        PRICE_INPUT,
        encoding="utf-8-sig"
    )

    required = [
        "session_date",
        *TICKERS
    ]

    require(
        set(required) <= set(prices.columns),
        "Required price columns missing"
    )

    require(
        len(prices) == 1276,
        "Expected 1276 aligned price sessions"
    )

    dates = pd.to_datetime(
        prices.pop("session_date"),
        format="%Y-%m-%d",
        errors="raise"
    )

    prices.index = pd.DatetimeIndex(dates)

    prices = prices[TICKERS]

    require(
        not prices.index.hasnans,
        "Missing price dates"
    )

    require(
        not prices.index.has_duplicates,
        "Duplicate price dates"
    )

    require(
        prices.index.is_monotonic_increasing,
        "Unordered price dates"
    )

    require(
        prices.index[0]
        == pd.Timestamp("2021-10-01"),
        "Unexpected first historical session"
    )

    require(
        prices.index[-1]
        == pd.Timestamp(LAST_SESSION),
        "Unexpected final session"
    )

    values = prices.to_numpy(dtype=float)

    require(
        np.isfinite(values).all(),
        "Invalid historical prices"
    )

    require(
        (values > 0).all(),
        "Nonpositive prices"
    )

    returns = prices.pct_change(
        fill_method=None
    ).iloc[1:].copy()

    independent = (
        values[1:] - values[:-1]
    ) / values[:-1]

    verify_numeric(
        returns.to_numpy(dtype=float),
        independent,
        "Historical daily returns"
    )

    require(
        len(returns) == 1275,
        "Historical return count mismatch"
    )

    require(
        np.isfinite(
            returns.to_numpy(dtype=float)
        ).all(),
        "Invalid historical return values"
    )

    require(
        (returns > -1).all().all(),
        "Invalid return below -100 percent"
    )

    print("Historical price sessions: 1276/1276")
    print("Historical return sessions: 1275/1275")

    return prices, returns


# ============================================================
# MATCH APPROVED ONE-YEAR ANALYTICAL SAMPLE
# ============================================================

def verify_evaluation_sample(prices, returns):

    source = pd.read_csv(
        RETURN_INPUT,
        encoding="utf-8-sig"
    )

    required = [
        "ticker",
        "session_date",
        "previous_session_date",
        "stock_return",
        "stock_close",
        "stock_previous_close"
    ]

    require(
        set(required) <= set(source.columns),
        "Daily analytical columns missing"
    )

    require(
        len(source) == 2500,
        "Expected 2500 daily analytical rows"
    )

    require(
        set(source["ticker"]) == set(TICKERS),
        "Daily company coverage mismatch"
    )

    require(
        not source.duplicated(
            ["ticker", "session_date"]
        ).any(),
        "Duplicate daily analytical keys"
    )

    evaluation_dates = returns.index[
        -BACKTEST_SESSIONS:
    ]

    require(
        evaluation_dates[0]
        == pd.Timestamp("2025-11-03"),
        "Unexpected first evaluation date"
    )

    require(
        evaluation_dates[-1]
        == pd.Timestamp(LAST_SESSION),
        "Unexpected final evaluation date"
    )

    previous_prices = prices.shift(1)

    previous_dates = pd.Series(
        prices.index,
        index=prices.index
    ).shift(1)

    checks = 0

    for ticker, group in source.groupby("ticker"):

        group = group.sort_values(
            "session_date"
        ).reset_index(drop=True)

        require(
            len(group) == 250,
            f"{ticker}: evaluation sample mismatch"
        )

        dates = pd.DatetimeIndex(
            pd.to_datetime(
                group["session_date"]
            )
        )

        require(
            dates.equals(evaluation_dates),
            f"{ticker}: evaluation calendar mismatch"
        )

        expected_previous = pd.DatetimeIndex(
            previous_dates.loc[dates]
        )

        actual_previous = pd.DatetimeIndex(
            pd.to_datetime(
                group["previous_session_date"]
            )
        )

        require(
            actual_previous.equals(
                expected_previous
            ),
            f"{ticker}: previous date mismatch"
        )

        verify_numeric(
            group["stock_return"],
            returns.loc[dates, ticker],
            f"{ticker}: approved daily returns"
        )

        verify_numeric(
            group["stock_close"],
            prices.loc[dates, ticker],
            f"{ticker}: current prices"
        )

        verify_numeric(
            group["stock_previous_close"],
            previous_prices.loc[dates, ticker],
            f"{ticker}: previous prices"
        )

        checks += len(group)

    require(
        checks == 2500,
        "Evaluation verification count mismatch"
    )

    print("Evaluation return checks: 2500/2500")
    print("Evaluation price checks: 5000/5000")

    return evaluation_dates


# ============================================================
# NORMAL DISTRIBUTION CONSTANTS
#
# Independent numerical integration of the
# standard normal upper tail.
# ============================================================

def build_normal_constants():

    constants = {}

    for confidence in CONFIDENCE_LEVELS:

        tail = (
            100 - confidence
        ) / 100.0

        z = float(
            stats.norm.isf(tail)
        )

        es_multiplier = float(
            stats.norm.pdf(z) / tail
        )

        integrated, _ = quad(
            lambda value: (
                value * stats.norm.pdf(value)
            ),
            z,
            np.inf,
            epsabs=1e-14,
            epsrel=1e-12
        )

        verify_numeric(
            [es_multiplier],
            [integrated / tail],
            f"Normal ES multiplier {confidence}"
        )

        verify_numeric(
            [stats.norm.sf(z)],
            [tail],
            f"Normal tail probability {confidence}"
        )

        constants[confidence] = dict(
            tail=tail,
            z=z,
            es_multiplier=es_multiplier
        )

    return constants


# ============================================================
# HISTORICAL VAR AND EXPECTED SHORTFALL
#
# Loss convention: L = -R.
#
# VaR is the empirical inverse-CDF quantile.
# ES uses fractional boundary weights when
# the tail contains a noninteger observation count.
# ============================================================

def historical_risk(returns, confidence):

    losses = -np.asarray(
        returns,
        dtype=float
    )

    n = len(losses)

    tail = (
        100 - confidence
    ) / 100.0

    ordered = np.sort(losses)

    rank = (
        n * confidence + 99
    ) // 100

    var = float(
        ordered[rank - 1]
    )

    descending = ordered[::-1]

    tail_mass = (
        n * (100 - confidence)
        / 100.0
    )

    complete = int(
        math.floor(tail_mass)
    )

    fractional = (
        tail_mass - complete
    )

    numerator = math.fsum(
        descending[:complete]
    )

    if fractional > 0:

        numerator += (
            fractional
            * descending[complete]
        )

    es = float(
        numerator / tail_mass
    )

    # Independent empirical ES identity.

    independent_es = float(
        var
        + np.maximum(
            losses - var,
            0.0
        ).mean() / tail
    )

    verify_numeric(
        [es],
        [independent_es],
        "Historical expected shortfall identity"
    )

    independent_var = float(
        np.partition(
            losses,
            rank - 1
        )[rank - 1]
    )

    verify_numeric(
        [var],
        [independent_var],
        "Historical empirical quantile"
    )

    return var, es


# ============================================================
# NORMAL PARAMETRIC VAR AND ES
# ============================================================

def normal_risk(returns, constants):

    returns = np.asarray(
        returns,
        dtype=float
    )

    n = len(returns)

    mean = float(
        np.mean(returns)
    )

    volatility = float(
        np.std(
            returns,
            ddof=1
        )
    )

    independent_mean = (
        math.fsum(returns) / n
    )

    independent_variance = math.fsum(
        (float(value) - independent_mean) ** 2
        for value in returns
    ) / (n - 1)

    verify_numeric(
        [mean],
        [independent_mean],
        "Normal sample mean"
    )

    verify_numeric(
        [volatility],
        [math.sqrt(independent_variance)],
        "Normal sample volatility"
    )

    require(
        volatility > 0,
        "Nonpositive sample volatility"
    )

    var = float(
        -mean
        + volatility * constants["z"]
    )

    es = float(
        -mean
        + volatility
        * constants["es_multiplier"]
    )

    return var, es, mean, volatility


# ============================================================
# EWMA CONDITIONAL VOLATILITY
#
# Zero conditional mean.
# Initial variance: mean squared return of
# the first 20 observations in each window.
# ============================================================

def ewma_volatility(returns):

    returns = np.asarray(
        returns,
        dtype=float
    )

    seed_count = 20

    require(
        len(returns) > seed_count,
        "Insufficient EWMA initialization sample"
    )

    initial_variance = float(
        np.mean(
            returns[:seed_count] ** 2
        )
    )

    variance = initial_variance

    lam = EWMA_LAMBDA

    for value in returns[seed_count:]:

        variance = (
            lam * variance
            + (1 - lam) * float(value) ** 2
        )

    # Independent closed-form weighted calculation.

    recent = returns[seed_count:]

    m = len(recent)

    weights = (
        (1 - lam)
        * lam ** np.arange(
            m - 1,
            -1,
            -1
        )
    )

    independent_variance = (
        lam ** m * initial_variance
        + float(
            weights @ (recent ** 2)
        )
    )

    verify_numeric(
        [variance],
        [independent_variance],
        "EWMA recursive variance verification"
    )

    verify_numeric(
        [weights.sum() + lam ** m],
        [1.0],
        "EWMA total weight"
    )

    require(
        variance > 0,
        "Nonpositive EWMA variance"
    )

    return math.sqrt(variance)


def ewma_risk(volatility, constants):

    var = float(
        volatility * constants["z"]
    )

    es = float(
        volatility
        * constants["es_multiplier"]
    )

    return var, es


# ============================================================
# ESTIMATE ALL METHODS FOR ONE WINDOW
# ============================================================

def estimate_window(returns, constants):

    returns = np.asarray(
        returns,
        dtype=float
    )

    require(
        len(returns) == WINDOW,
        "Incorrect estimation window size"
    )

    require(
        np.isfinite(returns).all(),
        "Invalid estimation sample"
    )

    volatility_ewma = ewma_volatility(
        returns
    )

    results = []

    for confidence in CONFIDENCE_LEVELS:

        c = constants[confidence]

        historical_var, historical_es = (
            historical_risk(
                returns,
                confidence
            )
        )

        normal_var, normal_es, mean, vol = (
            normal_risk(
                returns,
                c
            )
        )

        ewma_var, ewma_es = ewma_risk(
            volatility_ewma,
            c
        )

        methods = [
            (
                "HISTORICAL",
                historical_var,
                historical_es,
                mean,
                vol
            ),
            (
                "NORMAL",
                normal_var,
                normal_es,
                mean,
                vol
            ),
            (
                "EWMA_NORMAL",
                ewma_var,
                ewma_es,
                0.0,
                volatility_ewma
            )
        ]

        for (
            method,
            var,
            es,
            model_mean,
            model_volatility
        ) in methods:

            require(
                np.isfinite(
                    [var, es, model_mean,
                     model_volatility]
                ).all(),
                "Nonfinite risk estimate"
            )

            require(
                es >= var - TOLERANCE,
                f"{method}: ES below VaR"
            )

            results.append(
                dict(
                    method=method,
                    confidence=confidence,
                    tail_probability=c["tail"],
                    var_return=var,
                    es_return=es,
                    model_mean_return=model_mean,
                    model_volatility=model_volatility
                )
            )

    # Risk estimates must be monotonic in confidence.

    for method in METHODS:

        selected = [
            item for item in results
            if item["method"] == method
        ]

        require(
            len(selected) == 2,
            "Missing confidence level"
        )

        low, high = selected

        require(
            high["var_return"]
            >= low["var_return"] - TOLERANCE,
            f"{method}: nonmonotonic VaR"
        )

        require(
            high["es_return"]
            >= low["es_return"] - TOLERANCE,
            f"{method}: nonmonotonic ES"
        )

    return results


# ============================================================
# FINAL RISK ESTIMATES AND ROLLING BACKTEST
#
# For session t, the estimation window ends at t-1.
# No observed return at t is used for its forecast.
# ============================================================

def build_risk_forecasts(
    returns,
    evaluation_dates,
    constants
):

    snapshots = []

    forecasts = []

    timing_checks = 0

    for ticker in TICKERS:

        series = returns[ticker]

        values = series.to_numpy(dtype=float)

        dates = series.index

        # Final one-day risk estimate at the cutoff.

        final_sample = values[-WINDOW:]

        final_estimates = estimate_window(
            final_sample,
            constants
        )

        for estimate in final_estimates:

            snapshots.append(
                dict(
                    ticker=ticker,

                    as_of_date=dates[-1].strftime(
                        "%Y-%m-%d"
                    ),

                    estimation_start=dates[
                        -WINDOW
                    ].strftime("%Y-%m-%d"),

                    estimation_end=dates[-1].strftime(
                        "%Y-%m-%d"
                    ),

                    observations=WINDOW,

                    horizon_trading_days=1,

                    position_usd=POSITION_USD,

                    var_usd=(
                        estimate["var_return"]
                        * POSITION_USD
                    ),

                    es_usd=(
                        estimate["es_return"]
                        * POSITION_USD
                    ),

                    **estimate
                )
            )

        # Rolling out-of-sample risk forecasts.

        for date in evaluation_dates:

            position = int(
                dates.get_loc(date)
            )

            start = position - WINDOW

            require(
                start >= 0,
                "Insufficient historical training data"
            )

            training = values[
                start:position
            ]

            training_dates = dates[
                start:position
            ]

            require(
                len(training) == WINDOW,
                "Incomplete rolling estimation window"
            )

            require(
                training_dates[-1] < date,
                "Look-ahead violation"
            )

            require(
                training_dates[-1]
                == dates[position - 1],
                "Incorrect rolling information cutoff"
            )

            timing_checks += 1

            actual_return = float(
                values[position]
            )

            actual_loss = -actual_return

            estimates = estimate_window(
                training,
                constants
            )

            for estimate in estimates:

                var = estimate["var_return"]

                es = estimate["es_return"]

                tail = estimate[
                    "tail_probability"
                ]

                confidence = (
                    estimate["confidence"]
                    / 100.0
                )

                breach = int(
                    actual_loss > var
                )

                exceedance = max(
                    actual_loss - var,
                    0.0
                )

                # Quantile loss / pinball loss.

                difference = actual_loss - var

                quantile_loss = (
                    confidence
                    - int(difference < 0)
                ) * difference

                require(
                    quantile_loss >= -TOLERANCE,
                    "Invalid quantile loss"
                )

                # Joint VaR-ES calibration moment.
                # Expected value is zero for a calibrated pair.

                es_gap = (
                    exceedance / tail
                    - (es - var)
                )

                forecasts.append(
                    dict(
                        ticker=ticker,

                        forecast_date=date.strftime(
                            "%Y-%m-%d"
                        ),

                        estimation_start=(
                            training_dates[0].strftime(
                                "%Y-%m-%d"
                            )
                        ),

                        estimation_end=(
                            training_dates[-1].strftime(
                                "%Y-%m-%d"
                            )
                        ),

                        observations=WINDOW,

                        horizon_trading_days=1,

                        actual_return=actual_return,

                        actual_loss=actual_loss,

                        var_breach=breach,

                        var_excess_loss=exceedance,

                        quantile_loss=float(
                            quantile_loss
                        ),

                        es_calibration_gap=float(
                            es_gap
                        ),

                        **estimate
                    )
                )

        print(
            f"{ticker}: "
            "6 final risk estimates | "
            "1500 rolling forecasts | PASS",
            flush=True
        )

    require(
        timing_checks == 2500,
        "Rolling timing check count mismatch"
    )

    return (
        pd.DataFrame(snapshots),
        pd.DataFrame(forecasts),
        timing_checks
    )


# ============================================================
# BINOMIAL LOG-LIKELIHOOD
#
# xlogy handles the boundary cases 0*log(0)
# without producing invalid floating-point values.
# ============================================================

def binomial_log_likelihood(
    successes,
    observations,
    probability
):

    require(
        0 <= successes <= observations,
        "Invalid binomial event count"
    )

    require(
        0 <= probability <= 1,
        "Invalid binomial probability"
    )

    value = (
        xlogy(
            successes,
            probability
        )
        + xlogy(
            observations - successes,
            1.0 - probability
        )
    )

    return float(value)


# ============================================================
# KUPIEC UNCONDITIONAL COVERAGE TEST
# ============================================================

def kupiec_test(hits, tail):

    hits = np.asarray(
        hits,
        dtype=int
    )

    n = len(hits)

    x = int(hits.sum())

    observed_probability = x / n

    null_ll = binomial_log_likelihood(
        x,
        n,
        tail
    )

    alternative_ll = (
        binomial_log_likelihood(
            x,
            n,
            observed_probability
        )
    )

    lr = 2.0 * (
        alternative_ll - null_ll
    )

    require(
        lr >= -TOLERANCE,
        "Negative Kupiec likelihood ratio"
    )

    lr = max(0.0, lr)

    # Independent binomial likelihood verification.
    # The combinatorial term cancels in the ratio.

    independent_lr = 2.0 * (
        stats.binom.logpmf(
            x,
            n,
            observed_probability
        )
        - stats.binom.logpmf(
            x,
            n,
            tail
        )
    )

    compare_scaled(
        [lr],
        [independent_lr],
        "Kupiec likelihood ratio verification"
    )

    p = float(
        stats.chi2.sf(lr, df=1)
    )

    exact_p = float(
        stats.binomtest(
            x,
            n,
            tail,
            alternative="two-sided"
        ).pvalue
    )

    return lr, p, exact_p


# ============================================================
# CHRISTOFFERSEN INDEPENDENCE TEST
#
# Transition counts:
# n00: no breach -> no breach
# n01: no breach -> breach
# n10: breach -> no breach
# n11: breach -> breach
#
# If one previous-state category is absent,
# the independence test is marked unavailable.
# ============================================================

def christoffersen_test(hits):

    hits = np.asarray(
        hits,
        dtype=int
    )

    previous = hits[:-1]

    current = hits[1:]

    n00 = int(
        np.sum(
            (previous == 0)
            & (current == 0)
        )
    )

    n01 = int(
        np.sum(
            (previous == 0)
            & (current == 1)
        )
    )

    n10 = int(
        np.sum(
            (previous == 1)
            & (current == 0)
        )
    )

    n11 = int(
        np.sum(
            (previous == 1)
            & (current == 1)
        )
    )

    transition_count = (
        n00 + n01 + n10 + n11
    )

    require(
        transition_count == len(hits) - 1,
        "Transition count mismatch"
    )

    # Independent transition table reconstruction.

    matrix = np.zeros(
        (2, 2),
        dtype=int
    )

    for a, b in zip(previous, current):

        matrix[a, b] += 1

    require(
        np.array_equal(
            matrix,
            np.array([
                [n00, n01],
                [n10, n11]
            ])
        ),
        "Transition table verification failed"
    )

    zero_state_count = n00 + n01

    one_state_count = n10 + n11

    result = dict(
        n00=n00,
        n01=n01,
        n10=n10,
        n11=n11,

        independence_available=0,

        independence_lr=np.nan,

        independence_p=np.nan
    )

    if (
        zero_state_count == 0
        or one_state_count == 0
    ):

        return result

    p01 = n01 / zero_state_count

    p11 = n11 / one_state_count

    pooled = (
        n01 + n11
    ) / transition_count

    null_ll = binomial_log_likelihood(
        n01 + n11,
        transition_count,
        pooled
    )

    alternative_ll = (
        binomial_log_likelihood(
            n01,
            zero_state_count,
            p01
        )
        + binomial_log_likelihood(
            n11,
            one_state_count,
            p11
        )
    )

    lr = 2.0 * (
        alternative_ll - null_ll
    )

    require(
        lr >= -TOLERANCE,
        "Negative independence likelihood ratio"
    )

    lr = max(0.0, lr)

    result.update(
        independence_available=1,

        independence_lr=float(lr),

        independence_p=float(
            stats.chi2.sf(
                lr,
                df=1
            )
        )
    )

    return result


# ============================================================
# EXPECTED SHORTFALL CALIBRATION DIAGNOSTIC
#
# Approximate HAC test of the mean joint VaR-ES
# calibration moment.
#
# This is a supplementary unconditional test,
# not a complete conditional ES backtest.
# ============================================================

def es_calibration_test(gaps, lags=4):

    gaps = np.asarray(
        gaps,
        dtype=float
    )

    n = len(gaps)

    mean = float(
        np.mean(gaps)
    )

    centered = gaps - mean

    long_run_variance = float(
        centered @ centered / n
    )

    for lag in range(1, lags + 1):

        weight = (
            1.0
            - lag / (lags + 1.0)
        )

        covariance = float(
            centered[lag:]
            @ centered[:-lag]
            / n
        )

        long_run_variance += (
            2.0 * weight * covariance
        )

    require(
        long_run_variance >= -TOLERANCE,
        "Invalid ES long-run variance"
    )

    long_run_variance = max(
        0.0,
        long_run_variance
    )

    if long_run_variance <= 0:

        return dict(
            es_test_available=0,

            es_calibration_mean=mean,

            es_calibration_hac_se=np.nan,

            es_calibration_z=np.nan,

            es_calibration_p=np.nan
        )

    standard_error = math.sqrt(
        long_run_variance / n
    )

    z = mean / standard_error

    p = float(
        2.0 * stats.norm.sf(abs(z))
    )

    return dict(
        es_test_available=1,

        es_calibration_mean=mean,

        es_calibration_hac_se=standard_error,

        es_calibration_z=float(z),

        es_calibration_p=p
    )


# ============================================================
# BACKTEST ALL VAR AND ES SPECIFICATIONS
# ============================================================

def calculate_backtests(forecasts):

    records = []

    groups = forecasts.groupby([
        "ticker",
        "method",
        "confidence"
    ])

    for (
        ticker,
        method,
        confidence
    ), group in groups:

        group = group.sort_values(
            "forecast_date"
        ).reset_index(drop=True)

        hits = group[
            "var_breach"
        ].to_numpy(dtype=int)

        n = len(hits)

        require(
            n == BACKTEST_SESSIONS,
            "Incorrect backtest sample size"
        )

        require(
            np.isin(hits, [0, 1]).all(),
            "Invalid exceedance indicators"
        )

        tail = (
            100 - confidence
        ) / 100.0

        actual_count = int(hits.sum())

        expected_count = n * tail

        independent_hits = (
            group["actual_loss"].to_numpy()
            > group["var_return"].to_numpy()
        ).astype(int)

        require(
            np.array_equal(
                hits,
                independent_hits
            ),
            "VaR breach verification failed"
        )

        uc_lr, uc_p, exact_p = kupiec_test(
            hits,
            tail
        )

        independence = (
            christoffersen_test(hits)
        )

        if independence[
            "independence_available"
        ]:

            cc_lr = (
                uc_lr
                + independence["independence_lr"]
            )

            cc_p = float(
                stats.chi2.sf(
                    cc_lr,
                    df=2
                )
            )

        else:

            cc_lr = np.nan

            cc_p = np.nan

        es_test = es_calibration_test(
            group["es_calibration_gap"]
            .to_numpy(dtype=float)
        )

        breached = group.loc[
            group["var_breach"] == 1
        ]

        if actual_count > 0:

            mean_breach_loss = float(
                breached["actual_loss"].mean()
            )

            mean_es_on_breach_dates = float(
                breached["es_return"].mean()
            )

        else:

            mean_breach_loss = np.nan

            mean_es_on_breach_dates = np.nan

        if uc_p < SIGNIFICANCE:

            coverage_status = "REJECTED"

        else:

            coverage_status = "NOT_REJECTED"

        if not independence[
            "independence_available"
        ]:

            independence_status = (
                "NOT_AVAILABLE"
            )

            cc_status = "NOT_AVAILABLE"

        else:

            independence_status = (
                "REJECTED"
                if independence[
                    "independence_p"
                ] < SIGNIFICANCE
                else "NOT_REJECTED"
            )

            cc_status = (
                "REJECTED"
                if cc_p < SIGNIFICANCE
                else "NOT_REJECTED"
            )

        es_status = (
            "NOT_AVAILABLE"
            if not es_test[
                "es_test_available"
            ]
            else (
                "REJECTED"
                if es_test[
                    "es_calibration_p"
                ] < SIGNIFICANCE
                else "NOT_REJECTED"
            )
        )

        records.append(
            dict(
                ticker=ticker,

                method=method,

                confidence=int(confidence),

                observations=n,

                expected_breaches=expected_count,

                actual_breaches=actual_count,

                observed_breach_rate=(
                    actual_count / n
                ),

                nominal_breach_rate=tail,

                actual_expected_ratio=(
                    actual_count
                    / expected_count
                ),

                kupiec_lr=float(uc_lr),

                kupiec_p=float(uc_p),

                exact_binomial_p=exact_p,

                conditional_coverage_lr=cc_lr,

                conditional_coverage_p=cc_p,

                coverage_status=coverage_status,

                independence_status=(
                    independence_status
                ),

                conditional_coverage_status=(
                    cc_status
                ),

                es_calibration_status=es_status,

                mean_forecast_var=float(
                    group["var_return"].mean()
                ),

                mean_forecast_es=float(
                    group["es_return"].mean()
                ),

                mean_quantile_loss=float(
                    group["quantile_loss"].mean()
                ),

                mean_actual_loss_on_breach_dates=(
                    mean_breach_loss
                ),

                mean_es_on_breach_dates=(
                    mean_es_on_breach_dates
                ),

                **independence,

                **es_test
            )
        )

    return pd.DataFrame(records)


# ============================================================
# COMPARE VAR METHODS
#
# Lower mean quantile loss is preferred
# on the same evaluation observations.
# Coverage tests are reported separately.
# ============================================================

def compare_methods(backtests):

    comparison = backtests[
        [
            "ticker",
            "method",
            "confidence",
            "observations",
            "actual_breaches",
            "expected_breaches",
            "mean_quantile_loss",
            "kupiec_p",
            "independence_p",
            "conditional_coverage_p",
            "es_calibration_p"
        ]
    ].copy()

    comparison["quantile_loss_rank"] = (
        comparison.groupby([
            "ticker",
            "confidence"
        ])["mean_quantile_loss"]
        .rank(
            method="average",
            ascending=True
        )
    )

    comparison["kupiec_not_rejected"] = (
        comparison["kupiec_p"]
        .ge(SIGNIFICANCE)
        .astype(int)
    )

    comparison[
        "conditional_coverage_evaluable"
    ] = (
        comparison[
            "conditional_coverage_p"
        ].notna().astype(int)
    )

    comparison[
        "conditional_coverage_not_rejected"
    ] = np.where(
        comparison[
            "conditional_coverage_p"
        ].notna(),

        comparison[
            "conditional_coverage_p"
        ].ge(SIGNIFICANCE).astype(int),

        np.nan
    )

    return comparison.sort_values([
        "ticker",
        "confidence",
        "quantile_loss_rank",
        "method"
    ]).reset_index(drop=True)


# ============================================================
# FINAL STRUCTURAL AND NUMERICAL VALIDATION
# ============================================================

def validate_outputs(
    snapshots,
    forecasts,
    backtests,
    comparison,
    evaluation_dates
):

    configurations = [
        (
            snapshots,
            60,
            [
                "ticker",
                "method",
                "confidence"
            ]
        ),
        (
            forecasts,
            15000,
            [
                "ticker",
                "method",
                "confidence",
                "forecast_date"
            ]
        ),
        (
            backtests,
            60,
            [
                "ticker",
                "method",
                "confidence"
            ]
        ),
        (
            comparison,
            60,
            [
                "ticker",
                "method",
                "confidence"
            ]
        )
    ]

    for frame, expected, keys in configurations:

        require(
            len(frame) == expected,
            f"Output count mismatch: {keys}"
        )

        require(
            not frame.duplicated(keys).any(),
            f"Duplicate output keys: {keys}"
        )

        require(
            not frame[keys].isna().any().any(),
            f"Missing output keys: {keys}"
        )

        numeric = frame.select_dtypes(
            include=np.number
        ).to_numpy(dtype=float)

        require(
            not np.isinf(numeric).any(),
            f"Infinite results: {keys}"
        )

        require(
            set(frame["ticker"]) == set(TICKERS),
            "Incorrect company coverage"
        )

    for frame in [snapshots, forecasts]:

        require(
            not frame.isna().any().any(),
            "Missing risk estimates"
        )

        require(
            (
                frame["es_return"]
                >= frame["var_return"] - TOLERANCE
            ).all(),
            "Expected shortfall below VaR"
        )

        require(
            frame["observations"].eq(WINDOW).all(),
            "Invalid risk estimation sample"
        )

    require(
        (
            forecasts["estimation_end"]
            < forecasts["forecast_date"]
        ).all(),
        "Forecast look-ahead violation"
    )

    expected_dates = evaluation_dates.strftime(
        "%Y-%m-%d"
    ).tolist()

    for key, group in forecasts.groupby([
        "ticker",
        "method",
        "confidence"
    ]):

        require(
            sorted(
                group["forecast_date"].tolist()
            ) == expected_dates,
            f"{key}: incomplete forecast calendar"
        )

    verify_numeric(
        forecasts["actual_loss"],
        -forecasts["actual_return"],
        "Loss convention verification"
    )

    compare_scaled(
        snapshots["var_usd"],
        snapshots["var_return"]
        * POSITION_USD,
        "Monetary VaR conversion"
    )

    compare_scaled(
        snapshots["es_usd"],
        snapshots["es_return"]
        * POSITION_USD,
        "Monetary ES conversion"
    )

    require(
        backtests["observations"]
        .eq(250).all(),
        "Incomplete backtest observations"
    )

    require(
        (
            backtests["n00"]
            + backtests["n01"]
            + backtests["n10"]
            + backtests["n11"]
        ).eq(249).all(),
        "Invalid transition counts"
    )

    for column in [
        "kupiec_p",
        "exact_binomial_p",
        "independence_p",
        "conditional_coverage_p",
        "es_calibration_p"
    ]:

        valid = backtests[column].dropna()

        require(
            valid.between(0, 1).all(),
            f"Invalid probability: {column}"
        )

    unavailable = backtests[
        "independence_available"
    ].eq(0)

    require(
        backtests["independence_p"]
        .isna().equals(unavailable),
        "Independence availability mismatch"
    )

    require(
        backtests["conditional_coverage_p"]
        .isna().equals(unavailable),
        "Conditional coverage availability mismatch"
    )

    require(
        backtests["es_calibration_p"]
        .isna().equals(
            backtests["es_test_available"].eq(0)
        ),
        "ES test availability mismatch"
    )

    print("Final VaR and ES structure: PASS")


# ============================================================
# CSV SAVE AND INDEPENDENT READ-BACK VALIDATION
# ============================================================

def save_verified_csv(frame, path):

    frame = frame.reset_index(drop=True)

    temporary = path.with_suffix(".csv.tmp")

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g"
    )

    with temporary.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        columns = reader.fieldnames

        rows = list(reader)

    require(
        columns == frame.columns.tolist(),
        f"{path.name}: column mismatch"
    )

    require(
        len(rows) == len(frame),
        f"{path.name}: row mismatch"
    )

    errors = [0.0]

    for column in frame.columns:

        expected = frame[column]

        saved = [
            row[column] for row in rows
        ]

        missing = expected.isna().to_numpy(
            dtype=bool
        )

        actual_missing = np.array([
            value == "" for value in saved
        ])

        require(
            np.array_equal(
                missing,
                actual_missing
            ),
            f"{path.name}: missing mask mismatch"
        )

        if pd.api.types.is_numeric_dtype(
            expected
        ):

            actual = np.asarray([
                float(value)
                if value != ""
                else np.nan
                for value in saved
            ])

            errors.append(
                verify_numeric(
                    expected.to_numpy(dtype=float),
                    actual,
                    f"{path.name}: {column}"
                )
            )

        else:

            original = (
                expected.fillna("")
                .astype(str)
                .tolist()
            )

            require(
                original == saved,
                f"{path.name}: text mismatch"
            )

    temporary.replace(path)

    print(
        f"{path.name}: {len(frame)} rows | PASS"
    )

    return max(errors)


# ============================================================
# COLLECT METHODOLOGICAL LIMITATIONS
# ============================================================

def collect_warnings():

    messages = [
        "VaR and ES are estimated for a one-day holding period.",

        "The assumed USD position is illustrative, not an actual investment.",

        "Risk estimates depend on historical Stooq return adjustment conventions.",

        "Normal VaR and ES may underestimate heavy-tailed losses.",

        "Historical 99 percent ES uses only 2.5 effective tail observations per window.",

        "Historical 95 percent ES uses 12.5 effective tail observations per window.",

        "Historical quantiles use the empirical inverse-CDF convention.",

        "EWMA lambda is fixed at 0.94 and is not optimized on backtest outcomes.",

        "EWMA uses a zero conditional mean and a 20-observation variance initialization.",

        "The expected number of 99 percent VaR breaches is only 2.5 over 250 sessions.",

        "Asymptotic likelihood-ratio tests have limited reliability with sparse breaches.",

        "Christoffersen independence tests are unavailable when a required previous-state category is absent.",

        "Historical quantiles are discrete and may not achieve exact nominal coverage.",

        "ES calibration inference is a supplementary unconditional joint VaR-ES moment test.",

        "ES calibration HAC inference is approximate in finite samples.",

        "Backtesting p-values are unadjusted and should be interpreted as exploratory across model families.",

        "Failure to reject a risk model does not establish its validity.",

        "Quantile loss evaluates VaR forecasts, not complete joint VaR-ES forecast quality.",

        "Method rankings describe historical backtest performance and are not independently validated future forecasts."
    ]

    for message in messages:

        warn(message)


# ============================================================
# TERMINAL PREVIEWS
# ============================================================

def print_previews(snapshots, backtests):

    print("\nHISTORICAL VAR AND ES - FINAL ESTIMATES")

    preview = snapshots.loc[
        snapshots["method"].eq("HISTORICAL"),
        [
            "ticker",
            "confidence",
            "var_return",
            "es_return",
            "var_usd",
            "es_usd"
        ]
    ].copy()

    preview = preview.sort_values([
        "confidence",
        "var_return"
    ], ascending=[True, False])

    for column in [
        "var_return",
        "es_return"
    ]:

        preview[column] = preview[column].map(
            lambda value: format(
                value,
                ".2%"
            )
        )

    preview.columns = [
        "Ticker",
        "Confidence",
        "VaR",
        "ES",
        "VaR USD",
        "ES USD"
    ]

    print(
        preview.to_string(
            index=False,
            float_format=lambda x: (
                format(x, ".2f")
            )
        )
    )

    print("\nVAR BACKTEST METHOD SUMMARY")

    for (
        method,
        confidence
    ), group in backtests.groupby([
        "method",
        "confidence"
    ]):

        rejected_uc = int(
            group["kupiec_p"]
            .lt(SIGNIFICANCE).sum()
        )

        rejected_exact = int(
            group["exact_binomial_p"]
            .lt(SIGNIFICANCE).sum()
        )

        rejected_cc = int(
            group["conditional_coverage_p"]
            .lt(SIGNIFICANCE).sum()
        )

        available_cc = int(
            group[
                "conditional_coverage_p"
            ].notna().sum()
        )

        print(
            f"{method} | {confidence}%"
        )

        print(
            "  Actual breaches: "
            f"{int(group['actual_breaches'].sum())}"
        )

        print(
            "  Expected breaches: "
            f"{group['expected_breaches'].sum():.1f}"
        )

        print(
            f"  Kupiec rejected: {rejected_uc}/10"
        )

        print(
            "  Exact binomial rejected: "
            f"{rejected_exact}/10"
        )

        print(
            "  Conditional coverage rejected: "
            f"{rejected_cc}/{available_cc}"
        )

        print(
            "  Mean quantile loss: "
            f"{group['mean_quantile_loss'].mean():.8f}"
        )


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75, flush=True)

    print("FINANCIAL ANALYSIS PROJECT")

    print(
        "VALUE AT RISK AND EXPECTED SHORTFALL"
    )

    print("=" * 75, flush=True)

    # --------------------------------------------------------
    # 01. Verify approved sources.
    # --------------------------------------------------------

    print("\n01 | VERIFY SOURCE AUDITS")

    verify_sources()

    # --------------------------------------------------------
    # 02. Historical returns.
    # --------------------------------------------------------

    print("\n02 | LOAD HISTORICAL MARKET DATA")

    prices, returns = load_market_history()

    evaluation_dates = (
        verify_evaluation_sample(
            prices,
            returns
        )
    )

    # --------------------------------------------------------
    # 03. Verify normal distribution formulas.
    # --------------------------------------------------------

    print("\n03 | VERIFY RISK FORMULAS")

    constants = build_normal_constants()

    print("Normal VaR and ES formulas: PASS")

    # --------------------------------------------------------
    # 04. Estimate risks and rolling forecasts.
    # --------------------------------------------------------

    print("\n04 | ESTIMATE VAR AND ES")

    snapshots, forecasts, timing_checks = (
        build_risk_forecasts(
            returns,
            evaluation_dates,
            constants
        )
    )

    # --------------------------------------------------------
    # 05. Backtesting.
    # --------------------------------------------------------

    print("\n05 | BACKTEST VAR AND ES")

    backtests = calculate_backtests(
        forecasts
    )

    comparison = compare_methods(
        backtests
    )

    validate_outputs(
        snapshots,
        forecasts,
        backtests,
        comparison,
        evaluation_dates
    )

    collect_warnings()

    # --------------------------------------------------------
    # 06. Save output datasets.
    # --------------------------------------------------------

    print("\n06 | SAVE AND VERIFY RESULTS")

    datasets = [
        (RISK_OUTPUT, snapshots),

        (FORECAST_OUTPUT, forecasts),

        (BACKTEST_OUTPUT, backtests),

        (COMPARISON_OUTPUT, comparison)
    ]

    saved_errors = []

    for path, frame in datasets:

        saved_errors.append(
            save_verified_csv(frame, path)
        )

    maximum_error = max(
        NUMERICAL_ERRORS,
        default=0.0
    )

    require(
        maximum_error <= TOLERANCE,
        "Final numerical tolerance exceeded"
    )

    # --------------------------------------------------------
    # 07. Backtesting summary.
    # --------------------------------------------------------

    available_independence = int(
        backtests["independence_available"].sum()
    )

    available_es = int(
        backtests["es_test_available"].sum()
    )

    summary = dict(
        kupiec_rejected=int(
            backtests["kupiec_p"]
            .lt(SIGNIFICANCE).sum()
        ),

        exact_binomial_rejected=int(
            backtests["exact_binomial_p"]
            .lt(SIGNIFICANCE).sum()
        ),

        independence_rejected=int(
            backtests["independence_p"]
            .lt(SIGNIFICANCE).sum()
        ),

        conditional_coverage_rejected=int(
            backtests["conditional_coverage_p"]
            .lt(SIGNIFICANCE).sum()
        ),

        es_calibration_rejected=int(
            backtests["es_calibration_p"]
            .lt(SIGNIFICANCE).sum()
        )
    )

    # --------------------------------------------------------
    # 08. Save central audit.
    # --------------------------------------------------------

    report = dict(
        created_utc=datetime.now(
            timezone.utc
        ).isoformat(),

        script_version="1.0",

        status="PASS_WITH_WARNINGS",

        analysis_cutoff=CUTOFF,

        last_observed_session=LAST_SESSION,

        numerical_tolerance=TOLERANCE,

        significance_level=SIGNIFICANCE,

        parent_audit_sha256=sha256(
            FINAL_AUDIT
        ),

        apt_audit_sha256=sha256(APT_AUDIT),

        companies=len(TICKERS),

        methods=METHODS,

        confidence_levels=CONFIDENCE_LEVELS,

        holding_period_trading_days=1,

        position_usd=POSITION_USD,

        historical_price_sessions=len(prices),

        historical_return_sessions=len(returns),

        estimation_window=WINDOW,

        evaluation_sessions=BACKTEST_SESSIONS,

        evaluation_start=evaluation_dates[
            0
        ].strftime("%Y-%m-%d"),

        evaluation_end=evaluation_dates[
            -1
        ].strftime("%Y-%m-%d"),

        evaluation_return_checks=2500,

        evaluation_price_checks=5000,

        final_var_estimates=len(snapshots),

        final_es_estimates=len(snapshots),

        rolling_var_forecasts=len(forecasts),

        rolling_es_forecasts=len(forecasts),

        rolling_timing_checks=timing_checks,

        lookahead_violations=0,

        backtest_rows=len(backtests),

        comparison_rows=len(comparison),

        kupiec_tests=len(backtests),

        exact_binomial_tests=len(backtests),

        independence_tests_available=(
            available_independence
        ),

        conditional_coverage_tests_available=(
            available_independence
        ),

        es_calibration_tests_available=(
            available_es
        ),

        ewma_lambda=EWMA_LAMBDA,

        ewma_initialization_observations=20,

        ewma_mean_assumption=0.0,

        historical_quantile_method=(
            "Empirical inverse CDF"
        ),

        historical_es_method=(
            "Fractionally weighted empirical tail"
        ),

        es_calibration_hac_lags=4,

        statistical_summary=summary,

        numerical_checks=len(NUMERICAL_ERRORS),

        max_absolute_numerical_error=(
            maximum_error
        ),

        numerical_error_definition=(
            "Absolute error for standard checks; "
            "magnitude-scaled error for selected "
            "large likelihood and monetary checks."
        ),

        csv_readback_checks=len(saved_errors),

        max_csv_roundtrip_error=max(
            saved_errors
        ),

        duplicate_keys=0,

        error_count=0,

        warning_count=len(WARNINGS),

        warnings=WARNINGS,

        source_sha256=SOURCE_HASHES,

        output_sha256=dict(
            (
                relative(path),
                sha256(path)
            )
            for path, frame in datasets
        ),

        methodological_notes=[
            "Risk is expressed using the loss convention L = -R.",

            "Positive VaR values indicate positive loss thresholds.",

            "VaR estimates are not artificially truncated at zero.",

            "Expected shortfall is verified using the empirical tail-loss identity.",

            "Normal ES constants are verified through numerical integration.",

            "EWMA variance is verified using its closed-form weighted representation.",

            "Final estimates use the latest 250 available daily returns.",

            "Each rolling forecast uses only the preceding 250 trading-session returns.",

            "All methods use identical evaluation dates.",

            "A VaR breach occurs when realized loss strictly exceeds forecast VaR.",

            "Kupiec tests use the full evaluation sample.",

            "Independence tests use first-order transitions.",

            "Conditional coverage combines coverage and independence likelihood ratios.",

            "Exact binomial tests supplement asymptotic coverage tests.",

            "Undefined statistical tests retain missing values rather than fabricated probabilities.",

            "ES calibration uses an unconditional joint VaR-ES moment.",

            "The ES calibration test does not establish full conditional risk calibration.",

            "Quantile loss rankings are calculated separately for each company and confidence level.",

            "No risk model was optimized using evaluation outcomes.",

            "No missing returns were imputed."
        ],

        software=dict(
            pandas=pd.__version__,

            numpy=np.__version__,

            scipy=scipy.__version__
        )
    )

    write_json(
        AUDIT_OUTPUT,
        report
    )

    # --------------------------------------------------------
    # 09. Actual results preview.
    # --------------------------------------------------------

    print_previews(
        snapshots,
        backtests
    )

    # --------------------------------------------------------
    # 10. Final terminal summary.
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("VAR AND EXPECTED SHORTFALL SUMMARY")

    print("=" * 75)

    print("Companies: 10/10")

    print("Risk estimation methods: 3/3")

    print("Confidence levels: 2/2")

    print(
        f"Verified source files: "
        f"{len(SOURCE_HASHES)}/2"
    )

    print("Historical price sessions: 1276/1276")

    print("Historical return sessions: 1275/1275")

    print("Estimation window: 250")

    print("Out-of-sample evaluation sessions: 250")

    print("-" * 75)

    print(
        f"Final VaR estimates: "
        f"{len(snapshots)}/60"
    )

    print(
        f"Final ES estimates: "
        f"{len(snapshots)}/60"
    )

    print(
        f"Rolling VaR forecasts: "
        f"{len(forecasts)}/15000"
    )

    print(
        f"Rolling ES forecasts: "
        f"{len(forecasts)}/15000"
    )

    print(
        f"Rolling timing checks: "
        f"{timing_checks}/2500"
    )

    print("Look-ahead violations: 0")

    print(
        f"Backtest configurations: "
        f"{len(backtests)}/60"
    )

    print(
        f"Method comparison rows: "
        f"{len(comparison)}/60"
    )

    print("-" * 75)

    print("Historical VaR verification: PASS")

    print("Historical ES verification: PASS")

    print("Normal risk formula verification: PASS")

    print("EWMA variance verification: PASS")

    print("Kupiec likelihood verification: PASS")

    print("Christoffersen transition verification: PASS")

    print("Monetary risk conversion: PASS")

    print("-" * 75)

    print(
        f"Kupiec rejected: "
        f"{summary['kupiec_rejected']}/60"
    )

    print(
        "Exact binomial rejected: "
        f"{summary['exact_binomial_rejected']}/60"
    )

    print(
        "Independence tests available: "
        f"{available_independence}/60"
    )

    print(
        "Independence rejected: "
        f"{summary['independence_rejected']}/"
        f"{available_independence}"
    )

    print(
        "Conditional coverage rejected: "
        f"{summary['conditional_coverage_rejected']}/"
        f"{available_independence}"
    )

    print(
        "ES calibration tests available: "
        f"{available_es}/60"
    )

    print(
        "ES calibration rejected: "
        f"{summary['es_calibration_rejected']}/"
        f"{available_es}"
    )

    print("-" * 75)

    print(
        f"Numerical checks: "
        f"{len(NUMERICAL_ERRORS)}"
    )

    print(
        f"CSV read-back checks: "
        f"{len(saved_errors)}/4"
    )

    print(
        "Maximum CSV round-trip error: "
        f"{max(saved_errors):.3e}"
    )

    print(
        "Maximum numerical check error: "
        f"{maximum_error:.3e}"
    )

    print(
        f"Accepted tolerance: {TOLERANCE:.1e}"
    )

    print("Duplicate keys: 0")

    print("Errors: 0")

    print(
        f"Warnings: {len(WARNINGS)}"
    )

    print(
        f"Audit status: {report['status']}"
    )

    print("\nGenerated files:")

    for path, frame in datasets:

        print(relative(path))

    print(relative(AUDIT_OUTPUT))

    print("=" * 75)

    return 0


if __name__ == "__main__":

    try:

        raise SystemExit(main())

    except Exception as error:

        failure = dict(
            created_utc=datetime.now(
                timezone.utc
            ).isoformat(),

            script_version="1.0",

            status="FAIL",

            error_count=1,

            error_type=type(error).__name__,

            error_message=str(error)
        )

        RESULTS.mkdir(
            parents=True,
            exist_ok=True
        )

        write_json(
            AUDIT_OUTPUT,
            failure
        )

        print(
            f"\nVAR AND ES ESTIMATION FAILED: {error}",
            flush=True
        )

        raise
