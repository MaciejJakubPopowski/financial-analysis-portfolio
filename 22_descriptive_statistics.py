
import csv
import hashlib
import json
import math

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

CUTOFF = "2026-10-31"
TOLERANCE = 1e-12

TICKERS = sorted([
    "AAPL", "JPM", "XOM", "JNJ", "WMT",
    "AMZN", "CAT", "GOOGL", "NEE", "NEM"
])

SECTOR_MAP = dict([
    ("AAPL", "XLK"),
    ("JPM", "XLF"),
    ("XOM", "XLE"),
    ("JNJ", "XLV"),
    ("WMT", "XLP"),
    ("AMZN", "XLY"),
    ("CAT", "XLI"),
    ("GOOGL", "XLC"),
    ("NEE", "XLU"),
    ("NEM", "XLB")
])

BENCHMARKS = ["SP500", "SPY"]

SECTORS = sorted(SECTOR_MAP.values())

INSTRUMENTS = TICKERS + SECTORS + BENCHMARKS

FINAL_AUDIT = (
    RESULTS / "final_analytical_data_audit.json"
)

DAILY_INPUT = (
    PROCESSED / "market_sector_daily.csv"
)

MONTHLY_INPUT = (
    PROCESSED / "market_sector_monthly.csv"
)

STATISTICS_OUTPUT = (
    RESULTS / "descriptive_statistics.csv"
)

BENCHMARK_OUTPUT = (
    RESULTS / "benchmark_performance_comparison.csv"
)

DEPENDENCE_OUTPUT = (
    RESULTS / "return_covariance_correlation.csv"
)

PATHS_OUTPUT = (
    PROCESSED / "investment_performance_paths.csv"
)

RANKING_OUTPUT = (
    RESULTS / "company_performance_ranking.csv"
)

AUDIT_OUTPUT = (
    RESULTS / "descriptive_statistics_audit.json"
)

SOURCE_HASHES = dict()

NUMERICAL_ERRORS = []

WARNINGS = []


# ============================================================
# GENERAL HELPERS
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def relative(path):

    return path.relative_to(ROOT).as_posix()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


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
        f"{label}: missing-value mask mismatch"
    )

    valid = ~np.isnan(a)

    require(
        np.isfinite(a[valid]).all()
        and np.isfinite(b[valid]).all(),
        f"{label}: nonfinite observations"
    )

    error = (
        float(np.max(np.abs(a[valid] - b[valid])))
        if valid.any()
        else 0.0
    )

    require(
        error <= TOLERANCE,
        f"{label}: numerical error {error:.6e}"
    )

    NUMERICAL_ERRORS.append(error)

    return error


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


# ============================================================
# VERIFY FINAL DATA ENGINEERING AUDIT
# ============================================================

def verify_sources():

    audit = read_json(FINAL_AUDIT)

    require(
        audit["status"] in (
            "PASS",
            "PASS_WITH_WARNINGS",
            "PASS_WITH_LIMITATIONS"
        ),
        "Final analytical audit failed"
    )

    require(
        audit["ready_for_model_estimation"] is True,
        "Analytical data not approved"
    )

    require(
        audit["data_engineering_completed"] is True,
        "Data engineering incomplete"
    )

    require(
        audit["error_count"] == 0,
        "Previous audit contains errors"
    )

    require(
        audit["analysis_cutoff"] == CUTOFF,
        "Analysis cutoff mismatch"
    )

    require(
        audit["max_absolute_numerical_error"]
        <= TOLERANCE,
        "Previous numerical tolerance exceeded"
    )

    require(
        audit["companies"] == 10
        and audit["daily_returns"] == 2500
        and audit["monthly_returns"] == 600,
        "Previous sample coverage mismatch"
    )

    hashes = audit["verified_file_sha256"]

    for path in [DAILY_INPUT, MONTHLY_INPUT]:

        key = relative(path)

        require(
            path.is_file(),
            f"Missing analytical source: {key}"
        )

        require(
            key in hashes,
            f"Unapproved analytical source: {key}"
        )

        actual = sha256(path)

        require(
            actual == hashes[key],
            f"Source SHA-256 mismatch: {key}"
        )

        SOURCE_HASHES[key] = actual

    print("Final analytical audit: PASS")

    print("Analytical source SHA-256: 2/2")

    return audit


# ============================================================
# LOAD AND VALIDATE ANALYTICAL MARKET DATA
# ============================================================

def load_market(path, frequency, expected_rows):

    frame = pd.read_csv(
        path,
        encoding="utf-8-sig"
    )

    required = [
        "ticker",
        "frequency",
        "session_date",
        "previous_session_date",
        "month",
        "sector_etf",
        "stock_return",
        "stock_log_return",
        "sp500_return",
        "spy_return",
        "sector_return",
        "ff3_rf",
        "ff3_available"
    ]

    require(
        set(required) <= set(frame.columns),
        f"{frequency}: required columns missing"
    )

    require(
        len(frame) == expected_rows * 10,
        f"{frequency}: invalid total row count"
    )

    require(
        set(frame["ticker"]) == set(TICKERS),
        f"{frequency}: company set mismatch"
    )

    require(
        frame["frequency"].eq(frequency).all(),
        f"{frequency}: frequency mismatch"
    )

    require(
        not frame.duplicated(
            ["ticker", "session_date"]
        ).any(),
        f"{frequency}: duplicate observations"
    )

    frame = frame.sort_values(
        ["ticker", "session_date"]
    ).reset_index(drop=True)

    for column in [
        "session_date",
        "previous_session_date"
    ]:

        parsed = pd.to_datetime(
            frame[column],
            format="%Y-%m-%d",
            errors="raise"
        )

        require(
            not parsed.isna().any(),
            f"{frequency}: missing dates"
        )

        frame[column] = parsed.dt.strftime(
            "%Y-%m-%d"
        )

    require(
        (
            frame["previous_session_date"]
            < frame["session_date"]
        ).all(),
        f"{frequency}: invalid previous session"
    )

    require(
        frame["session_date"].max()
        == "2026-10-30",
        f"{frequency}: incorrect final session"
    )

    columns = [
        "stock_return",
        "sp500_return",
        "spy_return",
        "sector_return"
    ]

    require(
        np.isfinite(
            frame[columns].to_numpy(dtype=float)
        ).all(),
        f"{frequency}: incomplete returns"
    )

    require(
        (frame[columns] > -1).all().all(),
        f"{frequency}: invalid returns"
    )

    verify_numeric(
        frame["stock_log_return"],
        np.log1p(frame["stock_return"]),
        f"{frequency}: stock log returns"
    )

    reference = None

    rf_expected = (
        228 if frequency == "daily" else 59
    )

    for ticker, group in frame.groupby("ticker"):

        require(
            len(group) == expected_rows,
            f"{ticker}: incorrect observation count"
        )

        require(
            group["sector_etf"]
            .eq(SECTOR_MAP[ticker]).all(),
            f"{ticker}: sector assignment mismatch"
        )

        dates = group["session_date"].tolist()

        previous = group[
            "previous_session_date"
        ].tolist()

        require(
            previous[1:] == dates[:-1],
            f"{ticker}: broken return chronology"
        )

        if reference is None:

            reference = dates

        else:

            require(
                dates == reference,
                f"{ticker}: calendar mismatch"
            )

        require(
            group["ff3_available"].isin([0, 1]).all(),
            f"{ticker}: invalid RF availability flags"
        )

        require(
            int(group["ff3_available"].sum())
            == rf_expected,
            f"{ticker}: RF sample mismatch"
        )

        require(
            group["ff3_rf"].notna().equals(
                group["ff3_available"].eq(1)
            ),
            f"{ticker}: invalid RF availability"
        )

        missing_dates = group.loc[
            group["ff3_rf"].isna(),
            "session_date"
        ]

        require(
            missing_dates.str.startswith(
                "2026-10"
            ).all(),
            f"{ticker}: unexpected RF gap"
        )

        if frequency == "monthly":

            expected_months = pd.period_range(
                "2021-11",
                "2026-10",
                freq="M"
            ).astype(str).tolist()

            require(
                group["month"].tolist()
                == expected_months,
                f"{ticker}: monthly calendar mismatch"
            )

    expected_first = (
        "2025-11-03"
        if frequency == "daily"
        else "2021-11-30"
    )

    expected_baseline = (
        "2025-10-31"
        if frequency == "daily"
        else "2021-10-29"
    )

    require(
        frame["session_date"].min() == expected_first,
        f"{frequency}: incorrect first session"
    )

    require(
        frame["previous_session_date"].min()
        == expected_baseline,
        f"{frequency}: incorrect price baseline"
    )

    print(
        f"{frequency}: {len(frame)} market rows | PASS"
    )

    return frame


# ============================================================
# BUILD UNIQUE INSTRUMENT RETURN MATRICES
# ============================================================

def build_return_matrix(frame, frequency):

    reference = frame.loc[
        frame["ticker"] == TICKERS[0]
    ].reset_index(drop=True)

    dates = reference[
        "session_date"
    ].tolist()

    baseline = reference[
        "previous_session_date"
    ].iloc[0]

    rf = reference[
        "ff3_rf"
    ].to_numpy(dtype=float)

    matrix = dict()

    for ticker, group in frame.groupby("ticker"):

        group = group.reset_index(drop=True)

        matrix[ticker] = group[
            "stock_return"
        ].to_numpy(dtype=float)

        etf = SECTOR_MAP[ticker]

        matrix[etf] = group[
            "sector_return"
        ].to_numpy(dtype=float)

        for column in [
            "sp500_return",
            "spy_return",
            "ff3_rf"
        ]:

            verify_numeric(
                group[column],
                reference[column],
                f"{frequency}: {ticker} common {column}"
            )

    matrix["SP500"] = reference[
        "sp500_return"
    ].to_numpy(dtype=float)

    matrix["SPY"] = reference[
        "spy_return"
    ].to_numpy(dtype=float)

    returns = pd.DataFrame(
        matrix,
        index=dates
    )[INSTRUMENTS]

    returns.index.name = "session_date"

    require(
        returns.shape[1] == 22,
        "Expected 22 unique instruments"
    )

    require(
        np.isfinite(
            returns.to_numpy(dtype=float)
        ).all(),
        "Invalid return matrix"
    )

    require(
        np.isfinite(rf[~np.isnan(rf)]).all(),
        "Invalid risk-free values"
    )

    return returns, rf, baseline


# ============================================================
# ASSET CLASSIFICATION
# ============================================================

def asset_type(symbol):

    if symbol in TICKERS:
        return "STOCK"

    if symbol in SECTORS:
        return "SECTOR_ETF"

    return "MARKET_BENCHMARK"


# ============================================================
# INDEPENDENT SAMPLE STANDARD DEVIATION
# ============================================================

def independent_std(values):

    values = np.asarray(
        values,
        dtype=float
    )

    require(
        len(values) >= 2,
        "Insufficient standard deviation observations"
    )

    mean = (
        math.fsum(values)
        / len(values)
    )

    variance = math.fsum(
        (float(value) - mean) ** 2
        for value in values
    ) / (len(values) - 1)

    return math.sqrt(variance)


# ============================================================
# PERFORMANCE PATH AND MAXIMUM DRAWDOWN
# ============================================================

def calculate_performance_path(
    returns,
    dates,
    baseline,
    symbol,
    frequency
):

    returns = np.asarray(
        returns,
        dtype=float
    )

    require(
        (returns > -1).all(),
        "Invalid wealth path return"
    )

    wealth = np.concatenate([
        np.array([1.0]),
        np.cumprod(1.0 + returns)
    ])

    peak = np.maximum.accumulate(wealth)

    drawdown = wealth / peak - 1.0

    cumulative = wealth[-1] - 1.0

    independent_cumulative = math.expm1(
        math.fsum(
            math.log1p(float(value))
            for value in returns
        )
    )

    verify_numeric(
        [cumulative],
        [independent_cumulative],
        f"{frequency}: {symbol} cumulative return"
    )

    independent_drawdown = []

    running_peak = 1.0

    for value in wealth:

        running_peak = max(
            running_peak,
            float(value)
        )

        independent_drawdown.append(
            float(value) / running_peak - 1.0
        )

    verify_numeric(
        drawdown,
        independent_drawdown,
        f"{frequency}: {symbol} drawdown"
    )

    trough_index = int(
        np.argmin(drawdown)
    )

    peak_index = int(
        np.argmax(
            wealth[:trough_index + 1]
        )
    )

    path_dates = [baseline] + list(dates)

    recovery_index = None

    if trough_index == 0:

        recovery_index = 0

    else:

        for position in range(
            trough_index + 1,
            len(wealth)
        ):

            if wealth[position] >= wealth[peak_index]:

                recovery_index = position

                break

    path = pd.DataFrame(
        dict(
            frequency=frequency,
            instrument=symbol,
            asset_type=asset_type(symbol),
            session_date=path_dates,
            period_return=np.concatenate([
                np.array([np.nan]),
                returns
            ]),
            wealth_index=wealth * 100.0,
            cumulative_return=wealth - 1.0,
            running_peak=peak * 100.0,
            drawdown=drawdown,
            is_baseline=[
                1
            ] + [0] * len(returns)
        )
    )

    metrics = dict(
        cumulative_return=float(cumulative),

        maximum_drawdown=float(
            -drawdown.min()
        ),

        maximum_drawdown_peak_date=(
            path_dates[peak_index]
        ),

        maximum_drawdown_trough_date=(
            path_dates[trough_index]
        ),

        maximum_drawdown_recovery_date=(
            path_dates[recovery_index]
            if recovery_index is not None
            else None
        ),

        recovered_by_sample_end=int(
            recovery_index is not None
        ),

        final_wealth_100=float(
            wealth[-1] * 100.0
        )
    )

    return path, metrics


# ============================================================
# DESCRIPTIVE STATISTICS
# ============================================================

def calculate_statistics(
    matrix,
    rf,
    baseline,
    frequency,
    annualization
):

    statistics = []

    paths = []

    rf_mask = np.isfinite(rf)

    dates = matrix.index.tolist()

    for symbol in INSTRUMENTS:

        returns = matrix[
            symbol
        ].to_numpy(dtype=float)

        n = len(returns)

        mean = float(
            np.mean(returns)
        )

        std = float(
            np.std(returns, ddof=1)
        )

        require(
            std > 0,
            f"{symbol}: zero return variance"
        )

        verify_numeric(
            [mean],
            [math.fsum(returns) / n],
            f"{frequency}: {symbol} arithmetic mean"
        )

        verify_numeric(
            [std],
            [independent_std(returns)],
            f"{frequency}: {symbol} standard deviation"
        )

        log_sum = math.fsum(
            math.log1p(float(value))
            for value in returns
        )

        geometric_mean = math.expm1(
            log_sum / n
        )

        annualized_return = math.expm1(
            log_sum * annualization / n
        )

        path, drawdown_metrics = (
            calculate_performance_path(
                returns,
                dates,
                baseline,
                symbol,
                frequency
            )
        )

        paths.append(path)

        verify_numeric(
            [geometric_mean],
            [
                (1.0 + drawdown_metrics[
                    "cumulative_return"
                ]) ** (1.0 / n) - 1.0
            ],
            f"{frequency}: {symbol} geometric mean"
        )

        # Sharpe ratio uses only observations
        # with a verified frequency-matched RF.

        excess = (
            returns[rf_mask]
            - rf[rf_mask]
        )

        excess_mean = float(
            np.mean(excess)
        )

        excess_std = float(
            np.std(excess, ddof=1)
        )

        require(
            excess_std > 0,
            f"{symbol}: zero excess return volatility"
        )

        verify_numeric(
            [excess_std],
            [independent_std(excess)],
            f"{frequency}: {symbol} excess volatility"
        )

        sharpe = (
            excess_mean
            / excess_std
            * math.sqrt(annualization)
        )

        series = pd.Series(returns)

        row = dict(
            frequency=frequency,
            instrument=symbol,
            asset_type=asset_type(symbol),

            observations=n,

            first_return_date=dates[0],

            last_return_date=dates[-1],

            price_baseline_date=baseline,

            annualization_factor=annualization,

            arithmetic_mean_return=mean,

            geometric_mean_return=geometric_mean,

            median_return=float(
                np.median(returns)
            ),

            minimum_return=float(
                np.min(returns)
            ),

            maximum_return=float(
                np.max(returns)
            ),

            variance=float(
                np.var(returns, ddof=1)
            ),

            standard_deviation=std,

            annualized_volatility=(
                std * math.sqrt(annualization)
            ),

            annualized_geometric_return=(
                annualized_return
            ),

            annualized_arithmetic_mean=(
                mean * annualization
            ),

            skewness=float(
                series.skew()
            ),

            excess_kurtosis=float(
                series.kurt()
            ),

            positive_return_share=float(
                np.mean(returns > 0)
            ),

            negative_return_share=float(
                np.mean(returns < 0)
            ),

            zero_return_share=float(
                np.mean(returns == 0)
            ),

            sharpe_observations=int(
                rf_mask.sum()
            ),

            sharpe_first_date=(
                matrix.index[rf_mask][0]
            ),

            sharpe_last_date=(
                matrix.index[rf_mask][-1]
            ),

            mean_risk_free_return=float(
                np.mean(rf[rf_mask])
            ),

            mean_excess_return=excess_mean,

            excess_return_std=excess_std,

            annualized_sharpe_ratio=float(sharpe)
        )

        row.update(drawdown_metrics)

        statistics.append(row)

    return (
        pd.DataFrame(statistics),
        pd.concat(paths, ignore_index=True)
    )


# ============================================================
# BENCHMARK COMPARISON
#
# Three comparisons per company:
# SP500, SPY and its own sector ETF.
# ============================================================

def compare_benchmarks(
    matrix,
    frequency,
    annualization
):

    records = []

    for ticker in TICKERS:

        stock = matrix[
            ticker
        ].to_numpy(dtype=float)

        for benchmark in [
            "SP500",
            "SPY",
            SECTOR_MAP[ticker]
        ]:

            market = matrix[
                benchmark
            ].to_numpy(dtype=float)

            active = stock - market

            active_mean = float(
                np.mean(active)
            )

            active_std = float(
                np.std(active, ddof=1)
            )

            require(
                active_std > 0,
                f"{ticker}/{benchmark}: zero tracking error"
            )

            verify_numeric(
                [active_std],
                [independent_std(active)],
                f"{frequency}: {ticker}/{benchmark} tracking error"
            )

            information_ratio = (
                active_mean
                / active_std
                * math.sqrt(annualization)
            )

            stock_cumulative = math.expm1(
                math.fsum(
                    math.log1p(float(value))
                    for value in stock
                )
            )

            benchmark_cumulative = math.expm1(
                math.fsum(
                    math.log1p(float(value))
                    for value in market
                )
            )

            relative_wealth = (
                (1.0 + stock_cumulative)
                / (1.0 + benchmark_cumulative)
                - 1.0
            )

            covariance = float(
                np.cov(
                    stock,
                    market,
                    ddof=1
                )[0, 1]
            )

            correlation = float(
                np.corrcoef(
                    stock,
                    market
                )[0, 1]
            )

            independent_correlation = (
                covariance
                / (
                    independent_std(stock)
                    * independent_std(market)
                )
            )

            verify_numeric(
                [correlation],
                [independent_correlation],
                f"{frequency}: {ticker}/{benchmark} correlation"
            )

            records.append(
                dict(
                    frequency=frequency,

                    ticker=ticker,

                    benchmark=benchmark,

                    observations=len(stock),

                    mean_stock_return=float(
                        np.mean(stock)
                    ),

                    mean_benchmark_return=float(
                        np.mean(market)
                    ),

                    mean_active_return=active_mean,

                    annualized_active_return=(
                        active_mean * annualization
                    ),

                    tracking_error=active_std,

                    annualized_tracking_error=(
                        active_std
                        * math.sqrt(annualization)
                    ),

                    annualized_information_ratio=(
                        information_ratio
                    ),

                    stock_cumulative_return=(
                        stock_cumulative
                    ),

                    benchmark_cumulative_return=(
                        benchmark_cumulative
                    ),

                    cumulative_return_difference=(
                        stock_cumulative
                        - benchmark_cumulative
                    ),

                    relative_wealth_return=(
                        relative_wealth
                    ),

                    covariance=covariance,

                    correlation=correlation
                )
            )

    return pd.DataFrame(records)


# ============================================================
# STOCK COVARIANCE AND CORRELATION MATRICES
# ============================================================

def calculate_dependence(
    matrix,
    frequency,
    annualization
):

    values = matrix[
        TICKERS
    ].to_numpy(dtype=float)

    covariance = np.cov(
        values,
        rowvar=False,
        ddof=1
    )

    correlation = np.corrcoef(
        values,
        rowvar=False
    )

    centered = (
        values - values.mean(axis=0)
    )

    independent_covariance = (
        centered.T @ centered
        / (len(values) - 1)
    )

    verify_numeric(
        covariance,
        independent_covariance,
        f"{frequency}: covariance matrix"
    )

    std = np.sqrt(
        np.diag(covariance)
    )

    require(
        (std > 0).all(),
        "Zero stock volatility"
    )

    independent_correlation = (
        covariance / np.outer(std, std)
    )

    verify_numeric(
        correlation,
        independent_correlation,
        f"{frequency}: correlation matrix"
    )

    verify_numeric(
        covariance,
        covariance.T,
        f"{frequency}: covariance symmetry"
    )

    verify_numeric(
        correlation,
        correlation.T,
        f"{frequency}: correlation symmetry"
    )

    verify_numeric(
        np.diag(correlation),
        np.ones(10),
        f"{frequency}: correlation diagonal"
    )

    eigenvalues = np.linalg.eigvalsh(
        covariance
    )

    require(
        eigenvalues.min() >= -TOLERANCE,
        f"{frequency}: covariance matrix not PSD"
    )

    require(
        (
            np.abs(correlation)
            <= 1.0 + TOLERANCE
        ).all(),
        "Invalid correlation coefficients"
    )

    records = []

    for i, ticker_i in enumerate(TICKERS):

        for j, ticker_j in enumerate(TICKERS):

            records.append(
                dict(
                    frequency=frequency,

                    ticker_i=ticker_i,

                    ticker_j=ticker_j,

                    observations=len(values),

                    covariance=float(
                        covariance[i, j]
                    ),

                    annualized_covariance=float(
                        covariance[i, j]
                        * annualization
                    ),

                    correlation=float(
                        correlation[i, j]
                    )
                )
            )

    diagnostics = dict(
        frequency=frequency,

        covariance_rank=int(
            np.linalg.matrix_rank(covariance)
        ),

        minimum_eigenvalue=float(
            eigenvalues.min()
        ),

        maximum_eigenvalue=float(
            eigenvalues.max()
        )
    )

    return (
        pd.DataFrame(records),
        diagnostics
    )


# ============================================================
# BUILD COMPANY PERFORMANCE RANKINGS
# ============================================================

def build_rankings(statistics):

    companies = statistics.loc[
        statistics["asset_type"] == "STOCK"
    ].copy()

    require(
        len(companies) == 20,
        "Expected 20 stock-frequency observations"
    )

    parts = []

    for frequency, group in companies.groupby(
        "frequency"
    ):

        group = group.copy()

        group["cumulative_return_rank"] = (
            group["cumulative_return"]
            .rank(
                method="average",
                ascending=False
            )
        )

        group["sharpe_rank"] = (
            group["annualized_sharpe_ratio"]
            .rank(
                method="average",
                ascending=False
            )
        )

        group["volatility_rank"] = (
            group["annualized_volatility"]
            .rank(
                method="average",
                ascending=True
            )
        )

        group["drawdown_rank"] = (
            group["maximum_drawdown"]
            .rank(
                method="average",
                ascending=True
            )
        )

        selected = group[
            [
                "frequency",
                "instrument",
                "observations",
                "cumulative_return",
                "annualized_geometric_return",
                "annualized_volatility",
                "annualized_sharpe_ratio",
                "maximum_drawdown",
                "cumulative_return_rank",
                "sharpe_rank",
                "volatility_rank",
                "drawdown_rank"
            ]
        ]

        parts.append(selected)

    result = pd.concat(
        parts,
        ignore_index=True
    )

    return result.sort_values(
        [
            "frequency",
            "cumulative_return_rank",
            "instrument"
        ]
    ).reset_index(drop=True)


# ============================================================
# INDEPENDENT CSV READ-BACK VALIDATION
# ============================================================

def save_verified_csv(frame, path):

    frame = frame.reset_index(drop=True)

    temporary = path.with_suffix(
        ".csv.tmp"
    )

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
        f"{path.name}: saved column mismatch"
    )

    require(
        len(rows) == len(frame),
        f"{path.name}: saved row count mismatch"
    )

    errors = [0.0]

    for column in frame.columns:

        expected = frame[column]

        saved = [
            row[column]
            for row in rows
        ]

        expected_missing = (
            expected.isna().to_numpy(dtype=bool)
        )

        actual_missing = np.asarray(
            [
                value == ""
                for value in saved
            ],
            dtype=bool
        )

        require(
            np.array_equal(
                expected_missing,
                actual_missing
            ),
            f"{path.name}: missing mask mismatch: {column}"
        )

        valid = ~expected_missing

        if pd.api.types.is_numeric_dtype(expected):

            actual = np.asarray(
                [
                    float(value)
                    if value != ""
                    else np.nan
                    for value in saved
                ],
                dtype=float
            )

            error = verify_numeric(
                expected.to_numpy(dtype=float),
                actual,
                f"{path.name}: {column}"
            )

            errors.append(error)

        else:

            original = (
                expected.fillna("")
                .astype(str)
                .to_numpy()
            )

            actual = np.asarray(
                saved,
                dtype=str
            )

            require(
                np.array_equal(
                    original[valid],
                    actual[valid]
                ),
                f"{path.name}: text mismatch: {column}"
            )

    temporary.replace(path)

    print(
        f"{path.name}: {len(frame)} rows | PASS"
    )

    return max(errors)


# ============================================================
# FINAL STRUCTURAL VALIDATION
# ============================================================

def validate_outputs(
    statistics,
    comparisons,
    dependence,
    paths,
    rankings
):

    require(
        len(statistics) == 44,
        "Expected 44 instrument-frequency statistics rows"
    )

    require(
        len(comparisons) == 60,
        "Expected 60 benchmark comparison rows"
    )

    require(
        len(dependence) == 200,
        "Expected 200 stock dependence rows"
    )

    require(
        len(paths) == 6864,
        "Expected 6864 performance path rows"
    )

    require(
        len(rankings) == 20,
        "Expected 20 company ranking rows"
    )

    datasets = [
        (
            statistics,
            ["frequency", "instrument"]
        ),
        (
            comparisons,
            ["frequency", "ticker", "benchmark"]
        ),
        (
            dependence,
            ["frequency", "ticker_i", "ticker_j"]
        ),
        (
            paths,
            ["frequency", "instrument", "session_date"]
        ),
        (
            rankings,
            ["frequency", "instrument"]
        )
    ]

    for frame, keys in datasets:

        require(
            not frame.duplicated(keys).any(),
            "Duplicate analytical output keys"
        )

        require(
            not frame[keys].isna().any().any(),
            "Missing analytical output keys"
        )

        numeric = frame.select_dtypes(
            include=np.number
        ).to_numpy(dtype=float)

        require(
            not np.isinf(numeric).any(),
            "Infinite analytical results"
        )

    for column in [
        "arithmetic_mean_return",
        "cumulative_return",
        "annualized_geometric_return",
        "annualized_volatility",
        "annualized_sharpe_ratio",
        "maximum_drawdown"
    ]:

        require(
            np.isfinite(
                statistics[column].to_numpy(dtype=float)
            ).all(),
            f"Missing key statistic: {column}"
        )

    require(
        statistics["maximum_drawdown"]
        .between(0.0, 1.0).all(),
        "Invalid maximum drawdown"
    )

    require(
        paths["drawdown"].le(0.0).all(),
        "Invalid drawdown path"
    )

    require(
        int(paths["is_baseline"].sum()) == 44,
        "Missing wealth baseline observations"
    )

    require(
        paths.loc[
            paths["is_baseline"] == 1,
            "wealth_index"
        ].eq(100.0).all(),
        "Invalid initial investment value"
    )

    require(
        paths["period_return"].isna().equals(
            paths["is_baseline"].eq(1)
        ),
        "Unexpected missing path returns"
    )

    verify_numeric(
        statistics["positive_return_share"]
        + statistics["negative_return_share"]
        + statistics["zero_return_share"],
        np.ones(len(statistics)),
        "Return sign proportions"
    )

    print("Final analytical structure: PASS")


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 75, flush=True)

    print("FINANCIAL ANALYSIS PROJECT", flush=True)

    print(
        "DESCRIPTIVE STATISTICS AND PERFORMANCE ANALYSIS",
        flush=True
    )

    print("=" * 75, flush=True)

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    PROCESSED.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 01. Verify approved analytical inputs.
    # --------------------------------------------------------

    print("\n01 | VERIFY APPROVED DATA SOURCES")

    previous_audit = verify_sources()

    # --------------------------------------------------------
    # 02. Load daily and monthly market data.
    # --------------------------------------------------------

    print("\n02 | LOAD MARKET AND SECTOR RETURNS")

    daily = load_market(
        DAILY_INPUT,
        "daily",
        250
    )

    monthly = load_market(
        MONTHLY_INPUT,
        "monthly",
        60
    )

    all_statistics = []
    all_paths = []
    all_comparisons = []
    all_dependence = []

    matrix_diagnostics = []

    # --------------------------------------------------------
    # 03. Calculate both return frequencies.
    # --------------------------------------------------------

    configurations = [
        (daily, "daily", 252),
        (monthly, "monthly", 12)
    ]

    for frame, frequency, annualization in configurations:

        print(
            f"\n03 | {frequency.upper()} PERFORMANCE"
        )

        matrix, rf, baseline = (
            build_return_matrix(
                frame,
                frequency
            )
        )

        print(
            f"Instruments: {matrix.shape[1]}/22"
        )

        print(
            f"Return observations: {len(matrix)}"
        )

        print(
            f"RF observations: "
            f"{int(np.isfinite(rf).sum())}"
        )

        statistics, paths = (
            calculate_statistics(
                matrix,
                rf,
                baseline,
                frequency,
                annualization
            )
        )

        comparisons = compare_benchmarks(
            matrix,
            frequency,
            annualization
        )

        dependence, diagnostic = (
            calculate_dependence(
                matrix,
                frequency,
                annualization
            )
        )

        all_statistics.append(statistics)
        all_paths.append(paths)
        all_comparisons.append(comparisons)
        all_dependence.append(dependence)

        matrix_diagnostics.append(
            diagnostic
        )

        print(
            f"{frequency}: performance calculations | PASS"
        )

    # --------------------------------------------------------
    # 04. Consolidate output datasets.
    # --------------------------------------------------------

    print("\n04 | CONSOLIDATE ANALYTICAL RESULTS")

    statistics = pd.concat(
        all_statistics,
        ignore_index=True
    )

    paths = pd.concat(
        all_paths,
        ignore_index=True
    )

    comparisons = pd.concat(
        all_comparisons,
        ignore_index=True
    )

    dependence = pd.concat(
        all_dependence,
        ignore_index=True
    )

    rankings = build_rankings(
        statistics
    )

    validate_outputs(
        statistics,
        comparisons,
        dependence,
        paths,
        rankings
    )

    # --------------------------------------------------------
    # 05. Methodological limitations.
    # --------------------------------------------------------

    warn(
        "SP500 is a price index; Stooq and ETF "
        "returns may use different adjustment conventions."
    )

    warn(
        "Sharpe ratios use 228 daily and 59 monthly "
        "observations because October 2026 RF is missing."
    )

    warn(
        "Annualization uses 252 trading sessions "
        "and 12 monthly periods as conventions."
    )

    warn(
        "Annualized volatility and ratios use square-root "
        "scaling, which may be inaccurate under serial dependence."
    )

    warn(
        "Monthly maximum drawdown excludes price movements "
        "between month-end observations."
    )

    warn(
        "Sector ETFs can hold the analyzed company, "
        "creating benchmark overlap."
    )

    warn(
        "Sharpe and Information ratios are historical "
        "sample estimates, not forward-looking forecasts."
    )

    warn(
        "Company rankings are descriptive and do not "
        "constitute a statistical significance test."
    )

    # --------------------------------------------------------
    # 06. Save and independently read back outputs.
    # --------------------------------------------------------

    print("\n05 | SAVE AND VERIFY OUTPUT DATASETS")

    datasets = [
        (STATISTICS_OUTPUT, statistics),
        (BENCHMARK_OUTPUT, comparisons),
        (DEPENDENCE_OUTPUT, dependence),
        (PATHS_OUTPUT, paths),
        (RANKING_OUTPUT, rankings)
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
    # 07. Central descriptive statistics audit.
    # --------------------------------------------------------

    report = dict(
        created_utc=datetime.now(
            timezone.utc
        ).isoformat(),

        script_version="1.0",

        status="PASS_WITH_WARNINGS",

        analysis_cutoff=CUTOFF,

        numerical_tolerance=TOLERANCE,

        parent_audit_sha256=sha256(FINAL_AUDIT),

        parent_audit_status=previous_audit["status"],

        companies=10,

        sector_etfs=10,

        market_benchmarks=2,

        unique_instruments=22,

        daily_observations_per_instrument=250,

        monthly_observations_per_instrument=60,

        daily_sharpe_observations=228,

        monthly_sharpe_observations=59,

        statistics_rows=len(statistics),

        benchmark_comparison_rows=len(comparisons),

        dependence_rows=len(dependence),

        performance_path_rows=len(paths),

        performance_baseline_rows=int(
            paths["is_baseline"].sum()
        ),

        ranking_rows=len(rankings),

        covariance_matrix_diagnostics=(
            matrix_diagnostics
        ),

        annualization=dict(
            daily=252,
            monthly=12
        ),

        initial_wealth=100.0,

        return_unit="decimal",

        maximum_drawdown_unit=(
            "positive decimal loss magnitude"
        ),

        path_drawdown_unit=(
            "nonpositive decimal return from running peak"
        ),

        sharpe_definition=(
            "Mean excess return divided by sample "
            "standard deviation of excess returns, annualized"
        ),

        information_ratio_definition=(
            "Mean active return divided by sample "
            "standard deviation of active returns, annualized"
        ),

        csv_readback_checks=len(saved_errors),

        max_csv_roundtrip_error=max(saved_errors),

        numerical_checks=len(NUMERICAL_ERRORS),

        max_absolute_numerical_error=maximum_error,

        duplicate_keys=0,

        error_count=0,

        warning_count=len(WARNINGS),

        warnings=WARNINGS,

        source_sha256=SOURCE_HASHES,

        output_sha256=dict(
            (relative(path), sha256(path))
            for path, frame in datasets
        ),

        methodological_notes=[
            "All original market observations preserved.",
            "No missing RF values were imputed.",
            "All returns and volatility measures stored as decimals.",
            "Variance and covariance use sample denominators n-1.",
            "Skewness and excess kurtosis use pandas sample estimators.",
            "Geometric returns calculated using logarithmic compounding.",
            "Wealth paths include the starting investment before the first return.",
            "Maximum drawdown is reported as a positive loss magnitude.",
            "Unrecovered drawdowns retain a missing recovery date.",
            "Sharpe ratios use frequency-matched RF observations.",
            "Benchmark comparisons use the full return samples.",
            "Covariance and correlation matrices include ten stocks.",
            "Historical rankings do not imply future performance.",
            "No CAPM, APT or panel regressions estimated at this stage."
        ],

        software=dict(
            pandas=pd.__version__,
            numpy=np.__version__
        )
    )

    write_json(
        AUDIT_OUTPUT,
        report
    )

    # --------------------------------------------------------
    # 08. Terminal preview of actual company results.
    # --------------------------------------------------------

    print("\nMONTHLY STOCK PERFORMANCE - FIVE YEARS")

    preview = statistics.loc[
        (statistics["frequency"] == "monthly")
        & (statistics["asset_type"] == "STOCK"),
        [
            "instrument",
            "cumulative_return",
            "annualized_geometric_return",
            "annualized_volatility",
            "maximum_drawdown",
            "annualized_sharpe_ratio"
        ]
    ].copy()

    preview = preview.sort_values(
        "cumulative_return",
        ascending=False
    )

    percentage_columns = [
        "cumulative_return",
        "annualized_geometric_return",
        "annualized_volatility",
        "maximum_drawdown"
    ]

    for column in percentage_columns:

        preview[column] = preview[column].map(
            lambda value: format(
                value,
                ".2%"
            )
        )

    preview["annualized_sharpe_ratio"] = (
        preview["annualized_sharpe_ratio"]
        .round(4)
    )

    preview.columns = [
        "Ticker",
        "Total Return",
        "Ann. Return",
        "Ann. Volatility",
        "Max Drawdown",
        "Sharpe"
    ]

    print(
        preview.to_string(index=False)
    )

    # --------------------------------------------------------
    # 09. Final terminal summary.
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print(
        "DESCRIPTIVE STATISTICS AND PERFORMANCE SUMMARY"
    )

    print("=" * 75)

    print("Companies: 10/10")
    print("Sector ETFs: 10/10")
    print("Market benchmarks: 2/2")
    print("Unique instruments: 22/22")

    print(
        f"Verified source files: {len(SOURCE_HASHES)}/2"
    )

    print("Daily observations per instrument: 250/250")
    print("Monthly observations per instrument: 60/60")
    print("Daily Sharpe observations: 228/250")
    print("Monthly Sharpe observations: 59/60")

    print("-" * 75)

    print(
        f"Descriptive statistics rows: "
        f"{len(statistics)}/44"
    )

    print(
        f"Benchmark comparison rows: "
        f"{len(comparisons)}/60"
    )

    print(
        f"Covariance and correlation rows: "
        f"{len(dependence)}/200"
    )

    print(
        f"Investment performance path rows: "
        f"{len(paths)}/6864"
    )

    print(
        f"Company ranking rows: "
        f"{len(rankings)}/20"
    )

    print("-" * 75)

    for item in matrix_diagnostics:

        print(
            f"{item['frequency'].upper()} covariance rank: "
            f"{item['covariance_rank']}/10"
        )

    print(
        f"CSV read-back checks: "
        f"{len(saved_errors)}/5"
    )

    print(
        f"Numerical checks: "
        f"{len(NUMERICAL_ERRORS)}"
    )

    print(
        f"Maximum CSV round-trip error: "
        f"{max(saved_errors):.3e}"
    )

    print(
        f"Maximum numerical error: "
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
            f"\nANALYSIS FAILED: {error}",
            flush=True
        )

        raise
