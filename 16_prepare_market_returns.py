import csv
import hashlib
import json

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

PROCESSED.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

TICKERS = [
    "AAPL", "JPM", "XOM", "JNJ", "WMT",
    "AMZN", "CAT", "GOOGL", "NEE", "NEM"
]

BENCHMARKS = ["SP500", "SPY"]
SYMBOLS = TICKERS + BENCHMARKS

CUTOFF = pd.Timestamp("2026-10-31")
LAST_SESSION = pd.Timestamp("2026-10-30")
BASE_START = pd.Timestamp("2021-10-01")
MONTHLY_START = pd.Timestamp("2021-11-01")
DAILY_START = pd.Timestamp("2025-11-01")

TOLERANCE = 1e-12

GLOBAL_AUDIT = RESULTS / "global_data_audit.json"
INVENTORY = RESULTS / "global_data_inventory.csv"

EVENT_DATA = PROCESSED / "event_study_dataset.csv"
EVENT_AUDIT = RESULTS / "event_dataset_audit.json"

PRICE_OUTPUT = PROCESSED / "market_prices_aligned.csv"
DAILY_OUTPUT = PROCESSED / "market_returns_daily.csv"
MONTHLY_OUTPUT = PROCESSED / "market_returns_monthly.csv"
AUDIT_OUTPUT = RESULTS / "market_returns_audit.json"

SOURCE_HASHES = dict()

WARNINGS = [
    "FRED SP500 is a price index. Stooq prices may have a different corporate action and dividend adjustment basis.",
    "SPY is a robustness benchmark and is not identical to the theoretical market portfolio."
]


# ============================================================
# GENERAL HELPERS
# ============================================================

def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, payload):
    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def write_csv(frame, path):
    temporary = path.with_suffix(".csv.tmp")

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
        date_format="%Y-%m-%d"
    )

    temporary.replace(path)


def max_difference(first, second):
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)

    require(
        a.shape == b.shape,
        "Comparison shape mismatch"
    )

    require(
        np.isfinite(a).all()
        and np.isfinite(b).all(),
        "Nonfinite comparison values"
    )

    return float(np.max(np.abs(a - b)))


# ============================================================
# VERIFY GLOBAL AUDIT AND INVENTORY
# ============================================================

def load_inventory():

    audit = read_json(GLOBAL_AUDIT)

    require(
        audit["status"] in (
            "PASS",
            "PASS_WITH_WARNINGS"
        ),
        "Previous global audit failed"
    )

    require(
        audit["failed_modules"] == 0,
        "Global audit contains failed modules"
    )

    require(
        audit["analysis_cutoff"]
        == CUTOFF.strftime("%Y-%m-%d"),
        "Global audit cutoff mismatch"
    )

    require(
        sha256(INVENTORY)
        == audit["inventory_sha256"],
        "Inventory SHA-256 mismatch"
    )

    with INVENTORY.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    inventory = dict(
        (row["file"], row["sha256"])
        for row in rows
    )

    require(
        len(inventory)
        == len(rows)
        == audit["registered_files"],
        "Inventory count mismatch"
    )

    print(
        f"Global inventory: {len(inventory)} registered files"
    )

    return inventory


def verify_source(path, inventory):

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    key = relative(path)

    require(
        key in inventory,
        f"File absent from inventory: {key}"
    )

    digest = sha256(path)

    require(
        digest == inventory[key],
        f"SHA-256 mismatch: {key}"
    )

    SOURCE_HASHES[key] = digest


# ============================================================
# LOAD SOURCE PRICE SERIES
# ============================================================

def load_prices(
    path,
    date_column,
    price_column,
    symbol,
    inventory,
    allow_missing=False
):

    verify_source(path, inventory)

    frame = pd.read_csv(
        path,
        encoding="utf-8-sig"
    )

    require(
        date_column in frame.columns
        and price_column in frame.columns,
        f"{symbol}: missing required columns"
    )

    dates = pd.to_datetime(
        frame[date_column],
        format="%Y-%m-%d",
        errors="raise"
    )

    values = pd.to_numeric(
        frame[price_column].replace(".", np.nan),
        errors="raise"
    )

    require(
        not dates.isna().any(),
        f"{symbol}: missing dates"
    )

    require(
        not dates.duplicated().any(),
        f"{symbol}: duplicate dates"
    )

    require(
        dates.is_monotonic_increasing,
        f"{symbol}: unordered dates"
    )

    series = pd.Series(
        values.to_numpy(dtype=float),
        index=pd.DatetimeIndex(dates),
        name=symbol
    )

    if allow_missing:
        series = series.dropna()

    require(
        not series.empty,
        f"{symbol}: empty price series"
    )

    require(
        np.isfinite(series.to_numpy()).all(),
        f"{symbol}: invalid price values"
    )

    require(
        (series > 0).all(),
        f"{symbol}: nonpositive prices"
    )

    require(
        series.index.max() == LAST_SESSION,
        f"{symbol}: incorrect last trading session"
    )

    if symbol != "SP500":

        require(
            len(series) == 2723,
            f"{symbol}: incorrect source row count"
        )

    print(
        f"{symbol}: {len(series)} observations | PASS"
    )

    return series


# ============================================================
# BUILD COMMON PRICE MATRIX
# ============================================================

def build_price_matrix(inventory):

    sources = dict()

    for ticker in TICKERS + ["SPY"]:

        path = (
            RAW / "stooq"
            / f"{ticker.lower()}_us_d.csv"
        )

        sources[ticker] = load_prices(
            path,
            "Data",
            "Zamkniecie",
            ticker,
            inventory
        )

    sources["SP500"] = load_prices(
        RAW / "fred/SP500.csv",
        "observation_date",
        "SP500",
        "SP500",
        inventory,
        allow_missing=True
    )

    reference = sources["SPY"].loc[
        BASE_START:CUTOFF
    ].index

    require(
        len(reference) > 0,
        "Empty common calendar"
    )

    require(
        reference[0] == BASE_START,
        "Missing October 2021 baseline"
    )

    require(
        reference[-1] == LAST_SESSION,
        "Common calendar cutoff mismatch"
    )

    aligned = dict()

    for symbol in SYMBOLS:

        series = sources[symbol].loc[
            BASE_START:CUTOFF
        ]

        require(
            series.index.equals(reference),
            f"{symbol}: common calendar mismatch"
        )

        aligned[symbol] = series

    prices = pd.DataFrame(aligned)

    prices.index.name = "session_date"

    require(
        prices.shape[1] == 12,
        "Expected 12 instruments"
    )

    require(
        not prices.isna().any().any(),
        "Missing aligned prices"
    )

    return prices


# ============================================================
# CALCULATE SIMPLE AND LOG RETURNS
# ============================================================

def calculate_returns(prices):

    previous = prices.shift(1)

    simple = prices / previous - 1

    logarithmic = np.log(prices).diff()

    alternative_simple = (
        prices - previous
    ) / previous

    alternative_log = np.log1p(simple)

    simple_error = max_difference(
        simple.iloc[1:],
        alternative_simple.iloc[1:]
    )

    log_error = max_difference(
        logarithmic.iloc[1:],
        alternative_log.iloc[1:]
    )

    require(
        simple_error <= TOLERANCE,
        "Simple return validation failed"
    )

    require(
        log_error <= TOLERANCE,
        "Log return validation failed"
    )

    require(
        (simple.iloc[1:] > -1).all().all(),
        "Invalid return below or equal to -100%"
    )

    return dict(
        prices=prices,
        previous=previous,
        simple=simple,
        log=logarithmic,
        max_simple_error=simple_error,
        max_log_error=log_error
    )


# ============================================================
# MONTH-END PRICES
# ============================================================

def build_monthly_prices(prices):

    monthly = prices.groupby(
        prices.index.to_period("M"),
        sort=True
    ).tail(1)

    expected = pd.period_range(
        "2021-10",
        "2026-10",
        freq="M"
    )

    require(
        monthly.index.to_period("M").equals(expected),
        "Monthly calendar mismatch"
    )

    require(
        len(monthly) == 61,
        "Expected 61 monthly closing prices"
    )

    return monthly


# ============================================================
# INDEPENDENT MONTHLY COMPOUNDING CHECK
# ============================================================

def verify_monthly_compounding(daily, monthly):

    simple = daily["simple"].iloc[1:]
    logarithmic = daily["log"].iloc[1:]

    compounded = (
        (1 + simple)
        .groupby(simple.index.to_period("M"))
        .prod()
        - 1
    )

    log_sum = logarithmic.groupby(
        logarithmic.index.to_period("M")
    ).sum()

    periods = (
        monthly["prices"]
        .index[1:]
        .to_period("M")
    )

    compounded = compounded.reindex(periods)
    log_sum = log_sum.reindex(periods)

    simple_error = max_difference(
        compounded.to_numpy(),
        monthly["simple"].iloc[1:].to_numpy()
    )

    log_error = max_difference(
        log_sum.to_numpy(),
        monthly["log"].iloc[1:].to_numpy()
    )

    require(
        simple_error <= TOLERANCE,
        "Monthly compounded return mismatch"
    )

    require(
        log_error <= TOLERANCE,
        "Monthly log aggregation mismatch"
    )

    return dict(
        verified_simple_returns=int(compounded.size),
        verified_log_returns=int(log_sum.size),
        max_simple_difference=simple_error,
        max_log_difference=log_error
    )


# ============================================================
# BUILD LONG-FORMAT DATASET
# ============================================================

def build_long_dataset(matrices, start, frequency):

    prices = matrices["prices"]

    previous_dates = pd.Series(
        prices.index,
        index=prices.index
    ).shift(1)

    selected = prices.index[
        (prices.index >= start)
        & (prices.index <= CUTOFF)
    ]

    parts = []

    for ticker in TICKERS:

        frame = pd.DataFrame(
            dict(
                ticker=ticker,
                frequency=frequency,
                session_date=selected,
                previous_session_date=(
                    previous_dates.loc[selected].to_numpy()
                ),
                month=selected.strftime("%Y-%m")
            )
        )

        instruments = [
            ("stock", ticker),
            ("sp500", "SP500"),
            ("spy", "SPY")
        ]

        for prefix, symbol in instruments:

            frame[f"{prefix}_close"] = (
                matrices["prices"]
                .loc[selected, symbol]
                .to_numpy()
            )

            frame[f"{prefix}_previous_close"] = (
                matrices["previous"]
                .loc[selected, symbol]
                .to_numpy()
            )

            frame[f"{prefix}_return"] = (
                matrices["simple"]
                .loc[selected, symbol]
                .to_numpy()
            )

            frame[f"{prefix}_log_return"] = (
                matrices["log"]
                .loc[selected, symbol]
                .to_numpy()
            )

        parts.append(frame)

    return (
        pd.concat(parts, ignore_index=True)
        .sort_values(["ticker", "session_date"])
        .reset_index(drop=True)
    )


# ============================================================
# VALIDATE ANALYTICAL DATASETS
# ============================================================

def validate_dataset(frame, expected, frequency):

    require(
        len(frame) == expected * 10,
        f"{frequency}: incorrect total row count"
    )

    require(
        set(frame["ticker"]) == set(TICKERS),
        f"{frequency}: incorrect company set"
    )

    require(
        not frame.isna().any().any(),
        f"{frequency}: missing observations"
    )

    require(
        not frame.duplicated(
            ["ticker", "session_date"]
        ).any(),
        f"{frequency}: duplicate keys"
    )

    require(
        (
            frame["previous_session_date"]
            < frame["session_date"]
        ).all(),
        f"{frequency}: invalid previous session"
    )

    reference = frame.loc[
        frame["ticker"] == TICKERS[0],
        "session_date"
    ].tolist()

    for ticker, group in frame.groupby("ticker"):

        require(
            len(group) == expected,
            f"{ticker}: incorrect observation count"
        )

        require(
            group["session_date"].tolist() == reference,
            f"{ticker}: calendar mismatch"
        )

    numeric_columns = [
        column
        for column in frame.columns
        if column.endswith(("_close", "_return"))
    ]

    require(
        np.isfinite(
            frame[numeric_columns].to_numpy(dtype=float)
        ).all(),
        f"{frequency}: nonfinite numeric values"
    )

    return dict(
        frequency=frequency,
        companies=int(frame["ticker"].nunique()),
        rows=int(len(frame)),
        observations_per_company=expected,
        missing_values=0,
        duplicate_keys=0,
        first_session=(
            frame["session_date"]
            .min()
            .strftime("%Y-%m-%d")
        ),
        last_session=(
            frame["session_date"]
            .max()
            .strftime("%Y-%m-%d")
        )
    )


# ============================================================
# CROSS-CHECK WITH EVENT STUDY
# ============================================================

def verify_event_study(matrices, inventory):

    verify_source(EVENT_DATA, inventory)

    audit = read_json(EVENT_AUDIT)

    require(
        audit["status"] in (
            "PASS",
            "PASS_WITH_WARNINGS"
        ),
        "Previous Event Study audit failed"
    )

    require(
        sha256(EVENT_DATA) == audit["output_sha256"],
        "Event Study SHA-256 mismatch"
    )

    event = pd.read_csv(
        EVENT_DATA,
        encoding="utf-8-sig"
    )

    require(
        len(event) == 1410,
        "Expected 1410 Event Study rows"
    )

    require(
        set(event["ticker"]) == set(TICKERS),
        "Incorrect Event Study company set"
    )

    require(
        not event.duplicated(
            ["ticker", "relative_day"]
        ).any(),
        "Duplicate Event Study keys"
    )

    event["session_date"] = pd.to_datetime(
        event["session_date"],
        errors="raise"
    )

    event["previous_session_date"] = pd.to_datetime(
        event["previous_session_date"],
        errors="raise"
    )

    previous_dates = pd.Series(
        matrices["prices"].index,
        index=matrices["prices"].index
    ).shift(1)

    returns_checked = 0
    prices_checked = 0
    sessions_checked = 0
    errors = []

    for ticker, group in event.groupby("ticker"):

        sessions = pd.DatetimeIndex(
            group["session_date"]
        )

        require(
            len(group) == 141,
            f"{ticker}: invalid Event Study count"
        )

        require(
            sessions.isin(
                matrices["prices"].index
            ).all(),
            f"{ticker}: missing Event Study sessions"
        )

        expected_previous = pd.DatetimeIndex(
            previous_dates.loc[sessions]
        )

        actual_previous = pd.DatetimeIndex(
            group["previous_session_date"]
        )

        require(
            expected_previous.equals(actual_previous),
            f"{ticker}: previous session mismatch"
        )

        sessions_checked += len(group)

        instruments = [
            ("stock", ticker),
            ("sp500", "SP500"),
            ("spy", "SPY")
        ]

        for prefix, symbol in instruments:

            comparisons = [
                ("prices", "close"),
                ("previous", "previous_close"),
                ("simple", "return"),
                ("log", "log_return")
            ]

            for kind, suffix in comparisons:

                expected = (
                    matrices[kind]
                    .loc[sessions, symbol]
                    .to_numpy()
                )

                actual = pd.to_numeric(
                    group[f"{prefix}_{suffix}"],
                    errors="raise"
                ).to_numpy()

                error = max_difference(
                    expected,
                    actual
                )

                require(
                    error <= TOLERANCE,
                    f"{ticker}: {prefix} {suffix} mismatch"
                )

                errors.append(error)

                if kind in ("simple", "log"):
                    returns_checked += len(group)
                else:
                    prices_checked += len(group)

    require(
        sessions_checked == 1410,
        "Event Study session check count mismatch"
    )

    require(
        returns_checked == 8460,
        "Event Study return check count mismatch"
    )

    require(
        prices_checked == 8460,
        "Event Study price check count mismatch"
    )

    return dict(
        verified_sessions=sessions_checked,
        verified_returns=returns_checked,
        verified_prices=prices_checked,
        max_absolute_difference=max(errors),
        status="PASS"
    )


# ============================================================
# VERIFY SAVED CSV FILES
# ============================================================

def verify_saved_csv(path, expected_frame):

    saved = pd.read_csv(
        path,
        encoding="utf-8-sig",
        float_precision="round_trip"
    )

    require(
        saved.shape == expected_frame.shape,
        f"{path.name}: saved shape mismatch"
    )

    require(
        saved.columns.tolist()
        == expected_frame.columns.tolist(),
        f"{path.name}: saved column mismatch"
    )

    require(
        not saved.isna().any().any(),
        f"{path.name}: missing saved values"
    )

    numeric_columns = (
        expected_frame
        .select_dtypes(include=np.number)
        .columns
        .tolist()
    )

    error = max_difference(
        saved[numeric_columns],
        expected_frame[numeric_columns]
    )

    require(
        error <= TOLERANCE,
        f"{path.name}: saved numeric mismatch"
    )

    for column in expected_frame.columns:

        if column in numeric_columns:
            continue

        expected = expected_frame[column]

        if pd.api.types.is_datetime64_any_dtype(expected):

            expected = expected.dt.strftime("%Y-%m-%d")

        require(
            saved[column].astype(str).tolist()
            == expected.astype(str).tolist(),
            f"{path.name}: saved field mismatch: {column}"
        )

    return error


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 75, flush=True)
    print("FINANCIAL ANALYSIS PROJECT", flush=True)
    print("MARKET DATA ENGINEERING", flush=True)
    print("VERSION 2.0", flush=True)
    print("=" * 75, flush=True)

    print("\n01 | VERIFY GLOBAL INVENTORY")

    inventory = load_inventory()

    print("\n02 | LOAD SOURCE PRICES")

    prices = build_price_matrix(inventory)

    print(
        f"Aligned instruments: {len(prices.columns)}/12"
    )

    print(
        f"Common price sessions: {len(prices)}"
    )

    print("\n03 | CALCULATE DAILY RETURNS")

    daily_matrices = calculate_returns(prices)

    daily = build_long_dataset(
        daily_matrices,
        DAILY_START,
        "daily"
    )

    daily_checks = validate_dataset(
        daily,
        250,
        "daily"
    )

    print(
        f"Daily analytical rows: {len(daily)}/2500"
    )

    print("\n04 | CALCULATE MONTHLY RETURNS")

    monthly_prices = build_monthly_prices(prices)

    monthly_matrices = calculate_returns(
        monthly_prices
    )

    monthly = build_long_dataset(
        monthly_matrices,
        MONTHLY_START,
        "monthly"
    )

    monthly_checks = validate_dataset(
        monthly,
        60,
        "monthly"
    )

    print(
        f"Monthly analytical rows: {len(monthly)}/600"
    )

    print("\n05 | VERIFY MONTHLY COMPOUNDING")

    compounding = verify_monthly_compounding(
        daily_matrices,
        monthly_matrices
    )

    print(
        "Monthly compounding: PASS"
    )

    print("\n06 | EVENT STUDY CROSS-CHECK")

    event_checks = verify_event_study(
        daily_matrices,
        inventory
    )

    print(
        f"Event Study returns: "
        f"{event_checks['verified_returns']}/8460"
    )

    print(
        f"Event Study prices: "
        f"{event_checks['verified_prices']}/8460"
    )

    print("\n07 | SAVE ANALYTICAL DATASETS")

    datasets = [
        (PRICE_OUTPUT, prices.reset_index()),
        (DAILY_OUTPUT, daily),
        (MONTHLY_OUTPUT, monthly)
    ]

    saved_errors = []

    for path, frame in datasets:

        write_csv(frame, path)

        error = verify_saved_csv(path, frame)

        saved_errors.append(error)

        print(
            f"{path.name}: {len(frame)} rows | PASS"
        )

    max_error = max(
        daily_matrices["max_simple_error"],
        daily_matrices["max_log_error"],
        monthly_matrices["max_simple_error"],
        monthly_matrices["max_log_error"],
        compounding["max_simple_difference"],
        compounding["max_log_difference"],
        event_checks["max_absolute_difference"],
        *saved_errors
    )

    require(
        max_error <= TOLERANCE,
        "Final numerical tolerance exceeded"
    )

    require(
        len(SOURCE_HASHES) == 13,
        "Incorrect verified source file count"
    )

    output_hashes = dict(
        (relative(path), sha256(path))
        for path, frame in datasets
    )

    report = dict(
        created_utc=datetime.now(
            timezone.utc
        ).isoformat(),

        script_version="2.0",

        status="PASS_WITH_WARNINGS",

        analysis_cutoff=CUTOFF.strftime("%Y-%m-%d"),

        companies=TICKERS,

        benchmarks=BENCHMARKS,

        return_unit="decimal",

        numerical_tolerance=TOLERANCE,

        aligned_price_sessions=int(len(prices)),

        aligned_instruments=int(len(prices.columns)),

        daily=daily_checks,

        monthly=monthly_checks,

        daily_return_checks=dict(
            max_simple_error=(
                daily_matrices["max_simple_error"]
            ),
            max_log_error=(
                daily_matrices["max_log_error"]
            )
        ),

        monthly_return_checks=dict(
            max_simple_error=(
                monthly_matrices["max_simple_error"]
            ),
            max_log_error=(
                monthly_matrices["max_log_error"]
            )
        ),

        monthly_compounding_checks=compounding,

        event_study_cross_check=event_checks,

        saved_csv_max_error=max(saved_errors),

        max_absolute_numerical_error=max_error,

        missing_values=0,

        duplicate_keys=0,

        error_count=0,

        warning_count=len(WARNINGS),

        warnings=WARNINGS,

        source_sha256=SOURCE_HASHES,

        output_sha256=output_hashes,

        methodological_notes=[
            "No missing values were imputed.",
            "No source files were modified.",
            "Monthly prices use the last trading session.",
            "October 2021 is the monthly baseline.",
            "Monthly returns were checked by compounding daily returns.",
            "All returns are stored in decimal units.",
            "Event Study prices and returns were cross-checked.",
            "Saved CSV files were read back and validated.",
            "Risk-free rates and factors will be integrated separately."
        ],

        software=dict(
            pandas=pd.__version__,
            numpy=np.__version__
        )
    )

    write_json(AUDIT_OUTPUT, report)

    print("\n" + "=" * 75)
    print("MARKET DATA ENGINEERING SUMMARY")
    print("=" * 75)

    print("Companies: 10/10")
    print("Market benchmarks: 2/2")

    print(
        f"Verified source files: {len(SOURCE_HASHES)}"
    )

    print(
        f"Aligned price sessions: {len(prices)}"
    )

    print(
        "Daily returns per company: 250/250"
    )

    print(
        "Monthly returns per company: 60/60"
    )

    print(
        f"Daily analytical rows: {len(daily)}/2500"
    )

    print(
        f"Monthly analytical rows: {len(monthly)}/600"
    )

    print("-" * 75)

    print(
        "Monthly compound checks: "
        f"{compounding['verified_simple_returns']}/720"
    )

    print(
        "Monthly log aggregation checks: "
        f"{compounding['verified_log_returns']}/720"
    )

    print(
        "Event Study session checks: "
        f"{event_checks['verified_sessions']}/1410"
    )

    print(
        "Event Study price checks: "
        f"{event_checks['verified_prices']}/8460"
    )

    print(
        "Event Study return checks: "
        f"{event_checks['verified_returns']}/8460"
    )

    print(
        f"Maximum numerical error: {max_error:.3e}"
    )

    print(
        f"Accepted tolerance: {TOLERANCE:.1e}"
    )

    print("Missing values: 0")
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
    raise SystemExit(main())