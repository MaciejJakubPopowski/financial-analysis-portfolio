import csv
import hashlib
import json
import re

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data/raw/fama_french"
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

PROCESSED.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

TICKERS = [
    "AAPL", "JPM", "XOM", "JNJ", "WMT",
    "AMZN", "CAT", "GOOGL", "NEE", "NEM"
]

CUTOFF = "2026-10-31"
TOLERANCE = 1e-12

GLOBAL_AUDIT = RESULTS / "global_data_audit.json"
INVENTORY = RESULTS / "global_data_inventory.csv"
MARKET_AUDIT = RESULTS / "market_returns_audit.json"

DAILY_MARKET = PROCESSED / "market_returns_daily.csv"
MONTHLY_MARKET = PROCESSED / "market_returns_monthly.csv"

FF3_MONTHLY = RAW / "F-F_Research_Data_Factors.csv"

FF3_DAILY = (
    RAW / "F-F_Research_Data_Factors_daily.csv"
)

FF5_MONTHLY = (
    RAW / "F-F_Research_Data_5_Factors_2x3.csv"
)

FACTOR_DAILY_OUTPUT = (
    PROCESSED / "risk_factors_daily.csv"
)

FACTOR_MONTHLY_OUTPUT = (
    PROCESSED / "risk_factors_monthly.csv"
)

DAILY_OUTPUT = (
    PROCESSED / "market_factors_daily.csv"
)

MONTHLY_OUTPUT = (
    PROCESSED / "market_factors_monthly.csv"
)

AUDIT_OUTPUT = RESULTS / "risk_factors_audit.json"

SOURCE_HASHES = dict()
WARNINGS = []

FF3_COLUMNS = [
    "Mkt-RF", "SMB", "HML", "RF"
]

FF5_COLUMNS = [
    "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"
]

FACTOR_NAMES = dict([
    ("Mkt-RF", "mkt_rf"),
    ("SMB", "smb"),
    ("HML", "hml"),
    ("RMW", "rmw"),
    ("CMA", "cma"),
    ("RF", "rf")
])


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
    print(f"WARNING: {message}", flush=True)


def verify_hash(path, expected):

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    actual = sha256(path)

    require(
        actual == expected,
        f"SHA-256 mismatch: {path.name}"
    )

    SOURCE_HASHES[relative(path)] = actual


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

    if a.size == 0:
        return 0.0

    return float(np.max(np.abs(a - b)))


# ============================================================
# VERIFY PREVIOUS AUDITS
# ============================================================

def verify_previous_audits():

    global_audit = read_json(GLOBAL_AUDIT)
    market_audit = read_json(MARKET_AUDIT)

    accepted = (
        "PASS",
        "PASS_WITH_WARNINGS"
    )

    require(
        global_audit["status"] in accepted,
        "Global audit failed"
    )

    require(
        global_audit["failed_modules"] == 0,
        "Global audit contains failed modules"
    )

    require(
        market_audit["status"] in accepted,
        "Market audit failed"
    )

    require(
        global_audit["analysis_cutoff"] == CUTOFF
        and market_audit["analysis_cutoff"] == CUTOFF,
        "Analysis cutoff mismatch"
    )

    require(
        market_audit["error_count"] == 0,
        "Market audit contains errors"
    )

    require(
        market_audit["return_unit"] == "decimal",
        "Market returns must be decimal"
    )

    require(
        market_audit["max_absolute_numerical_error"]
        <= TOLERANCE,
        "Previous numerical validation failed"
    )

    verify_hash(
        INVENTORY,
        global_audit["inventory_sha256"]
    )

    with INVENTORY.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        inventory_rows = list(csv.DictReader(file))

    inventory = dict(
        (row["file"], row["sha256"])
        for row in inventory_rows
    )

    require(
        len(inventory)
        == len(inventory_rows)
        == global_audit["registered_files"],
        "Inventory count mismatch"
    )

    for path in [
        FF3_MONTHLY,
        FF3_DAILY,
        FF5_MONTHLY
    ]:

        key = relative(path)

        require(
            key in inventory,
            f"Missing inventory entry: {key}"
        )

        verify_hash(path, inventory[key])

    for path in [
        DAILY_MARKET,
        MONTHLY_MARKET
    ]:

        verify_hash(
            path,
            market_audit["output_sha256"][
                relative(path)
            ]
        )

    print("Previous audits and source hashes: PASS")

    return global_audit, market_audit


# ============================================================
# LOAD AND STANDARDIZE FAMA-FRENCH FACTORS
# ============================================================

def load_french_factors(
    path,
    digits,
    expected_columns,
    prefix,
    key_column
):

    header_found = False
    records = []
    conversion_errors = []

    text = path.read_text(
        encoding="utf-8-sig"
    )

    pattern = re.compile(
        r"^\d" + ("{6}" if digits == 6 else "{8}") + "$"
    )

    for line in text.splitlines():

        cells = [
            cell.strip()
            for cell in line.split(",")
        ]

        if cells == ["", *expected_columns]:

            header_found = True
            continue

        if not header_found:
            continue

        if not pattern.fullmatch(cells[0]):
            continue

        require(
            len(cells) == len(expected_columns) + 1,
            f"Invalid factor row: {path.name}"
        )

        period = cells[0]

        if digits == 6:

            period = datetime.strptime(
                period,
                "%Y%m"
            ).strftime("%Y-%m")

        else:

            period = datetime.strptime(
                period,
                "%Y%m%d"
            ).strftime("%Y-%m-%d")

        row = dict()
        row[key_column] = period

        for column, source_value in zip(
            expected_columns,
            cells[1:]
        ):

            value = Decimal(source_value)

            require(
                value.is_finite(),
                f"Nonfinite factor: {path.name}"
            )

            require(
                value not in (
                    Decimal("-99.99"),
                    Decimal("-999"),
                    Decimal("-999.99")
                ),
                f"Missing factor marker: {path.name}"
            )

            converted = float(
                value / Decimal("100")
            )

            alternative = float(value) * 0.01

            conversion_errors.append(
                abs(converted - alternative)
            )

            name = prefix + "_" + FACTOR_NAMES[column]

            row[name] = converted

        records.append(row)

    require(
        header_found,
        f"Factor header missing: {path.name}"
    )

    require(
        bool(records),
        f"No observations: {path.name}"
    )

    frame = pd.DataFrame(records)

    require(
        not frame[key_column].duplicated().any(),
        f"Duplicate factor periods: {path.name}"
    )

    require(
        frame[key_column].is_monotonic_increasing,
        f"Unordered factor dates: {path.name}"
    )

    require(
        not frame.isna().any().any(),
        f"Missing factor values: {path.name}"
    )

    require(
        np.isfinite(
            frame.drop(
                columns=[key_column]
            ).to_numpy(dtype=float)
        ).all(),
        f"Invalid factor values: {path.name}"
    )

    maximum_error = max(conversion_errors)

    require(
        maximum_error <= TOLERANCE,
        "Factor conversion failed"
    )

    print(
        f"{path.name}: "
        f"{len(frame)} source rows | PASS"
    )

    return frame, maximum_error


# ============================================================
# LOAD MARKET RETURNS
#
# Deprecated float_precision parameter removed.
# ============================================================

def load_market(path, frequency, expected):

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
        "stock_return",
        "sp500_return",
        "spy_return"
    ]

    require(
        set(required) <= set(frame.columns),
        f"Missing market columns: {path.name}"
    )

    require(
        len(frame) == expected * 10,
        f"Unexpected market rows: {path.name}"
    )

    require(
        set(frame["ticker"]) == set(TICKERS),
        "Market company set mismatch"
    )

    require(
        set(frame["frequency"]) == set([frequency]),
        "Market frequency mismatch"
    )

    require(
        not frame.isna().any().any(),
        "Missing original market data"
    )

    require(
        not frame.duplicated(
            ["ticker", "session_date"]
        ).any(),
        "Duplicate market observations"
    )

    for column in [
        "session_date",
        "previous_session_date"
    ]:

        dates = pd.to_datetime(
            frame[column],
            format="%Y-%m-%d",
            errors="raise"
        )

        frame[column] = dates.dt.strftime("%Y-%m-%d")

    require(
        (
            frame["session_date"].str.slice(0, 7)
            == frame["month"]
        ).all(),
        "Market month/date mismatch"
    )

    require(
        frame["session_date"].max() <= CUTOFF,
        "Market cutoff exceeded"
    )

    require(
        (
            frame["previous_session_date"]
            < frame["session_date"]
        ).all(),
        "Invalid previous market session"
    )

    reference = None

    for ticker, group in frame.groupby("ticker"):

        require(
            len(group) == expected,
            f"{ticker}: market count mismatch"
        )

        dates = sorted(
            group["session_date"].tolist()
        )

        if reference is None:
            reference = dates
        else:
            require(
                dates == reference,
                f"{ticker}: calendar mismatch"
            )

    numeric = frame.select_dtypes(
        include=np.number
    )

    require(
        np.isfinite(
            numeric.to_numpy(dtype=float)
        ).all(),
        "Invalid market values"
    )

    return frame.sort_values(
        ["ticker", "session_date"]
    ).reset_index(drop=True)


# ============================================================
# ALIGN FACTORS TO ANALYTICAL PERIOD
# ============================================================

def align_factors(
    factors,
    market,
    key,
    expected_available,
    expected_total,
    label
):

    calendar = sorted(
        market[key].unique().tolist()
    )

    require(
        len(calendar) == expected_total,
        f"{label}: calendar count mismatch"
    )

    # Important correction:
    # Filtering must not retain old source indices.

    selected = (
        factors.loc[
            factors[key].isin(calendar)
        ]
        .sort_values(key)
        .reset_index(drop=True)
    )

    available = set(selected[key])

    missing = sorted(
        set(calendar) - available
    )

    expected_missing = [
        period
        for period in calendar
        if period.startswith("2026-10")
    ]

    require(
        len(selected) == expected_available,
        f"{label}: availability mismatch"
    )

    require(
        missing == expected_missing,
        f"{label}: unexpected missing periods"
    )

    require(
        not selected.isna().any().any(),
        f"{label}: incomplete available factors"
    )

    coverage = dict(
        required_periods=expected_total,
        available_periods=len(selected),
        missing_periods=missing,
        completeness_pct=(
            len(selected) / expected_total * 100
        )
    )

    print(
        f"{label}: {len(selected)}/{expected_total}"
    )

    if missing:

        warn(
            f"{label}: missing October 2026 "
            "observations retained as missing"
        )

    return selected, coverage


# ============================================================
# INTEGRATE FACTORS AND MARKET RETURNS
# ============================================================

def integrate_factors(market, factors, key):

    merged = market.merge(
        factors,
        how="left",
        on=key,
        validate="many_to_one",
        sort=False
    )

    require(
        len(merged) == len(market),
        "Factor merge changed market row count"
    )

    require(
        not merged.duplicated(
            ["ticker", "session_date"]
        ).any(),
        "Duplicate rows after factor merge"
    )

    return merged.sort_values(
        ["ticker", "session_date"]
    ).reset_index(drop=True)


# ============================================================
# CALCULATE EXCESS RETURNS
# ============================================================

def calculate_excess_returns(
    frame,
    prefix,
    factor_columns,
    expected_ready
):

    rf = prefix + "_rf"

    factor_names = [
        prefix + "_" + FACTOR_NAMES[column]
        for column in factor_columns
    ]

    present = frame[factor_names].notna()

    complete = present.all(axis=1)

    partial = (
        present.any(axis=1)
        & ~complete
    )

    require(
        not partial.any(),
        f"{prefix}: partially missing factor row"
    )

    frame[prefix + "_available"] = complete.astype(int)

    errors = []

    for instrument in [
        "stock",
        "sp500",
        "spy"
    ]:

        source = instrument + "_return"

        target = (
            instrument + "_excess_" + prefix
        )

        frame[target] = frame[source] - frame[rf]

        require(
            frame[target].notna().equals(complete),
            f"Excess return mask mismatch: {target}"
        )

        actual = frame.loc[
            complete,
            target
        ].to_numpy(dtype=float)

        original = frame.loc[
            complete,
            source
        ].to_numpy(dtype=float)

        risk_free = frame.loc[
            complete,
            rf
        ].to_numpy(dtype=float)

        error = max_difference(
            actual + risk_free,
            original
        )

        require(
            error <= TOLERANCE,
            f"Excess return reconstruction failed: {target}"
        )

        errors.append(error)

    market_column = prefix + "_market_return"

    frame[market_column] = (
        frame[prefix + "_mkt_rf"] + frame[rf]
    )

    reconstructed = frame.loc[
        complete,
        market_column
    ].to_numpy(dtype=float)

    mkt_rf = frame.loc[
        complete,
        prefix + "_mkt_rf"
    ].to_numpy(dtype=float)

    risk_free = frame.loc[
        complete,
        rf
    ].to_numpy(dtype=float)

    error = max_difference(
        reconstructed - risk_free,
        mkt_rf
    )

    require(
        error <= TOLERANCE,
        "French market reconstruction failed"
    )

    errors.append(error)

    ready = int(complete.sum())

    require(
        ready == expected_ready,
        f"{prefix}: unexpected usable row count"
    )

    for ticker, group in frame.groupby("ticker"):

        require(
            int(
                group[prefix + "_available"].sum()
            ) == expected_ready // 10,
            f"{ticker}: incorrect model sample"
        )

    return dict(
        ready_rows=ready,
        missing_rows=len(frame) - ready,
        ready_rows_per_company=ready // 10,
        verified_excess_returns=ready * 3,
        verified_market_reconstructions=ready,
        max_error=max(errors)
    )


# ============================================================
# COMPARE FF3 AND FF5 COMMON FACTORS
# ============================================================

def compare_common_factors(monthly):

    complete = monthly.dropna(
        subset=[
            "ff3_rf",
            "ff5_rf",
            "ff3_mkt_rf",
            "ff5_mkt_rf"
        ]
    ).drop_duplicates("month")

    require(
        len(complete) == 59,
        "Expected 59 common FF3/FF5 months"
    )

    rf_difference = max_difference(
        complete["ff3_rf"],
        complete["ff5_rf"]
    )

    market_difference = max_difference(
        complete["ff3_mkt_rf"],
        complete["ff5_mkt_rf"]
    )

    if rf_difference > TOLERANCE:

        warn(
            "FF3 and FF5 risk-free rates differ. "
            "Separate rates are preserved."
        )

    if market_difference > TOLERANCE:

        warn(
            "FF3 and FF5 market factors differ. "
            "Separate factors are preserved."
        )

    return dict(
        common_months=len(complete),
        max_rf_difference=rf_difference,
        max_market_factor_difference=market_difference
    )


# ============================================================
# COMPARE DAILY AND MONTHLY RISK-FREE RATES
# ============================================================

def compare_risk_free_frequencies(
    daily_factors,
    monthly_factors
):

    daily = daily_factors.copy()

    daily["month"] = (
        daily["session_date"].str.slice(0, 7)
    )

    daily_rf = (
        (1 + daily["ff3_rf"])
        .groupby(daily["month"])
        .prod()
        - 1
    )

    monthly_rf = (
        monthly_factors
        .set_index("month")["ff3_rf"]
    )

    comparison = pd.concat(
        [
            daily_rf.rename("compounded_daily"),
            monthly_rf.rename("reported_monthly")
        ],
        axis=1,
        join="inner"
    ).dropna()

    require(
        len(comparison) == 11,
        "Unexpected daily/monthly RF comparison count"
    )

    difference = (
        comparison["compounded_daily"]
        - comparison["reported_monthly"]
    ).abs()

    return dict(
        compared_months=len(comparison),
        max_absolute_difference=float(
            difference.max()
        ),
        mean_absolute_difference=float(
            difference.mean()
        ),
        interpretation=(
            "Diagnostic only. Published daily "
            "and monthly rates can differ due "
            "to rounding and construction."
        )
    )


# ============================================================
# VERIFY ORIGINAL MARKET DATA
# ============================================================

def verify_original_market(original, merged):

    restored = merged[
        original.columns
    ].reset_index(drop=True)

    original = original.reset_index(drop=True)

    require(
        restored.equals(original),
        "Original market data changed during merge"
    )


# ============================================================
# SAVE AND INDEPENDENTLY VERIFY CSV
#
# VERSION 2:
# - Reset indices.
# - Use Python csv for independent read-back.
# - Compare values positionally using NumPy.
# - Preserve intentional missing values.
# - No deprecated pandas float_precision argument.
# ============================================================

def save_verified_csv(frame, path):

    frame = frame.reset_index(drop=True).copy()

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

        saved_columns = reader.fieldnames

        rows = list(reader)

    require(
        saved_columns == frame.columns.tolist(),
        f"Saved column mismatch: {path.name}"
    )

    require(
        len(rows) == len(frame),
        f"Saved row count mismatch: {path.name}"
    )

    errors = [0.0]

    for column in frame.columns:

        expected = frame[column]

        saved_values = [
            row[column]
            for row in rows
        ]

        expected_missing = (
            expected.isna().to_numpy(dtype=bool)
        )

        actual_missing = np.asarray(
            [
                value == ""
                for value in saved_values
            ],
            dtype=bool
        )

        require(
            np.array_equal(
                expected_missing,
                actual_missing
            ),
            f"Saved missing-value mask mismatch: "
            f"{path.name} | {column}"
        )

        valid = ~expected_missing

        if pd.api.types.is_numeric_dtype(expected):

            expected_array = (
                expected.to_numpy(dtype=float)
            )

            actual_array = np.asarray(
                [
                    float(value)
                    if value != ""
                    else np.nan
                    for value in saved_values
                ],
                dtype=float
            )

            # Positional NumPy indexing.
            # No pandas index alignment is involved.

            a = expected_array[valid]
            b = actual_array[valid]

            error = max_difference(a, b)

            require(
                error <= TOLERANCE,
                f"Saved value mismatch: "
                f"{path.name} | {column}"
            )

            errors.append(error)

        else:

            expected_text = (
                expected.fillna("")
                .astype(str)
                .to_numpy()
            )

            actual_text = np.asarray(
                saved_values,
                dtype=str
            )

            require(
                np.array_equal(
                    expected_text[valid],
                    actual_text[valid]
                ),
                f"Saved text mismatch: "
                f"{path.name} | {column}"
            )

    temporary.replace(path)

    print(
        f"{path.name}: "
        f"{len(frame)} rows | PASS"
    )

    return max(errors)


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 75, flush=True)
    print("FINANCIAL ANALYSIS PROJECT", flush=True)
    print("RISK FACTOR DATA ENGINEERING", flush=True)
    print("VERSION 2.0 - CORRECTED CSV VALIDATION", flush=True)
    print("=" * 75, flush=True)

    # --------------------------------------------------------
    # 01. SOURCE VALIDATION
    # --------------------------------------------------------

    print("\n01 | VERIFY SOURCE AUDITS")

    global_audit, market_audit = (
        verify_previous_audits()
    )

    # --------------------------------------------------------
    # 02. FACTOR STANDARDIZATION
    # --------------------------------------------------------

    print("\n02 | LOAD FAMA-FRENCH DATA")

    ff3_monthly, error_m3 = load_french_factors(
        FF3_MONTHLY,
        6,
        FF3_COLUMNS,
        "ff3",
        "month"
    )

    ff3_daily, error_d3 = load_french_factors(
        FF3_DAILY,
        8,
        FF3_COLUMNS,
        "ff3",
        "session_date"
    )

    ff5_monthly, error_m5 = load_french_factors(
        FF5_MONTHLY,
        6,
        FF5_COLUMNS,
        "ff5",
        "month"
    )

    # --------------------------------------------------------
    # 03. MARKET DATA
    # --------------------------------------------------------

    print("\n03 | LOAD MARKET RETURNS")

    daily_market = load_market(
        DAILY_MARKET,
        "daily",
        250
    )

    monthly_market = load_market(
        MONTHLY_MARKET,
        "monthly",
        60
    )

    print(f"Daily market rows: {len(daily_market)}")
    print(f"Monthly market rows: {len(monthly_market)}")

    # --------------------------------------------------------
    # 04. ALIGN FACTOR COVERAGE
    # --------------------------------------------------------

    print("\n04 | ALIGN FACTOR CALENDARS")

    daily_factors, daily_coverage = align_factors(
        ff3_daily,
        daily_market,
        "session_date",
        228,
        250,
        "Daily FF3"
    )

    monthly_3, monthly_3_coverage = align_factors(
        ff3_monthly,
        monthly_market,
        "month",
        59,
        60,
        "Monthly FF3"
    )

    monthly_5, monthly_5_coverage = align_factors(
        ff5_monthly,
        monthly_market,
        "month",
        59,
        60,
        "Monthly FF5"
    )

    monthly_factors = monthly_3.merge(
        monthly_5,
        on="month",
        how="outer",
        validate="one_to_one"
    ).sort_values(
        "month"
    ).reset_index(drop=True)

    require(
        len(monthly_factors) == 59,
        "Monthly factor merge count mismatch"
    )

    require(
        not monthly_factors.isna().any().any(),
        "Monthly factor merge contains missing data"
    )

    # --------------------------------------------------------
    # 05. INTEGRATE WITH MARKET DATA
    # --------------------------------------------------------

    print("\n05 | INTEGRATE MARKET AND FACTORS")

    daily = integrate_factors(
        daily_market,
        daily_factors,
        "session_date"
    )

    monthly = integrate_factors(
        monthly_market,
        monthly_factors,
        "month"
    )

    # --------------------------------------------------------
    # 06. EXCESS RETURN CALCULATIONS
    # --------------------------------------------------------

    print("\n06 | CALCULATE EXCESS RETURNS")

    daily_checks = calculate_excess_returns(
        daily,
        "ff3",
        FF3_COLUMNS,
        2280
    )

    monthly_3_checks = calculate_excess_returns(
        monthly,
        "ff3",
        FF3_COLUMNS,
        590
    )

    monthly_5_checks = calculate_excess_returns(
        monthly,
        "ff5",
        FF5_COLUMNS,
        590
    )

    verify_original_market(
        daily_market,
        daily
    )

    verify_original_market(
        monthly_market,
        monthly
    )

    print("Original market data preserved: PASS")

    # --------------------------------------------------------
    # 07. FACTOR CONSISTENCY CHECKS
    # --------------------------------------------------------

    print("\n07 | FACTOR CONSISTENCY CHECKS")

    common_checks = compare_common_factors(
        monthly
    )

    frequency_checks = compare_risk_free_frequencies(
        daily_factors,
        monthly_factors
    )

    print(
        "Common FF3/FF5 RF difference: "
        f"{common_checks['max_rf_difference']:.3e}"
    )

    print(
        "Common FF3/FF5 market factor difference: "
        f"{common_checks['max_market_factor_difference']:.3e}"
    )

    print(
        "Daily/monthly RF maximum difference: "
        f"{frequency_checks['max_absolute_difference']:.3e}"
    )

    warn(
        "Published daily and monthly RF values "
        "are retained separately."
    )

    warn(
        "French market returns and FRED SP500 "
        "represent different market portfolios "
        "and return constructions."
    )

    # --------------------------------------------------------
    # 08. SAVE OUTPUT FILES
    # --------------------------------------------------------

    print("\n08 | SAVE AND VERIFY DATASETS")

    datasets = [
        (
            FACTOR_DAILY_OUTPUT,
            daily_factors
        ),
        (
            FACTOR_MONTHLY_OUTPUT,
            monthly_factors
        ),
        (
            DAILY_OUTPUT,
            daily
        ),
        (
            MONTHLY_OUTPUT,
            monthly
        )
    ]

    saved_errors = []

    for path, frame in datasets:

        error = save_verified_csv(
            frame,
            path
        )

        saved_errors.append(error)

    maximum_error = max(
        error_m3,
        error_d3,
        error_m5,
        daily_checks["max_error"],
        monthly_3_checks["max_error"],
        monthly_5_checks["max_error"],
        *saved_errors
    )

    require(
        maximum_error <= TOLERANCE,
        "Numerical tolerance exceeded"
    )

    # --------------------------------------------------------
    # 09. FINAL VALIDATION
    # --------------------------------------------------------

    total_excess_checks = sum(
        item["verified_excess_returns"]
        for item in [
            daily_checks,
            monthly_3_checks,
            monthly_5_checks
        ]
    )

    total_market_checks = sum(
        item["verified_market_reconstructions"]
        for item in [
            daily_checks,
            monthly_3_checks,
            monthly_5_checks
        ]
    )

    require(
        total_excess_checks == 10380,
        "Unexpected excess return check count"
    )

    require(
        total_market_checks == 3460,
        "Unexpected market reconstruction count"
    )

    require(
        len(SOURCE_HASHES) == 6,
        "Incorrect verified source file count"
    )

    require(
        len(daily) == 2500,
        "Incorrect daily output row count"
    )

    require(
        len(monthly) == 600,
        "Incorrect monthly output row count"
    )

    require(
        len(daily_factors) == 228,
        "Incorrect daily factor row count"
    )

    require(
        len(monthly_factors) == 59,
        "Incorrect monthly factor row count"
    )

    # --------------------------------------------------------
    # 10. BUILD CENTRAL AUDIT
    # --------------------------------------------------------

    report = dict(
        created_utc=datetime.now(
            timezone.utc
        ).isoformat(),

        script_version="2.0",

        status=(
            "PASS_WITH_WARNINGS"
            if WARNINGS
            else "PASS"
        ),

        analysis_cutoff=CUTOFF,

        companies=TICKERS,

        source_factor_unit="percent",

        output_factor_unit="decimal",

        return_unit="decimal",

        numerical_tolerance=TOLERANCE,

        daily_market_rows=len(daily),

        monthly_market_rows=len(monthly),

        daily_ff3_coverage=daily_coverage,

        monthly_ff3_coverage=monthly_3_coverage,

        monthly_ff5_coverage=monthly_5_coverage,

        daily_model_checks=daily_checks,

        monthly_ff3_checks=monthly_3_checks,

        monthly_ff5_checks=monthly_5_checks,

        common_factor_checks=common_checks,

        risk_free_frequency_checks=frequency_checks,

        factor_conversion_checks=dict(
            daily_ff3_max_error=error_d3,
            monthly_ff3_max_error=error_m3,
            monthly_ff5_max_error=error_m5
        ),

        verified_excess_returns=total_excess_checks,

        verified_market_reconstructions=(
            total_market_checks
        ),

        saved_csv_max_error=max(saved_errors),

        max_absolute_numerical_error=maximum_error,

        unexpected_missing_periods=0,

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
            "All French factors converted from percent to decimal.",
            "Risk-free returns retain their original frequency.",
            "Mkt-RF is already a market excess return.",
            "FF3 and FF5 factors remain separate.",
            "Original stock and benchmark returns are unchanged after merging.",
            "October 2026 factor observations are missing.",
            "Missing factor values were not imputed.",
            "Complete market datasets are preserved.",
            "Availability flags identify usable regression samples.",
            "Daily and monthly RF differences are diagnostic.",
            "Excess returns are distinct from event-study abnormal returns.",
            "CSV outputs independently checked using Python csv and NumPy.",
            "Positional validation avoids pandas index alignment errors.",
            "Deprecated float_precision parameter removed.",
            "No financial models were estimated at this stage.",
            "Macroeconomic APT factors will be prepared separately."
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
    # 11. TERMINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("RISK FACTOR DATA ENGINEERING SUMMARY")
    print("=" * 75)

    print("Companies: 10/10")

    print(
        f"Verified source files: {len(SOURCE_HASHES)}"
    )

    print(
        f"Daily FF3 factor periods: "
        f"{len(daily_factors)}/250"
    )

    print(
        f"Monthly FF3 factor periods: "
        f"{len(monthly_3)}/60"
    )

    print(
        f"Monthly FF5 factor periods: "
        f"{len(monthly_5)}/60"
    )

    print("-" * 75)

    print(
        f"Preserved daily market rows: "
        f"{len(daily)}/2500"
    )

    print(
        f"Preserved monthly market rows: "
        f"{len(monthly)}/600"
    )

    print(
        "Daily model-ready rows: "
        f"{daily_checks['ready_rows']}/2500"
    )

    print(
        "Monthly FF3 model-ready rows: "
        f"{monthly_3_checks['ready_rows']}/600"
    )

    print(
        "Monthly FF5 model-ready rows: "
        f"{monthly_5_checks['ready_rows']}/600"
    )

    print("-" * 75)

    print(
        "Daily model observations per company: "
        f"{daily_checks['ready_rows_per_company']}"
    )

    print(
        "Monthly model observations per company: "
        f"{monthly_3_checks['ready_rows_per_company']}"
    )

    print(
        f"Excess return checks: "
        f"{total_excess_checks}/10380"
    )

    print(
        f"Market reconstruction checks: "
        f"{total_market_checks}/3460"
    )

    print(
        "CSV read-back checks: "
        f"{len(saved_errors)}/4"
    )

    print(
        "Maximum unit conversion error: "
        f"{max(error_m3, error_d3, error_m5):.3e}"
    )

    print(
        "Maximum CSV round-trip error: "
        f"{max(saved_errors):.3e}"
    )

    print(
        f"Maximum numerical error: {maximum_error:.3e}"
    )

    print(
        f"Accepted tolerance: {TOLERANCE:.1e}"
    )

    print("Unexpected missing periods: 0")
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