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

RAW = ROOT / "data/raw/fred"
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

PROCESSED.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

CUTOFF = "2026-10-31"
HISTORY_START = "2015-12"
ANALYSIS_START = "2021-11"
ANALYSIS_END = "2026-10"

TOLERANCE = 1e-12
MIN_EXPECTATION_HISTORY = 36

TICKERS = [
    "AAPL", "JPM", "XOM", "JNJ", "WMT",
    "AMZN", "CAT", "GOOGL", "NEE", "NEM"
]

MONTHLY_SERIES = [
    "AAA", "BAA", "CPIAUCSL", "FEDFUNDS",
    "GS10", "INDPRO", "TB3MS", "UNRATE"
]

DAILY_SERIES = [
    "DCOILWTICO", "DTWEXBGS", "VIXCLS"
]

RATE_SERIES = [
    "AAA", "BAA", "FEDFUNDS",
    "GS10", "TB3MS", "UNRATE"
]

PRIMARY_FACTORS = [
    "inflation_log",
    "industrial_production_log",
    "term_spread_change",
    "credit_spread_change",
    "wti_log_change"
]

ADDITIONAL_FACTORS = [
    "fedfunds_change",
    "unemployment_change",
    "usd_log_change",
    "vix_change_points"
]

GLOBAL_AUDIT = RESULTS / "global_data_audit.json"
INVENTORY = RESULTS / "global_data_inventory.csv"
RISK_AUDIT = RESULTS / "risk_factors_audit.json"

MARKET_INPUT = (
    PROCESSED / "market_factors_monthly.csv"
)

HISTORY_OUTPUT = (
    PROCESSED / "macro_factors_history.csv"
)

MONTHLY_OUTPUT = (
    PROCESSED / "macro_factors_monthly.csv"
)

APT_OUTPUT = (
    PROCESSED / "market_macro_monthly.csv"
)

AUDIT_OUTPUT = (
    RESULTS / "macroeconomic_factors_audit.json"
)

SOURCE_HASHES = dict()
SOURCE_DETAILS = dict()

WARNINGS = []
NUMERICAL_ERRORS = []

HISTORY_PERIODS = pd.period_range(
    HISTORY_START,
    ANALYSIS_END,
    freq="M"
)

ANALYSIS_PERIODS = pd.period_range(
    ANALYSIS_START,
    ANALYSIS_END,
    freq="M"
)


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
        f"SHA-256 mismatch: {path}"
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
        f"{label}: nonfinite values"
    )

    error = (
        float(np.max(np.abs(a[valid] - b[valid])))
        if valid.any()
        else 0.0
    )

    require(
        error <= TOLERANCE,
        f"{label}: numerical tolerance exceeded: {error}"
    )

    NUMERICAL_ERRORS.append(error)

    return error


# ============================================================
# VERIFY PREVIOUS AUDITS
# ============================================================

def verify_previous_audits():

    global_audit = read_json(GLOBAL_AUDIT)
    risk_audit = read_json(RISK_AUDIT)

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
        risk_audit["status"] in accepted,
        "Risk factor audit failed"
    )

    require(
        risk_audit["error_count"] == 0,
        "Risk factor audit contains errors"
    )

    require(
        global_audit["analysis_cutoff"] == CUTOFF
        and risk_audit["analysis_cutoff"] == CUTOFF,
        "Analysis cutoff mismatch"
    )

    require(
        risk_audit["output_factor_unit"] == "decimal"
        and risk_audit["return_unit"] == "decimal",
        "Incorrect input units"
    )

    require(
        risk_audit["max_absolute_numerical_error"]
        <= TOLERANCE,
        "Previous numerical tolerance exceeded"
    )

    verify_hash(
        INVENTORY,
        global_audit["inventory_sha256"]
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
        == global_audit["registered_files"],
        "Inventory count mismatch"
    )

    verify_hash(
        MARKET_INPUT,
        risk_audit["output_sha256"][
            relative(MARKET_INPUT)
        ]
    )

    fred_results = [
        item for item in global_audit["results"]
        if item["test"].startswith("02 | FRED")
    ]

    require(
        len(fred_results) == 1,
        "Cannot identify previous FRED audit"
    )

    require(
        fred_results[0]["status"] in accepted,
        "Previous FRED audit failed"
    )

    fred_details = dict(
        (item["series"], item)
        for item in fred_results[0][
            "details"
        ]["series_detail"]
    )

    print("Previous audits: PASS")
    print("Global inventory: PASS")
    print("Monthly factor dataset: PASS")

    return inventory, fred_details


# ============================================================
# RESOLVE ACTUAL FRED SOURCE FROM VERIFIED INVENTORY
#
# VERSION 2:
# - No rigid assumption about exact CSV filename.
# - Only files registered in global inventory are eligible.
# - SHA-256 must match previous audit.
# - Ambiguous source files generate an error.
# ============================================================

def resolve_fred_source(name, inventory):

    registered = []

    for key in inventory:

        path = ROOT / key

        if (
            path.parent.resolve() == RAW.resolve()
            and path.suffix.lower() == ".csv"
            and path.stem.lower().startswith(name.lower())
        ):

            registered.append((key, path))

    exact = [
        (key, path)
        for key, path in registered
        if path.name.lower() == f"{name.lower()}.csv"
    ]

    if exact:

        require(
            len(exact) == 1,
            f"{name}: ambiguous exact source"
        )

        key, path = exact[0]

    else:

        require(
            len(registered) == 1,
            f"{name}: cannot uniquely identify registered "
            f"FRED file. Candidates: "
            f"{[key for key, path in registered]}"
        )

        key, path = registered[0]

    verify_hash(
        path,
        inventory[key]
    )

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        header = next(csv.reader(file))

    require(
        "observation_date" in header
        and name in header,
        f"{name}: source header mismatch: {path.name}"
    )

    print(
        f"  Source resolved: {name} -> {path.name}"
    )

    return path


# ============================================================
# LOAD AND VALIDATE FRED SERIES
# ============================================================

def load_fred(name, inventory, previous_details):

    require(
        name in previous_details,
        f"{name}: missing previous audit details"
    )

    path = resolve_fred_source(
        name,
        inventory
    )

    frame = pd.read_csv(
        path,
        encoding="utf-8-sig"
    )

    dates = pd.to_datetime(
        frame["observation_date"],
        format="%Y-%m-%d",
        errors="raise"
    )

    values = pd.to_numeric(
        frame[name].replace(".", np.nan),
        errors="raise"
    )

    require(
        not dates.isna().any(),
        f"{name}: missing dates"
    )

    require(
        not dates.duplicated().any(),
        f"{name}: duplicate dates"
    )

    require(
        dates.is_monotonic_increasing,
        f"{name}: unordered dates"
    )

    require(
        dates.max() <= pd.Timestamp(CUTOFF),
        f"{name}: cutoff exceeded"
    )

    require(
        np.isfinite(
            values.dropna().to_numpy(dtype=float)
        ).all(),
        f"{name}: nonfinite source values"
    )

    require(
        len(frame) == previous_details[name]["rows"],
        f"{name}: previous row count mismatch"
    )

    series = pd.Series(
        values.to_numpy(dtype=float),
        index=pd.DatetimeIndex(dates),
        name=name
    )

    SOURCE_DETAILS[name] = dict(
        source_file=relative(path),
        source_sha256=SOURCE_HASHES[relative(path)],
        source_rows=len(series),
        valid_rows=int(series.notna().sum()),
        missing_rows=int(series.isna().sum()),
        negative_values=int((series < 0).sum()),
        first_date=series.index.min().strftime(
            "%Y-%m-%d"
        ),
        last_date=series.index.max().strftime(
            "%Y-%m-%d"
        ),
        source_url=f"https://fred.stlouisfed.org/series/{name}"
    )

    print(
        f"  {name}: {len(series)} source rows | PASS"
    )

    return series


# ============================================================
# MONTHLY SOURCE SERIES
# ============================================================

def prepare_monthly_source(
    name,
    inventory,
    previous_details
):

    series = load_fred(
        name,
        inventory,
        previous_details
    )

    series.index = series.index.to_period("M")

    require(
        not series.index.duplicated().any(),
        f"{name}: duplicate monthly periods"
    )

    require(
        series.index.equals(HISTORY_PERIODS),
        f"{name}: monthly calendar mismatch"
    )

    missing = series.index[
        series.isna()
    ].astype(str).tolist()

    allowed_missing = (
        ["2025-10"]
        if name in ("CPIAUCSL", "UNRATE")
        else []
    )

    require(
        missing == allowed_missing,
        f"{name}: unexpected missing months: {missing}"
    )

    SOURCE_DETAILS[name]["frequency"] = "monthly"
    SOURCE_DETAILS[name]["missing_months"] = missing

    if missing:

        warn(
            f"{name}: October 2025 missing; "
            "no interpolation applied"
        )

    return series


# ============================================================
# DAILY TO MONTHLY AGGREGATION
# ============================================================

def aggregate_daily_source(
    name,
    inventory,
    previous_details
):

    series = load_fred(
        name,
        inventory,
        previous_details
    )

    require(
        int(series.notna().sum())
        == previous_details[name]["valid_rows"],
        f"{name}: valid row count mismatch"
    )

    periods = series.index.to_period("M")

    monthly_mean = (
        series.groupby(periods)
        .mean()
        .reindex(HISTORY_PERIODS)
    )

    monthly_count = (
        series.groupby(periods)
        .count()
        .reindex(HISTORY_PERIODS)
    )

    require(
        monthly_count.notna().all(),
        f"{name}: missing monthly calendar periods"
    )

    require(
        (monthly_count > 0).all(),
        f"{name}: month without observations"
    )

    independent_means = []

    for period in HISTORY_PERIODS:

        observations = series.loc[
            periods == period
        ].dropna().to_numpy(dtype=float)

        require(
            len(observations)
            == int(monthly_count.loc[period]),
            f"{name}: aggregation count mismatch"
        )

        independent_means.append(
            math.fsum(observations)
            / len(observations)
        )

    error = verify_numeric(
        monthly_mean.to_numpy(),
        independent_means,
        f"{name}: monthly aggregation"
    )

    SOURCE_DETAILS[name]["frequency"] = "daily"

    SOURCE_DETAILS[name]["aggregation"] = (
        "Arithmetic mean of valid daily observations"
    )

    SOURCE_DETAILS[name]["monthly_periods"] = len(
        monthly_mean
    )

    SOURCE_DETAILS[name]["minimum_daily_observations"] = (
        int(monthly_count.min())
    )

    SOURCE_DETAILS[name]["maximum_aggregation_error"] = (
        error
    )

    if name == "DCOILWTICO":

        if (series < 0).any():

            warn(
                "WTI: negative historical daily prices "
                "retained before aggregation"
            )

    return monthly_mean, monthly_count.astype(int)


# ============================================================
# BUILD MACROECONOMIC HISTORY
# ============================================================

def build_macro_history(
    inventory,
    previous_details
):

    macro = pd.DataFrame(
        index=HISTORY_PERIODS
    )

    macro.index.name = "month"

    for name in MONTHLY_SERIES:

        macro[name.lower()] = prepare_monthly_source(
            name,
            inventory,
            previous_details
        )

    for name in DAILY_SERIES:

        mean, count = aggregate_daily_source(
            name,
            inventory,
            previous_details
        )

        macro[name.lower()] = mean

        macro[
            name.lower() + "_daily_count"
        ] = count

    require(
        len(macro) == 131,
        "Expected 131 historical monthly periods"
    )

    require(
        macro.index.equals(HISTORY_PERIODS),
        "Historical calendar mismatch"
    )

    return macro


# ============================================================
# STANDARDIZE PERCENTAGE SERIES
# ============================================================

def standardize_rates(macro):

    for name in RATE_SERIES:

        source = name.lower()
        target = source + "_decimal"

        macro[target] = macro[source] / 100.0

        verify_numeric(
            macro[target] * 100.0,
            macro[source],
            f"{name}: percentage conversion"
        )

    return macro


# ============================================================
# LOGARITHMIC GROWTH TRANSFORMATION
# ============================================================

def log_change(series, label):

    require(
        (series.dropna() > 0).all(),
        f"{label}: nonpositive monthly levels"
    )

    first = np.log(series).diff()

    second = np.log(
        series / series.shift(1)
    )

    verify_numeric(
        first,
        second,
        f"{label}: logarithmic change"
    )

    return first


# ============================================================
# FIRST DIFFERENCE TRANSFORMATION
# ============================================================

def first_difference(series, label):

    first = series.diff()

    second = series - series.shift(1)

    verify_numeric(
        first,
        second,
        f"{label}: first difference"
    )

    return first


# ============================================================
# BUILD ECONOMIC FACTORS
# ============================================================

def build_factors(macro):

    macro = standardize_rates(macro)

    # Inflation

    macro["inflation_log"] = log_change(
        macro["cpiaucsl"],
        "CPI"
    )

    # Industrial production

    macro["industrial_production_log"] = log_change(
        macro["indpro"],
        "Industrial production"
    )

    # Term spread

    macro["term_spread"] = (
        macro["gs10_decimal"]
        - macro["tb3ms_decimal"]
    )

    verify_numeric(
        macro["term_spread"],
        (
            macro["gs10"] - macro["tb3ms"]
        ) / 100.0,
        "Term spread"
    )

    macro["term_spread_change"] = first_difference(
        macro["term_spread"],
        "Term spread change"
    )

    # Credit spread

    macro["credit_spread"] = (
        macro["baa_decimal"]
        - macro["aaa_decimal"]
    )

    verify_numeric(
        macro["credit_spread"],
        (
            macro["baa"] - macro["aaa"]
        ) / 100.0,
        "Credit spread"
    )

    macro["credit_spread_change"] = first_difference(
        macro["credit_spread"],
        "Credit spread change"
    )

    # Oil prices

    macro["wti_log_change"] = log_change(
        macro["dcoilwtico"],
        "Monthly WTI average"
    )

    # Additional monetary variables

    macro["fedfunds_change"] = first_difference(
        macro["fedfunds_decimal"],
        "Federal funds rate"
    )

    macro["unemployment_change"] = first_difference(
        macro["unrate_decimal"],
        "Unemployment rate"
    )

    macro["usd_log_change"] = log_change(
        macro["dtwexbgs"],
        "US dollar index"
    )

    macro["vix_change_points"] = first_difference(
        macro["vixcls"],
        "VIX"
    )

    # Ensure missing months were not bridged.

    for name in [
        "inflation_log",
        "unemployment_change"
    ]:

        selected = macro.loc[
            ANALYSIS_PERIODS,
            name
        ]

        missing = selected.index[
            selected.isna()
        ].astype(str).tolist()

        require(
            missing == [
                "2025-10",
                "2025-11"
            ],
            f"{name}: unexpected transformed gaps"
        )

    warn(
        "Missing October 2025 levels prevent "
        "October and November 2025 monthly changes."
    )

    return macro


# ============================================================
# PREPARE FACTOR INNOVATION PROXIES
# ============================================================

def build_innovations(macro):

    verification_count = 0

    for name in PRIMARY_FACTORS + ADDITIONAL_FACTORS:

        series = macro[name]

        expected = (
            series
            .shift(1)
            .expanding(
                min_periods=MIN_EXPECTATION_HISTORY
            )
            .mean()
        )

        innovation = series - expected

        macro[name + "_expected"] = expected

        macro[name + "_innovation"] = innovation

        independent_expected = []

        for position in range(len(series)):

            history = (
                series.iloc[:position]
                .dropna()
                .to_numpy(dtype=float)
            )

            if len(history) < MIN_EXPECTATION_HISTORY:

                independent_expected.append(np.nan)

            else:

                independent_expected.append(
                    math.fsum(history)
                    / len(history)
                )

                verification_count += 1

        verify_numeric(
            expected,
            independent_expected,
            f"{name}: historical expectation"
        )

        verify_numeric(
            innovation + expected,
            series.where(expected.notna()),
            f"{name}: innovation reconstruction"
        )

    return macro, verification_count


# ============================================================
# SELECT ANALYTICAL PERIOD
# ============================================================

def prepare_analysis_period(macro):

    frame = macro.loc[
        ANALYSIS_PERIODS
    ].copy()

    require(
        len(frame) == 60,
        "Expected 60 analytical months"
    )

    innovation_columns = [
        name + "_innovation"
        for name in PRIMARY_FACTORS
    ]

    complete = frame[
        PRIMARY_FACTORS
    ].notna().all(axis=1)

    innovation_complete = frame[
        innovation_columns
    ].notna().all(axis=1)

    frame["macro_available"] = (
        complete.astype(int)
    )

    frame["macro_innovations_available"] = (
        innovation_complete.astype(int)
    )

    require(
        int(complete.sum()) == 58,
        "Unexpected primary macro factor coverage"
    )

    require(
        int(innovation_complete.sum()) == 58,
        "Unexpected macro innovation coverage"
    )

    missing = frame.index[
        ~complete
    ].astype(str).tolist()

    require(
        missing == [
            "2025-10",
            "2025-11"
        ],
        f"Unexpected missing macro months: {missing}"
    )

    return frame


# ============================================================
# LOAD MONTHLY MARKET DATA
# ============================================================

def load_market_data():

    frame = pd.read_csv(
        MARKET_INPUT,
        encoding="utf-8-sig"
    )

    required = [
        "ticker",
        "month",
        "session_date",
        "stock_return",
        "sp500_return",
        "spy_return",
        "ff3_rf",
        "ff3_mkt_rf",
        "ff3_available",
        "stock_excess_ff3"
    ]

    require(
        set(required) <= set(frame.columns),
        "Required market columns missing"
    )

    require(
        len(frame) == 600,
        "Expected 600 monthly market observations"
    )

    require(
        set(frame["ticker"]) == set(TICKERS),
        "Incorrect company set"
    )

    require(
        not frame.duplicated(
            ["ticker", "month"]
        ).any(),
        "Duplicate market observations"
    )

    require(
        not frame[
            [
                "stock_return",
                "sp500_return",
                "spy_return"
            ]
        ].isna().any().any(),
        "Missing original market returns"
    )

    numeric = frame.select_dtypes(
        include=np.number
    ).to_numpy(dtype=float)

    require(
        not np.isinf(numeric).any(),
        "Infinite market values"
    )

    session_dates = pd.to_datetime(
        frame["session_date"],
        format="%Y-%m-%d",
        errors="raise"
    )

    require(
        session_dates.max() <= pd.Timestamp(CUTOFF),
        "Market cutoff exceeded"
    )

    require(
        (
            session_dates.dt.strftime("%Y-%m")
            == frame["month"]
        ).all(),
        "Market date/month mismatch"
    )

    require(
        set(frame["ff3_available"].unique())
        == set([0, 1]),
        "Incorrect FF3 availability flags"
    )

    expected_months = (
        ANALYSIS_PERIODS.astype(str).tolist()
    )

    for ticker, group in frame.groupby("ticker"):

        require(
            sorted(group["month"].tolist())
            == expected_months,
            f"{ticker}: market calendar mismatch"
        )

        require(
            int(group["ff3_available"].sum()) == 59,
            f"{ticker}: FF3 coverage mismatch"
        )

        excluded = group.loc[
            group["ff3_available"] == 0,
            "month"
        ].tolist()

        require(
            excluded == ["2026-10"],
            f"{ticker}: unexpected FF3 gap"
        )

    return frame.sort_values(
        ["ticker", "month"]
    ).reset_index(drop=True)


# ============================================================
# EXPORT MONTH INDEX
# ============================================================

def export_month_index(frame):

    result = frame.copy()

    result.index = result.index.astype(str)
    result.index.name = "month"

    return result.reset_index()


# ============================================================
# BUILD APT ANALYTICAL DATASET
# ============================================================

def build_apt_dataset(market, macro):

    factors = export_month_index(macro)

    merged = market.merge(
        factors,
        how="left",
        on="month",
        validate="many_to_one",
        sort=False
    ).sort_values(
        ["ticker", "month"]
    ).reset_index(drop=True)

    require(
        len(merged) == 600,
        "APT merge changed market row count"
    )

    require(
        not merged.duplicated(
            ["ticker", "month"]
        ).any(),
        "Duplicate APT keys"
    )

    require(
        merged[market.columns].equals(market),
        "Original market data changed during macro merge"
    )

    require(
        merged["macro_available"].notna().all(),
        "Incomplete macro calendar merge"
    )

    ff_available = (
        (merged["ff3_available"] == 1)
        & merged["ff3_rf"].notna()
        & merged["stock_excess_ff3"].notna()
    )

    basic = (
        (merged["macro_available"] == 1)
        & ff_available
    )

    innovation = (
        (merged["macro_innovations_available"] == 1)
        & ff_available
    )

    augmented = (
        basic
        & merged["ff3_mkt_rf"].notna()
    )

    merged["apt_available"] = basic.astype(int)

    merged["apt_innovations_available"] = (
        innovation.astype(int)
    )

    merged["apt_market_augmented_available"] = (
        augmented.astype(int)
    )

    require(
        int(basic.sum()) == 570,
        "Unexpected APT sample size"
    )

    require(
        int(innovation.sum()) == 570,
        "Unexpected innovation APT sample size"
    )

    require(
        int(augmented.sum()) == 570,
        "Unexpected augmented APT sample size"
    )

    innovation_columns = [
        name + "_innovation"
        for name in PRIMARY_FACTORS
    ]

    primary_required = (
        PRIMARY_FACTORS
        + ["stock_excess_ff3"]
    )

    innovation_required = (
        innovation_columns
        + ["stock_excess_ff3"]
    )

    require(
        merged.loc[
            basic,
            primary_required
        ].notna().all().all(),
        "Incomplete primary APT sample"
    )

    require(
        merged.loc[
            innovation,
            innovation_required
        ].notna().all().all(),
        "Incomplete innovation APT sample"
    )

    company_results = []

    for ticker, group in merged.groupby("ticker"):

        complete = group.loc[
            group["apt_available"] == 1
        ]

        missing = group.loc[
            group["apt_available"] == 0,
            "month"
        ].tolist()

        require(
            len(complete) == 57,
            f"{ticker}: incorrect APT sample size"
        )

        require(
            missing == [
                "2025-10",
                "2025-11",
                "2026-10"
            ],
            f"{ticker}: unexpected excluded periods"
        )

        company_results.append(
            dict(
                ticker=ticker,
                total_months=len(group),
                apt_available_months=len(complete),
                excluded_months=missing
            )
        )

    return merged, company_results


# ============================================================
# INDEPENDENT CSV READ-BACK VALIDATION
#
# Python csv + positional NumPy validation.
# No deprecated pandas float_precision argument.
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
        f"{path.name}: saved column mismatch"
    )

    require(
        len(rows) == len(frame),
        f"{path.name}: saved row count mismatch"
    )

    errors = [0.0]

    for column in frame.columns:

        expected = frame[column]

        actual = [
            row[column]
            for row in rows
        ]

        expected_missing = (
            expected.isna().to_numpy(dtype=bool)
        )

        actual_missing = np.asarray(
            [
                value == ""
                for value in actual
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

            saved = np.asarray(
                [
                    float(value)
                    if value != ""
                    else np.nan
                    for value in actual
                ],
                dtype=float
            )

            original = expected.to_numpy(
                dtype=float
            )

            error = verify_numeric(
                original,
                saved,
                f"{path.name}: {column}"
            )

            errors.append(error)

        else:

            original = (
                expected.fillna("")
                .astype(str)
                .to_numpy()
            )

            saved = np.asarray(
                actual,
                dtype=str
            )

            require(
                np.array_equal(
                    original[valid],
                    saved[valid]
                ),
                f"{path.name}: text mismatch: {column}"
            )

    temporary.replace(path)

    print(
        f"{path.name}: {len(frame)} rows | PASS"
    )

    return max(errors)


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 75, flush=True)
    print("FINANCIAL ANALYSIS PROJECT", flush=True)
    print("MACROECONOMIC DATA ENGINEERING", flush=True)
    print("VERSION 2.0 - VERIFIED SOURCE RESOLUTION", flush=True)
    print("=" * 75, flush=True)

    # --------------------------------------------------------
    # 01. VERIFY SOURCE AUDITS
    # --------------------------------------------------------

    print("\n01 | VERIFY SOURCE AUDITS")

    inventory, previous_details = (
        verify_previous_audits()
    )

    # --------------------------------------------------------
    # 02. LOAD FRED SOURCES
    # --------------------------------------------------------

    print("\n02 | RESOLVE AND LOAD FRED SOURCES")

    macro = build_macro_history(
        inventory,
        previous_details
    )

    require(
        len(SOURCE_DETAILS) == 11,
        "Incorrect macroeconomic source count"
    )

    print(
        f"Historical monthly periods: {len(macro)}"
    )

    # --------------------------------------------------------
    # 03. TRANSFORM ECONOMIC VARIABLES
    # --------------------------------------------------------

    print("\n03 | TRANSFORM MACROECONOMIC FACTORS")

    macro = build_factors(macro)

    print(
        f"Primary macro factors: {len(PRIMARY_FACTORS)}"
    )

    print(
        f"Additional macro factors: {len(ADDITIONAL_FACTORS)}"
    )

    # --------------------------------------------------------
    # 04. BUILD HISTORICAL EXPECTATIONS
    # --------------------------------------------------------

    print("\n04 | BUILD FACTOR INNOVATION PROXIES")

    macro, expectation_checks = build_innovations(
        macro
    )

    print(
        f"Historical expectation checks: "
        f"{expectation_checks}"
    )

    print(
        "Later observation periods used in "
        "expectation estimates: NO"
    )

    # --------------------------------------------------------
    # 05. SELECT ANALYTICAL PERIOD
    # --------------------------------------------------------

    print("\n05 | ALIGN MACROECONOMIC CALENDAR")

    monthly = prepare_analysis_period(macro)

    print(
        f"Analytical macro months: {len(monthly)}/60"
    )

    print(
        "Complete primary macro periods: "
        f"{int(monthly['macro_available'].sum())}/60"
    )

    # --------------------------------------------------------
    # 06. BUILD APT DATASET
    # --------------------------------------------------------

    print("\n06 | BUILD APT ANALYTICAL DATASET")

    market = load_market_data()

    apt, company_results = build_apt_dataset(
        market,
        monthly
    )

    print("Original market data preserved: PASS")

    print(
        f"APT analytical rows: {len(apt)}/600"
    )

    print(
        "Complete APT rows: "
        f"{int(apt['apt_available'].sum())}"
    )

    # --------------------------------------------------------
    # 07. METHODOLOGICAL LIMITATIONS
    # --------------------------------------------------------

    warn(
        "FRED observations may be revised after "
        "their original release. This is not a "
        "point-in-time vintage database."
    )

    warn(
        "Contemporaneous macroeconomic factors "
        "are intended for explanatory regression, "
        "not real-time forecasting."
    )

    warn(
        "Expanding historical means are proxies "
        "for expectations, not observed market forecasts."
    )

    warn(
        "WTI monthly average changes are economic "
        "factors, not investable futures returns."
    )

    warn(
        "GS10 and TB3MS use different yield conventions. "
        "Their difference is an approximate term spread."
    )

    warn(
        "October 2026 FF3 risk-free rate is unavailable; "
        "this month is excluded from excess-return APT."
    )

    # --------------------------------------------------------
    # 08. SAVE AND VERIFY OUTPUT DATASETS
    # --------------------------------------------------------

    print("\n07 | SAVE AND VERIFY OUTPUT DATASETS")

    datasets = [
        (
            HISTORY_OUTPUT,
            export_month_index(macro)
        ),
        (
            MONTHLY_OUTPUT,
            export_month_index(monthly)
        ),
        (
            APT_OUTPUT,
            apt
        )
    ]

    saved_errors = []

    for path, frame in datasets:

        saved_errors.append(
            save_verified_csv(frame, path)
        )

    # --------------------------------------------------------
    # 09. FINAL VALIDATION
    # --------------------------------------------------------

    maximum_error = max(
        NUMERICAL_ERRORS,
        default=0.0
    )

    require(
        maximum_error <= TOLERANCE,
        "Final numerical tolerance exceeded"
    )

    require(
        len(SOURCE_HASHES) == 13,
        "Incorrect verified source file count"
    )

    require(
        len(company_results) == 10,
        "Incorrect company result count"
    )

    factor_coverage = dict(
        (
            name,
            dict(
                available_months=int(
                    monthly[name].notna().sum()
                ),
                missing_months=monthly.index[
                    monthly[name].isna()
                ].astype(str).tolist()
            )
        )
        for name in PRIMARY_FACTORS + ADDITIONAL_FACTORS
    )

    excluded_months = sorted(
        apt.loc[
            apt["apt_available"] == 0,
            "month"
        ].unique().tolist()
    )

    # --------------------------------------------------------
    # 10. SAVE CENTRAL AUDIT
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

        source_history_start=HISTORY_START,

        analysis_start=ANALYSIS_START,

        analysis_end=ANALYSIS_END,

        numerical_tolerance=TOLERANCE,

        macroeconomic_series=len(SOURCE_DETAILS),

        monthly_source_series=len(MONTHLY_SERIES),

        daily_source_series=len(DAILY_SERIES),

        historical_months=len(macro),

        analytical_months=len(monthly),

        primary_factors=PRIMARY_FACTORS,

        additional_factors=ADDITIONAL_FACTORS,

        expectation_method=(
            "Expanding mean using strictly prior months"
        ),

        minimum_expectation_history=(
            MIN_EXPECTATION_HISTORY
        ),

        expectation_checks=expectation_checks,

        factor_coverage=factor_coverage,

        complete_macro_months=int(
            monthly["macro_available"].sum()
        ),

        complete_macro_innovation_months=int(
            monthly[
                "macro_innovations_available"
            ].sum()
        ),

        companies=len(company_results),

        preserved_market_rows=len(apt),

        apt_available_rows=int(
            apt["apt_available"].sum()
        ),

        apt_innovation_available_rows=int(
            apt["apt_innovations_available"].sum()
        ),

        apt_market_augmented_available_rows=int(
            apt["apt_market_augmented_available"].sum()
        ),

        excluded_apt_months=excluded_months,

        company_results=company_results,

        numerical_checks=len(NUMERICAL_ERRORS),

        max_absolute_numerical_error=maximum_error,

        max_csv_roundtrip_error=max(saved_errors),

        unexpected_missing_periods=0,

        duplicate_keys=0,

        error_count=0,

        warning_count=len(WARNINGS),

        warnings=WARNINGS,

        source_details=SOURCE_DETAILS,

        source_sha256=SOURCE_HASHES,

        output_sha256=dict(
            (
                relative(path),
                sha256(path)
            )
            for path, frame in datasets
        ),

        methodological_notes=[
            "FRED source files resolved from verified global inventory.",
            "Exact source filenames and SHA-256 hashes preserved.",
            "Ambiguous source filenames generate errors.",
            "No missing values were interpolated.",
            "No raw source files were modified.",
            "Source percentage levels are preserved.",
            "Decimal rate levels are stored separately.",
            "Daily economic series use monthly means.",
            "Logarithmic changes require positive monthly levels.",
            "Factor innovations use earlier observation periods only.",
            "Historical observations may contain later revisions.",
            "Real-time backtesting requires vintage and release-date controls.",
            "APT factors were selected before regression estimation.",
            "The primary sample excludes three incomplete months.",
            "No regression models were estimated at this stage.",
            "All 600 original market observations are preserved.",
            "CSV outputs validated using Python csv and NumPy."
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
    print("MACROECONOMIC DATA ENGINEERING SUMMARY")
    print("=" * 75)

    print(
        f"Macroeconomic source series: "
        f"{len(SOURCE_DETAILS)}/11"
    )

    print(
        f"Verified source files: "
        f"{len(SOURCE_HASHES)}"
    )

    print(
        f"Historical monthly periods: "
        f"{len(macro)}/131"
    )

    print(
        f"Analytical monthly periods: "
        f"{len(monthly)}/60"
    )

    print(
        f"Primary macro factors: "
        f"{len(PRIMARY_FACTORS)}/5"
    )

    print(
        f"Additional macro factors: "
        f"{len(ADDITIONAL_FACTORS)}/4"
    )

    print("-" * 75)

    print(
        "Complete primary macro months: "
        f"{report['complete_macro_months']}/60"
    )

    print(
        "Complete macro innovation months: "
        f"{report['complete_macro_innovation_months']}/60"
    )

    print(
        f"Preserved monthly market rows: "
        f"{len(apt)}/600"
    )

    print(
        "APT model-ready rows: "
        f"{report['apt_available_rows']}/600"
    )

    print(
        "APT innovation model-ready rows: "
        f"{report['apt_innovation_available_rows']}/600"
    )

    print(
        "Market-augmented APT rows: "
        f"{report['apt_market_augmented_available_rows']}/600"
    )

    print(
        "APT observations per company: "
        f"{report['apt_available_rows'] // 10}"
    )

    print(
        f"Excluded months: {excluded_months}"
    )

    print("-" * 75)

    print(
        f"Historical expectation checks: "
        f"{expectation_checks}"
    )

    print(
        f"Numerical checks: "
        f"{len(NUMERICAL_ERRORS)}"
    )

    print(
        f"CSV read-back checks: "
        f"{len(saved_errors)}/3"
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

    print("Unexpected missing periods: 0")
    print("Duplicate keys: 0")
    print("Errors: 0")

    print(
        f"Warnings: {len(WARNINGS)}"
    )

    print(
        f"Audit status: {report['status']}"
    )

    print("\nVerified FRED source mapping:")

    for name, details in SOURCE_DETAILS.items():

        print(
            f"{name}: {details['source_file']}"
        )

    print("\nGenerated files:")

    for path, frame in datasets:
        print(relative(path))

    print(relative(AUDIT_OUTPUT))

    print("=" * 75)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())