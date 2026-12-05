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

RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

PROCESSED.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

CUTOFF = "2026-10-31"
BASE_START = "2021-10-01"
DAILY_START = "2025-11-01"
MONTHLY_START = "2021-11"
TOLERANCE = 1e-12

TICKERS = [
    "AAPL", "JPM", "XOM", "JNJ", "WMT",
    "AMZN", "CAT", "GOOGL", "NEE", "NEM"
]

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

SECTOR_METRICS = [
    "forward_pe",
    "price_to_book",
    "dividend_yield_pct",
    "eps_growth_3_5y_pct",
    "average_market_cap_usd_m",
    "number_of_holdings",
    "expense_ratio_pct",
    "sec_yield_pct"
]

CORE_METRICS = [
    "revenue",
    "operating_income",
    "net_income",
    "total_assets",
    "total_liabilities",
    "equity",
    "cash",
    "operating_cash_flow",
    "capex",
    "eps_basic",
    "eps_diluted"
]

RATIO_COLUMNS = [
    "revenue_growth",
    "net_profit_margin_parent",
    "operating_margin",
    "roa_average_assets",
    "roe_average_parent_equity",
    "liabilities_to_assets",
    "liabilities_to_equity",
    "equity_ratio",
    "cash_to_assets",
    "ocf_margin",
    "capex_intensity",
    "fcf_margin",
    "eps_diluted_growth"
]

GLOBAL_AUDIT = RESULTS / "global_data_audit.json"
INVENTORY = RESULTS / "global_data_inventory.csv"

MARKET_AUDIT = RESULTS / "market_returns_audit.json"
RISK_AUDIT = RESULTS / "risk_factors_audit.json"
MACRO_AUDIT = RESULTS / "macroeconomic_factors_audit.json"

FINANCIAL_AUDIT = (
    RESULTS / "financial_statement_extraction_audit.json"
)

SECTOR_EXTRACTION_AUDIT = (
    RESULTS / "sector_extraction_audit.json"
)

SECTOR_MANIFEST = (
    RAW / "sector_data/sector_manifest.json"
)

SECTOR_FUNDAMENTALS_MANIFEST = (
    RAW / "sector_data/fundamentals"
    / "sector_fundamentals_manifest.json"
)

PRICE_INPUT = (
    PROCESSED / "market_prices_aligned.csv"
)

DAILY_INPUT = (
    PROCESSED / "market_factors_daily.csv"
)

MONTHLY_INPUT = (
    PROCESSED / "market_macro_monthly.csv"
)

FINANCIAL_INPUT = (
    PROCESSED / "financial_statements_annual.csv"
)

LINEAGE_INPUT = (
    PROCESSED / "financial_statement_lineage.csv"
)

BALANCE_INPUT = (
    RESULTS / "financial_balance_checks.csv"
)

FUNDAMENTALS_INPUT = (
    PROCESSED / "sector_fundamentals.csv"
)

PRICE_OUTPUT = (
    PROCESSED / "sector_prices_aligned.csv"
)

DAILY_OUTPUT = (
    PROCESSED / "market_sector_daily.csv"
)

MONTHLY_OUTPUT = (
    PROCESSED / "market_sector_monthly.csv"
)

FINANCIAL_OUTPUT = (
    PROCESSED / "company_financial_ratios_annual.csv"
)

SNAPSHOT_OUTPUT = (
    PROCESSED / "company_sector_snapshot.csv"
)

AUDIT_OUTPUT = (
    RESULTS / "financial_sector_data_audit.json"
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


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


def read_csv_records(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def warn(message):

    WARNINGS.append(message)

    print(
        f"WARNING: {message}",
        flush=True
    )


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
        f"{label}: numerical tolerance exceeded: {error}"
    )

    NUMERICAL_ERRORS.append(error)

    return error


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


# ============================================================
# VERIFY PREVIOUS AUDITS
# ============================================================

def load_audits():

    global_audit = read_json(GLOBAL_AUDIT)
    market = read_json(MARKET_AUDIT)
    risk = read_json(RISK_AUDIT)
    macro = read_json(MACRO_AUDIT)
    financial = read_json(FINANCIAL_AUDIT)
    sector = read_json(SECTOR_EXTRACTION_AUDIT)

    accepted = (
        "PASS",
        "PASS_WITH_WARNINGS",
        "PASS_WITH_LIMITATIONS"
    )

    for label, audit in [
        ("Global", global_audit),
        ("Market", market),
        ("Risk", risk),
        ("Macro", macro),
        ("Financial", financial),
        ("Sector fundamentals", sector)
    ]:

        require(
            audit["status"] in accepted,
            f"{label}: previous audit failed"
        )

        require(
            audit.get("error_count", 0) == 0,
            f"{label}: previous audit contains errors"
        )

        if "analysis_cutoff" in audit:

            require(
                audit["analysis_cutoff"] == CUTOFF,
                f"{label}: cutoff mismatch"
            )

        if "max_absolute_numerical_error" in audit:

            require(
                audit["max_absolute_numerical_error"]
                <= TOLERANCE,
                f"{label}: previous numerical error"
            )

    require(
        global_audit["failed_modules"] == 0,
        "Global audit contains failed modules"
    )

    require(
        financial["annual_periods"] == 50
        and financial["core_rows"] == 560
        and financial["nonempty_core"] == 545,
        "Financial extraction coverage mismatch"
    )

    require(
        financial["balance_checks_passed"] == 50,
        "Previous balance checks incomplete"
    )

    require(
        financial["original_html_verified"] == 50,
        "Original reports were not fully verified"
    )

    require(
        sector["accepted_etfs"] == 10
        and sector["extracted_metrics"] == 80,
        "Sector fundamentals coverage mismatch"
    )

    verify_hash(
        INVENTORY,
        global_audit["inventory_sha256"]
    )

    rows = read_csv_records(INVENTORY)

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

    input_checks = [
        (PRICE_INPUT, market),
        (DAILY_INPUT, risk),
        (MONTHLY_INPUT, macro),
        (FINANCIAL_INPUT, financial),
        (LINEAGE_INPUT, financial),
        (BALANCE_INPUT, financial)
    ]

    for path, audit in input_checks:

        verify_hash(
            path,
            audit["output_sha256"][relative(path)]
        )

    verify_hash(
        FUNDAMENTALS_INPUT,
        sector["csv_sha256"]
    )

    print("Previous audits: PASS")
    print("Analytical input hashes: PASS")

    return inventory


# ============================================================
# RESOLVE REGISTERED SOURCE FILES
# ============================================================

def verify_inventory_source(path, inventory):

    key = relative(path)

    require(
        key in inventory,
        f"Source not registered: {key}"
    )

    verify_hash(
        path,
        inventory[key]
    )


# ============================================================
# LOAD COMMON MARKET CALENDAR
# ============================================================

def load_market_calendar():

    frame = read_csv(PRICE_INPUT)

    require(
        "session_date" in frame.columns,
        "Market calendar column missing"
    )

    dates = pd.DatetimeIndex(
        pd.to_datetime(
            frame["session_date"],
            format="%Y-%m-%d",
            errors="raise"
        )
    )

    require(
        len(dates) == 1276,
        "Expected 1276 common price sessions"
    )

    require(
        not dates.has_duplicates,
        "Duplicate market sessions"
    )

    require(
        dates.is_monotonic_increasing,
        "Unordered market sessions"
    )

    require(
        dates[0] == pd.Timestamp(BASE_START)
        and dates[-1] == pd.Timestamp("2026-10-30"),
        "Market calendar boundaries mismatch"
    )

    return dates


# ============================================================
# RESOLVE SOURCE COLUMNS
# ============================================================

def normalize_column(value):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def resolve_column(frame, aliases, label):

    names = [
        column
        for column in frame.columns
        if normalize_column(column) in aliases
    ]

    require(
        len(names) == 1,
        f"{label}: cannot uniquely identify column. "
        f"Available columns: {frame.columns.tolist()}"
    )

    return names[0]


# ============================================================
# LOAD VERIFIED SECTOR ETF PRICES
# ============================================================

def load_sector_prices(inventory, calendar):

    verify_inventory_source(
        SECTOR_MANIFEST,
        inventory
    )

    manifest = read_json(SECTOR_MANIFEST)

    require(
        manifest["status"] in (
            "PASS",
            "PASS_WITH_WARNINGS"
        ),
        "Sector manifest failed"
    )

    require(
        manifest["passed"] == 10
        and manifest["failed"] == 0,
        "Incomplete sector ETF coverage"
    )

    require(
        manifest["cutoff"] == CUTOFF,
        "Sector cutoff mismatch"
    )

    records = manifest["files"]

    require(
        len(records) == 10,
        "Expected ten ETF source records"
    )

    require(
        set(item["ticker"] for item in records)
        == set(SECTOR_MAP.values()),
        "ETF ticker set mismatch"
    )

    require(
        len({
            item["company"]
            for item in records
        }) == 10,
        "Duplicate company in sector manifest"
    )

    aligned = pd.DataFrame(
        index=calendar
    )

    metadata = dict()

    for item in records:

        etf = item["ticker"]
        ticker = item["company"]

        require(
            SECTOR_MAP[ticker] == etf,
            "Sector mapping mismatch"
        )

        require(
            item["status"] == "PASS",
            f"{etf}: source did not pass"
        )

        require(
            float(item["required_completeness_pct"])
            == 100.0,
            f"{etf}: incomplete required history"
        )

        path = ROOT / item["file"]

        verify_inventory_source(
            path,
            inventory
        )

        require(
            SOURCE_HASHES[relative(path)]
            == item["sha256"],
            f"{etf}: sector manifest hash mismatch"
        )

        frame = read_csv(path)

        require(
            len(frame) == item["observations"],
            f"{etf}: source row count mismatch"
        )

        date_column = resolve_column(
            frame,
            ("date", "sessiondate", "data"),
            f"{etf}: date"
        )

        adjusted_column = resolve_column(
            frame,
            (
                "adjclose",
                "adjustedclose",
                "adjustedclosingprice",
                "adjcloseprice"
            ),
            f"{etf}: adjusted close"
        )

        dates = pd.DatetimeIndex(
            pd.to_datetime(
                frame[date_column],
                errors="raise"
            )
        )

        require(
            not dates.isna().any(),
            f"{etf}: missing dates"
        )

        require(
            not dates.has_duplicates,
            f"{etf}: duplicate dates"
        )

        require(
            dates.is_monotonic_increasing,
            f"{etf}: unordered dates"
        )

        require(
            dates.max() == pd.Timestamp(
                item["last_date"]
            ),
            f"{etf}: last date mismatch"
        )

        values = pd.to_numeric(
            frame[adjusted_column],
            errors="raise"
        )

        require(
            np.isfinite(
                values.to_numpy(dtype=float)
            ).all(),
            f"{etf}: nonfinite adjusted prices"
        )

        require(
            (values > 0).all(),
            f"{etf}: nonpositive adjusted prices"
        )

        series = pd.Series(
            values.to_numpy(dtype=float),
            index=dates,
            name=etf
        )

        selected = series.loc[
            BASE_START:CUTOFF
        ]

        require(
            selected.index.equals(calendar),
            f"{etf}: common calendar mismatch"
        )

        aligned[etf] = selected

        metadata[ticker] = dict(
            sector_etf=etf,
            sector=item["sector"],
            sector_source_file=item["file"],
            sector_source_sha256=item["sha256"]
        )

        print(
            f"{ticker} -> {etf}: "
            f"{len(selected)} sessions | PASS"
        )

    aligned.index.name = "session_date"

    require(
        aligned.shape == (1276, 10),
        "Sector price matrix shape mismatch"
    )

    require(
        not aligned.isna().any().any(),
        "Missing aligned sector prices"
    )

    return aligned, metadata


# ============================================================
# CALCULATE SECTOR RETURNS
# ============================================================

def calculate_sector_returns(prices, monthly=False):

    if monthly:

        prices = prices.groupby(
            prices.index.to_period("M"),
            sort=True
        ).tail(1)

        require(
            len(prices) == 61,
            "Expected 61 sector month-end prices"
        )

        expected_months = pd.period_range(
            "2021-10",
            "2026-10",
            freq="M"
        )

        require(
            prices.index.to_period("M").equals(
                expected_months
            ),
            "Sector monthly calendar mismatch"
        )

    previous = prices.shift(1)

    simple = prices / previous - 1

    logarithmic = np.log(prices).diff()

    independent_simple = (
        prices - previous
    ) / previous

    independent_log = np.log1p(simple)

    verify_numeric(
        simple.iloc[1:],
        independent_simple.iloc[1:],
        "Sector simple returns"
    )

    verify_numeric(
        logarithmic.iloc[1:],
        independent_log.iloc[1:],
        "Sector log returns"
    )

    require(
        (simple.iloc[1:] > -1).all().all(),
        "Invalid sector return"
    )

    return dict(
        prices=prices,
        previous=previous,
        simple=simple,
        log=logarithmic
    )


# ============================================================
# VERIFY SECTOR MONTHLY COMPOUNDING
# ============================================================

def verify_sector_compounding(daily, monthly):

    simple = daily["simple"].iloc[1:]
    logarithmic = daily["log"].iloc[1:]

    compounded = (
        (1 + simple)
        .groupby(simple.index.to_period("M"))
        .prod()
        - 1
    )

    aggregated_log = logarithmic.groupby(
        logarithmic.index.to_period("M")
    ).sum()

    periods = (
        monthly["prices"]
        .index[1:]
        .to_period("M")
    )

    compounded = compounded.reindex(periods)

    aggregated_log = aggregated_log.reindex(periods)

    verify_numeric(
        compounded.to_numpy(),
        monthly["simple"].iloc[1:].to_numpy(),
        "Sector monthly compounding"
    )

    verify_numeric(
        aggregated_log.to_numpy(),
        monthly["log"].iloc[1:].to_numpy(),
        "Sector monthly log aggregation"
    )

    require(
        compounded.shape == (60, 10),
        "Sector compounding count mismatch"
    )

    return 600, 600


# ============================================================
# MERGE SECTOR RETURNS WITH COMPANY RETURNS
# ============================================================

def merge_sector_returns(
    input_path,
    matrices,
    metadata,
    expected_rows,
    frequency
):

    market = read_csv(input_path)

    require(
        len(market) == expected_rows,
        "Unexpected market input row count"
    )

    require(
        set(market["ticker"]) == set(TICKERS),
        "Market company set mismatch"
    )

    require(
        not market.duplicated(
            ["ticker", "session_date"]
        ).any(),
        "Duplicate market observations"
    )

    market = market.sort_values(
        ["ticker", "session_date"]
    ).reset_index(drop=True)

    result_parts = []

    for ticker, group in market.groupby("ticker"):

        group = group.copy()

        etf = SECTOR_MAP[ticker]

        dates = pd.DatetimeIndex(
            pd.to_datetime(
                group["session_date"],
                errors="raise"
            )
        )

        require(
            dates.isin(
                matrices["prices"].index
            ).all(),
            f"{ticker}: sector sessions missing"
        )

        previous_dates = pd.Series(
            matrices["prices"].index,
            index=matrices["prices"].index
        ).shift(1)

        actual_previous = pd.DatetimeIndex(
            pd.to_datetime(
                group["previous_session_date"],
                errors="raise"
            )
        )

        expected_previous = pd.DatetimeIndex(
            previous_dates.loc[dates]
        )

        require(
            actual_previous.equals(expected_previous),
            f"{ticker}: sector previous session mismatch"
        )

        group["sector_etf"] = etf

        group["sector"] = metadata[ticker]["sector"]

        group["sector_adjusted_close"] = (
            matrices["prices"]
            .loc[dates, etf]
            .to_numpy()
        )

        group["sector_previous_adjusted_close"] = (
            matrices["previous"]
            .loc[dates, etf]
            .to_numpy()
        )

        group["sector_return"] = (
            matrices["simple"]
            .loc[dates, etf]
            .to_numpy()
        )

        group["sector_log_return"] = (
            matrices["log"]
            .loc[dates, etf]
            .to_numpy()
        )

        group["stock_minus_sector_return"] = (
            group["stock_return"]
            - group["sector_return"]
        )

        group["sector_minus_sp500_return"] = (
            group["sector_return"]
            - group["sp500_return"]
        )

        group["sector_minus_spy_return"] = (
            group["sector_return"]
            - group["spy_return"]
        )

        verify_numeric(
            group["stock_minus_sector_return"]
            + group["sector_return"],
            group["stock_return"],
            f"{ticker}: stock-sector reconstruction"
        )

        if "ff3_rf" in group.columns:

            group["sector_excess_ff3"] = (
                group["sector_return"]
                - group["ff3_rf"]
            )

            available = group["ff3_rf"].notna()

            verify_numeric(
                group.loc[
                    available,
                    "sector_excess_ff3"
                ]
                + group.loc[available, "ff3_rf"],
                group.loc[
                    available,
                    "sector_return"
                ],
                f"{ticker}: sector excess FF3"
            )

        if "ff5_rf" in group.columns:

            group["sector_excess_ff5"] = (
                group["sector_return"]
                - group["ff5_rf"]
            )

            available = group["ff5_rf"].notna()

            verify_numeric(
                group.loc[
                    available,
                    "sector_excess_ff5"
                ]
                + group.loc[available, "ff5_rf"],
                group.loc[
                    available,
                    "sector_return"
                ],
                f"{ticker}: sector excess FF5"
            )

        result_parts.append(group)

    result = pd.concat(
        result_parts,
        ignore_index=True
    ).sort_values(
        ["ticker", "session_date"]
    ).reset_index(drop=True)

    require(
        len(result) == expected_rows,
        "Sector merge changed market row count"
    )

    require(
        result[market.columns].equals(market),
        "Original market observations changed"
    )

    required_sector_columns = [
        "sector_return",
        "sector_log_return",
        "stock_minus_sector_return",
        "sector_adjusted_close",
        "sector_previous_adjusted_close"
    ]

    require(
        not result[
            required_sector_columns
        ].isna().any().any(),
        "Missing sector return observations"
    )

    require(
        np.isfinite(
            result[
                required_sector_columns
            ].to_numpy(dtype=float)
        ).all(),
        "Nonfinite sector observations"
    )

    for ticker, group in result.groupby("ticker"):

        require(
            len(group) == expected_rows // 10,
            f"{ticker}: sector coverage mismatch"
        )

    print(
        f"{frequency}: "
        f"{len(result)}/{expected_rows} | PASS"
    )

    return result


# ============================================================
# VERIFY FINANCIAL DATA LINEAGE
# ============================================================

def verify_financial_lineage():

    annual = read_csv_records(FINANCIAL_INPUT)
    lineage = read_csv_records(LINEAGE_INPUT)

    require(
        len(annual) == 50,
        "Expected 50 company-year observations"
    )

    annual_lookup = dict(
        (
            (
                row["ticker"],
                row["fiscal_period_end"]
            ),
            row
        )
        for row in annual
    )

    require(
        len(annual_lookup) == 50,
        "Duplicate annual observations"
    )

    expected_keys = set()

    for ticker, end in annual_lookup:

        metrics = CORE_METRICS.copy()

        if ticker == "JPM":

            metrics += [
                "net_interest_income",
                "noninterest_income"
            ]

        for metric in metrics:

            expected_keys.add(
                (ticker, end, metric)
            )

    require(
        len(expected_keys) == 560,
        "Core financial metric coverage mismatch"
    )

    lineage_lookup = dict()

    for row in lineage:

        key = (
            row["ticker"],
            row["fiscal_period_end"],
            row["metric"]
        )

        require(
            key not in lineage_lookup,
            f"Duplicate financial lineage: {key}"
        )

        lineage_lookup[key] = row

    require(
        expected_keys <= set(lineage_lookup),
        "Incomplete financial lineage"
    )

    available = 0

    for key in expected_keys:

        ticker, end, metric = key

        source = annual_lookup[
            ticker,
            end
        ][metric]

        evidence = lineage_lookup[key]["value"]

        require(
            (source == "") == (evidence == ""),
            f"Financial missing-value mismatch: {key}"
        )

        if source != "":

            require(
                Decimal(source) == Decimal(evidence),
                f"Financial value mismatch: {key}"
            )

            available += 1

    require(
        available == 545,
        "Available financial values mismatch"
    )

    print(
        "Financial lineage verification: 560/560"
    )

    return lineage_lookup


# ============================================================
# SAFE FINANCIAL RATIO
#
# Missing or nonpositive denominators are not replaced.
# ============================================================

def financial_ratio(numerator, denominator, label):

    numerator = numerator.astype(float)

    denominator = denominator.astype(float)

    valid = (
        numerator.notna()
        & denominator.notna()
        & (denominator > 0)
    )

    result = pd.Series(
        np.nan,
        index=numerator.index,
        dtype=float
    )

    result.loc[valid] = (
        numerator.loc[valid]
        / denominator.loc[valid]
    )

    independent = np.asarray(
        [
            float(
                Decimal(str(n))
                / Decimal(str(d))
            )
            if ok else np.nan
            for n, d, ok in zip(
                numerator,
                denominator,
                valid
            )
        ],
        dtype=float
    )

    verify_numeric(
        result,
        independent,
        label
    )

    return result


# ============================================================
# PREPARE COMPANY FINANCIAL RATIOS
# ============================================================

def build_financial_ratios(lineage):

    financial = read_csv(FINANCIAL_INPUT)

    require(
        len(financial) == 50,
        "Incorrect financial input count"
    )

    require(
        set(financial["ticker"]) == set(TICKERS),
        "Incorrect financial company set"
    )

    require(
        not financial.duplicated(
            ["ticker", "fiscal_period_end"]
        ).any(),
        "Duplicate financial observations"
    )

    financial = financial.sort_values(
        ["ticker", "fiscal_period_end"]
    ).reset_index(drop=True)

    required = CORE_METRICS + [
        "equity_parent",
        "net_income_consolidated",
        "revenue_continuing"
    ]

    require(
        set(required) <= set(financial.columns),
        "Required financial columns missing"
    )

    for column in required:

        financial[column] = pd.to_numeric(
            financial[column],
            errors="raise"
        )

    require(
        (financial["total_assets"] > 0).all(),
        "Invalid total assets"
    )

    require(
        (financial["revenue"] > 0).all(),
        "Invalid revenue"
    )

    methods = [
        "revenue",
        "operating_income",
        "net_income",
        "equity",
        "cash",
        "capex",
        "eps_diluted"
    ]

    for metric in methods:

        financial[metric + "_method"] = [
            lineage[
                ticker,
                end,
                metric
            ]["method"]
            for ticker, end in zip(
                financial["ticker"],
                financial["fiscal_period_end"]
            )
        ]

    # --------------------------------------------------------
    # Preserve comparable JNJ revenue.
    # --------------------------------------------------------

    financial["revenue_comparable"] = (
        financial["revenue"].copy()
    )

    jnj = financial["ticker"] == "JNJ"

    require(
        financial.loc[
            jnj,
            "revenue_continuing"
        ].notna().all(),
        "Missing JNJ continuing-operation revenue"
    )

    financial.loc[
        jnj,
        "revenue_comparable"
    ] = financial.loc[
        jnj,
        "revenue_continuing"
    ]

    # --------------------------------------------------------
    # Previous-year financial values.
    # --------------------------------------------------------

    grouped = financial.groupby("ticker")

    for ticker, group in grouped:

        require(
            len(group) == 5,
            f"{ticker}: expected five annual periods"
        )

        dates = pd.to_datetime(
            group["fiscal_period_end"]
        )

        intervals = dates.diff().dropna().dt.days

        require(
            intervals.between(330, 385).all(),
            f"{ticker}: inconsistent fiscal-year intervals"
        )

    prior_revenue = grouped[
        "revenue_comparable"
    ].shift(1)

    prior_assets = grouped[
        "total_assets"
    ].shift(1)

    prior_equity = grouped[
        "equity_parent"
    ].shift(1)

    prior_eps = grouped[
        "eps_diluted"
    ].shift(1)

    financial["average_assets"] = (
        financial["total_assets"]
        + prior_assets
    ) / 2

    financial["average_parent_equity"] = (
        financial["equity_parent"]
        + prior_equity
    ) / 2

    # --------------------------------------------------------
    # Growth indicators.
    # --------------------------------------------------------

    financial["revenue_growth"] = (
        financial_ratio(
            financial["revenue_comparable"],
            prior_revenue,
            "Revenue growth"
        )
        - 1
    )

    financial["eps_diluted_growth"] = (
        financial_ratio(
            financial["eps_diluted"],
            prior_eps,
            "EPS growth"
        )
        - 1
    )

    # --------------------------------------------------------
    # Profitability.
    # --------------------------------------------------------

    financial["net_profit_margin_parent"] = (
        financial_ratio(
            financial["net_income"],
            financial["revenue"],
            "Parent net profit margin"
        )
    )

    financial["operating_margin"] = (
        financial_ratio(
            financial["operating_income"],
            financial["revenue"],
            "Operating margin"
        )
    )

    financial["operating_margin_is_proxy"] = (
        financial["operating_income_method"]
        .eq("DERIVED_PROXY")
        .astype(int)
    )

    financial["roa_average_assets"] = (
        financial_ratio(
            financial["net_income_consolidated"],
            financial["average_assets"],
            "Consolidated ROA"
        )
    )

    # Separately labelled parent-income-based ROA.
    # This is not substituted into consolidated ROA.

    financial["roa_parent_income_proxy"] = (
        financial_ratio(
            financial["net_income"],
            financial["average_assets"],
            "Parent-income ROA proxy"
        )
    )

    financial["roe_average_parent_equity"] = (
        financial_ratio(
            financial["net_income"],
            financial["average_parent_equity"],
            "Parent ROE"
        )
    )

    # End-period supplementary ratios.

    financial["roa_parent_income_end_assets"] = (
        financial_ratio(
            financial["net_income"],
            financial["total_assets"],
            "Parent-income end-assets ROA"
        )
    )

    financial["roe_end_parent_equity"] = (
        financial_ratio(
            financial["net_income"],
            financial["equity_parent"],
            "End-period parent ROE"
        )
    )

    # --------------------------------------------------------
    # Balance sheet ratios.
    # --------------------------------------------------------

    financial["liabilities_to_assets"] = (
        financial_ratio(
            financial["total_liabilities"],
            financial["total_assets"],
            "Liabilities to assets"
        )
    )

    financial["liabilities_to_equity"] = (
        financial_ratio(
            financial["total_liabilities"],
            financial["equity"],
            "Liabilities to equity"
        )
    )

    financial["equity_ratio"] = (
        financial_ratio(
            financial["equity"],
            financial["total_assets"],
            "Equity ratio"
        )
    )

    financial["cash_to_assets"] = (
        financial_ratio(
            financial["cash"],
            financial["total_assets"],
            "Cash to assets"
        )
    )

    # --------------------------------------------------------
    # Cash flow indicators.
    # --------------------------------------------------------

    financial["ocf_margin"] = (
        financial_ratio(
            financial["operating_cash_flow"],
            financial["revenue"],
            "Operating cash flow margin"
        )
    )

    require(
        (
            financial["capex"].dropna() >= 0
        ).all(),
        "Unexpected negative CAPEX"
    )

    financial["capex_intensity"] = (
        financial_ratio(
            financial["capex"],
            financial["revenue"],
            "CAPEX intensity"
        )
    )

    financial["free_cash_flow"] = (
        financial["operating_cash_flow"]
        - financial["capex"]
    )

    financial["fcf_margin"] = (
        financial_ratio(
            financial["free_cash_flow"],
            financial["revenue"],
            "Free cash flow margin"
        )
    )

    financial["fcf_available"] = (
        financial["free_cash_flow"]
        .notna()
        .astype(int)
    )

    # --------------------------------------------------------
    # Verify missing CAPEX was not imputed.
    # --------------------------------------------------------

    missing_capex = financial["ticker"].isin(
        ["JPM", "NEE"]
    )

    require(
        financial.loc[
            missing_capex,
            "capex"
        ].isna().all(),
        "Previously unresolved CAPEX changed"
    )

    require(
        financial.loc[
            missing_capex,
            "free_cash_flow"
        ].isna().all(),
        "FCF calculated without valid CAPEX"
    )

    require(
        int(financial["fcf_available"].sum()) == 40,
        "Unexpected FCF coverage"
    )

    require(
        int(
            financial["operating_margin_is_proxy"].sum()
        ) == 15,
        "Operating margin proxy count mismatch"
    )

    require(
        financial.loc[
            financial["ticker"] == "JPM",
            "operating_margin"
        ].isna().all(),
        "Industrial operating margin applied to JPM"
    )

    # --------------------------------------------------------
    # First fiscal year cannot have annual growth
    # or average balance sheet denominators.
    # --------------------------------------------------------

    first_rows = financial.groupby(
        "ticker",
        sort=False
    ).head(1).index

    for column in [
        "revenue_growth",
        "eps_diluted_growth",
        "average_assets",
        "average_parent_equity",
        "roa_average_assets",
        "roe_average_parent_equity"
    ]:

        require(
            financial.loc[
                first_rows,
                column
            ].isna().all(),
            f"Invalid first-year calculation: {column}"
        )

    financial["sector_etf"] = (
        financial["ticker"].map(SECTOR_MAP)
    )

    financial["financial_year"] = (
        pd.to_datetime(
            financial["fiscal_period_end"]
        ).dt.year
    )

    numeric = financial.select_dtypes(
        include=np.number
    ).to_numpy(dtype=float)

    require(
        not np.isinf(numeric).any(),
        "Infinite financial ratios"
    )

    coverage = dict(
        (
            column,
            int(financial[column].notna().sum())
        )
        for column in RATIO_COLUMNS + [
            "free_cash_flow",
            "roa_parent_income_proxy"
        ]
    )

    return financial, coverage


# ============================================================
# VERIFY BALANCE SHEET RECONCILIATION
# ============================================================

def verify_balance_sheets():

    records = read_csv_records(FINANCIAL_INPUT)

    balances = read_csv_records(BALANCE_INPUT)

    expected = dict(
        (
            (
                row["ticker"],
                row["fiscal_period_end"]
            ),
            Decimal(row["residual"])
        )
        for row in balances
    )

    require(
        len(expected) == 50,
        "Balance verification count mismatch"
    )

    count = 0

    for row in records:

        key = (
            row["ticker"],
            row["fiscal_period_end"]
        )

        assets = Decimal(
            row["total_assets"]
        )

        liabilities = Decimal(
            row["total_liabilities"]
        )

        equity = Decimal(
            row["equity"]
        )

        temporary_equity = Decimal(
            row.get(
                "redeemable_noncontrolling_interest",
                ""
            ) or "0"
        )

        residual = (
            assets
            - liabilities
            - equity
            - temporary_equity
        )

        require(
            residual == 0
            and expected[key] == 0,
            f"Balance sheet mismatch: {key}"
        )

        count += 1

    require(
        count == 50,
        "Incomplete balance sheet validation"
    )

    return count


# ============================================================
# LOAD SECTOR FUNDAMENTALS SNAPSHOT
# ============================================================

def build_sector_snapshot(inventory, metadata):

    verify_inventory_source(
        SECTOR_FUNDAMENTALS_MANIFEST,
        inventory
    )

    manifest = read_json(
        SECTOR_FUNDAMENTALS_MANIFEST
    )

    require(
        manifest["status"] == "PASS"
        and manifest["passed"] == 10,
        "Sector fundamentals manifest failed"
    )

    fundamentals = read_csv(
        FUNDAMENTALS_INPUT
    )

    require(
        len(fundamentals) == 10,
        "Expected ten sector fundamentals rows"
    )

    require(
        set(fundamentals["ticker"])
        == set(SECTOR_MAP.values()),
        "Sector fundamentals ETF mismatch"
    )

    require(
        not fundamentals["ticker"].duplicated().any(),
        "Duplicate sector fundamentals"
    )

    require(
        set(fundamentals["report_date"])
        == set(["2026-09-30"]),
        "Incorrect sector snapshot date"
    )

    require(
        set(SECTOR_METRICS)
        <= set(fundamentals.columns),
        "Missing sector fundamentals metrics"
    )

    manifest_lookup = dict(
        (item["ticker"], item)
        for item in manifest["files"]
    )

    require(
        len(manifest_lookup) == 10,
        "Sector PDF manifest count mismatch"
    )

    for row in fundamentals.to_dict("records"):

        etf = row["ticker"]
        ticker = row["company"]

        require(
            SECTOR_MAP[ticker] == etf,
            "Sector fundamentals company mismatch"
        )

        require(
            metadata[ticker]["sector"] == row["sector"],
            "Sector description mismatch"
        )

        source = manifest_lookup[etf]

        require(
            source["file"] == row["source_file"]
            and source["sha256"] == row["source_sha256"]
            and source["report_date"] == row["report_date"],
            f"{etf}: PDF source metadata mismatch"
        )

        path = ROOT / source["file"]

        verify_inventory_source(
            path,
            inventory
        )

        require(
            SOURCE_HASHES[relative(path)]
            == row["source_sha256"],
            f"{etf}: source PDF hash mismatch"
        )

    for column in SECTOR_METRICS:

        fundamentals[column] = pd.to_numeric(
            fundamentals[column],
            errors="raise"
        )

    values = fundamentals[
        SECTOR_METRICS
    ].to_numpy(dtype=float)

    require(
        values.shape == (10, 8),
        "Sector metric count mismatch"
    )

    require(
        np.isfinite(values).all(),
        "Missing or invalid sector metrics"
    )

    snapshot = fundamentals.rename(
        columns=dict(
            ticker="sector_etf",
            company="ticker"
        )
    )

    snapshot["snapshot_only"] = 1

    snapshot["historical_panel_eligible"] = 0

    return snapshot.sort_values(
        "ticker"
    ).reset_index(drop=True)


# ============================================================
# VERIFY SAVED CSV FILES
#
# Independent Python csv read-back.
# No pandas index alignment or deprecated float_precision.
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

        saved = [
            row[column]
            for row in rows
        ]

        missing_expected = (
            expected.isna().to_numpy(dtype=bool)
        )

        missing_saved = np.asarray(
            [
                value == ""
                for value in saved
            ],
            dtype=bool
        )

        require(
            np.array_equal(
                missing_expected,
                missing_saved
            ),
            f"{path.name}: missing mask mismatch: {column}"
        )

        valid = ~missing_expected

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
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 75, flush=True)
    print("FINANCIAL ANALYSIS PROJECT", flush=True)
    print("FINANCIAL AND SECTOR DATA ENGINEERING", flush=True)
    print("=" * 75, flush=True)

    # --------------------------------------------------------
    # 01. Verify previous sources.
    # --------------------------------------------------------

    print("\n01 | VERIFY PREVIOUS AUDITS")

    inventory = load_audits()

    calendar = load_market_calendar()

    # --------------------------------------------------------
    # 02. Sector adjusted prices.
    # --------------------------------------------------------

    print("\n02 | LOAD SECTOR ETF PRICES")

    sector_prices, metadata = load_sector_prices(
        inventory,
        calendar
    )

    # --------------------------------------------------------
    # 03. Sector returns.
    # --------------------------------------------------------

    print("\n03 | CALCULATE SECTOR RETURNS")

    daily_matrices = calculate_sector_returns(
        sector_prices
    )

    monthly_matrices = calculate_sector_returns(
        sector_prices,
        monthly=True
    )

    compound_checks, log_checks = (
        verify_sector_compounding(
            daily_matrices,
            monthly_matrices
        )
    )

    print(
        f"Sector compounding checks: "
        f"{compound_checks}/600"
    )

    print(
        f"Sector log aggregation checks: "
        f"{log_checks}/600"
    )

    # --------------------------------------------------------
    # 04. Merge sector and market data.
    # --------------------------------------------------------

    print("\n04 | INTEGRATE SECTOR AND MARKET RETURNS")

    daily = merge_sector_returns(
        DAILY_INPUT,
        daily_matrices,
        metadata,
        2500,
        "Daily"
    )

    monthly = merge_sector_returns(
        MONTHLY_INPUT,
        monthly_matrices,
        metadata,
        600,
        "Monthly"
    )

    require(
        int(monthly["apt_available"].sum()) == 570,
        "APT sample changed after sector merge"
    )

    # --------------------------------------------------------
    # 05. Financial lineage and ratios.
    # --------------------------------------------------------

    print("\n05 | VERIFY FINANCIAL STATEMENTS")

    lineage = verify_financial_lineage()

    balance_count = verify_balance_sheets()

    print(
        f"Balance sheet checks: "
        f"{balance_count}/50"
    )

    print("\n06 | CALCULATE FINANCIAL RATIOS")

    financial, ratio_coverage = (
        build_financial_ratios(lineage)
    )

    for column, count in ratio_coverage.items():

        print(
            f"  {column}: {count}/50"
        )

    # --------------------------------------------------------
    # 07. Sector valuation snapshot.
    # --------------------------------------------------------

    print("\n07 | VERIFY SECTOR FUNDAMENTALS")

    snapshot = build_sector_snapshot(
        inventory,
        metadata
    )

    print(
        "Sector valuation metrics: 80/80"
    )

    # --------------------------------------------------------
    # 08. Methodological limitations.
    # --------------------------------------------------------

    warn(
        "Sector ETF adjusted returns are proxies "
        "for sector performance and include ETF effects."
    )

    warn(
        "Stock-sector return differences are not "
        "regression-based abnormal returns."
    )

    warn(
        "Sector ETF holdings may include the studied "
        "company, creating benchmark overlap."
    )

    warn(
        "Sector fundamentals are a September 2026 "
        "snapshot, not a historical valuation panel."
    )

    warn(
        "JPM revenue and cash definitions are "
        "bank-specific; cross-sector comparability "
        "is limited."
    )

    warn(
        "JPM industrial operating margin is not applicable."
    )

    warn(
        "XOM, JNJ and NEM operating margins use "
        "derived operating income proxies."
    )

    warn(
        "CAPEX and FCF remain unavailable for JPM "
        "and NEE under the selected comparable definition."
    )

    warn(
        "JNJ revenue growth uses continuing operations. "
        "Other ratios retain original fiscal-year values."
    )

    warn(
        "First-year growth and average balance sheet "
        "ratios remain missing without an opening period."
    )

    warn(
        "Consolidated ROA and parent-income ROA "
        "proxy are kept separate."
    )

    warn(
        "Financial ratios are descriptive. Historical "
        "monthly panel integration requires filing-date "
        "and information-availability controls."
    )

    # --------------------------------------------------------
    # 09. Save and verify outputs.
    # --------------------------------------------------------

    print("\n08 | SAVE AND VERIFY DATASETS")

    prices_export = sector_prices.copy()

    prices_export.index = (
        prices_export.index.strftime("%Y-%m-%d")
    )

    prices_export.index.name = "session_date"

    prices_export = prices_export.reset_index()

    datasets = [
        (PRICE_OUTPUT, prices_export),
        (DAILY_OUTPUT, daily),
        (MONTHLY_OUTPUT, monthly),
        (FINANCIAL_OUTPUT, financial),
        (SNAPSHOT_OUTPUT, snapshot)
    ]

    saved_errors = []

    for path, frame in datasets:

        saved_errors.append(
            save_verified_csv(frame, path)
        )

    max_error = max(
        NUMERICAL_ERRORS,
        default=0.0
    )

    require(
        max_error <= TOLERANCE,
        "Final numerical tolerance exceeded"
    )

    # --------------------------------------------------------
    # 10. Central audit.
    # --------------------------------------------------------

    report = dict(
        created_utc=datetime.now(
            timezone.utc
        ).isoformat(),

        script_version="1.0",

        status=(
            "PASS_WITH_WARNINGS"
            if WARNINGS
            else "PASS"
        ),

        analysis_cutoff=CUTOFF,

        numerical_tolerance=TOLERANCE,

        companies=len(TICKERS),

        sector_etfs=len(SECTOR_MAP),

        sector_mapping=SECTOR_MAP,

        aligned_sector_sessions=len(sector_prices),

        daily_sector_rows=len(daily),

        monthly_sector_rows=len(monthly),

        daily_sector_observations_per_company=250,

        monthly_sector_observations_per_company=60,

        monthly_compounding_checks=compound_checks,

        monthly_log_aggregation_checks=log_checks,

        financial_company_years=len(financial),

        financial_lineage_checks=560,

        available_financial_core_values=545,

        balance_checks_passed=balance_count,

        operating_margin_proxy_rows=int(
            financial[
                "operating_margin_is_proxy"
            ].sum()
        ),

        free_cash_flow_available=int(
            financial["fcf_available"].sum()
        ),

        ratio_coverage=ratio_coverage,

        sector_fundamental_rows=len(snapshot),

        sector_fundamental_metrics=80,

        sector_fundamental_report_date="2026-09-30",

        sector_snapshot_historical_panel_eligible=False,

        preserved_apt_rows=int(
            monthly["apt_available"].sum()
        ),

        csv_readback_checks=len(saved_errors),

        max_csv_roundtrip_error=max(saved_errors),

        numerical_checks=len(NUMERICAL_ERRORS),

        max_absolute_numerical_error=max_error,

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
            "Sector returns calculated from adjusted close.",
            "Monthly returns verified using daily compounding.",
            "Original market and macro observations preserved.",
            "No missing financial values were imputed.",
            "No source files were modified.",
            "Growth rates and financial ratios stored as decimals.",
            "FCF and statement amounts stored in USD.",
            "Sector snapshot percentage fields retain source percentage units.",
            "Sector fundamental values are not copied backward in time.",
            "Financial ratios are not yet merged into the historical panel.",
            "No regression models were estimated at this stage."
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
    # 11. Terminal summary.
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print(
        "FINANCIAL AND SECTOR DATA ENGINEERING SUMMARY"
    )

    print("=" * 75)

    print(
        f"Companies: {len(TICKERS)}/10"
    )

    print(
        f"Sector ETFs: {len(SECTOR_MAP)}/10"
    )

    print(
        f"Verified source files: "
        f"{len(SOURCE_HASHES)}"
    )

    print(
        f"Aligned sector sessions: "
        f"{len(sector_prices)}/1276"
    )

    print(
        f"Daily sector analytical rows: "
        f"{len(daily)}/2500"
    )

    print(
        f"Monthly sector analytical rows: "
        f"{len(monthly)}/600"
    )

    print(
        f"Sector monthly compounding checks: "
        f"{compound_checks}/600"
    )

    print(
        f"Sector monthly log checks: "
        f"{log_checks}/600"
    )

    print("-" * 75)

    print(
        f"Financial company-years: "
        f"{len(financial)}/50"
    )

    print(
        "Financial lineage checks: 560/560"
    )

    print(
        f"Balance sheet checks: "
        f"{balance_count}/50"
    )

    print(
        "Operating margin proxy rows: "
        f"{report['operating_margin_proxy_rows']}"
    )

    print(
        f"FCF available: "
        f"{report['free_cash_flow_available']}/50"
    )

    print(
        f"Sector fundamental rows: "
        f"{len(snapshot)}/10"
    )

    print(
        "Sector fundamental metrics: 80/80"
    )

    print(
        f"Preserved APT observations: "
        f"{report['preserved_apt_rows']}/570"
    )

    print("-" * 75)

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
        f"{max_error:.3e}"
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

    print("\nFinancial ratio coverage:")

    for column, count in ratio_coverage.items():

        print(f"  {column}: {count}/50")

    print("\nGenerated files:")

    for path, frame in datasets:

        print(relative(path))

    print(relative(AUDIT_OUTPUT))

    print("=" * 75)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())