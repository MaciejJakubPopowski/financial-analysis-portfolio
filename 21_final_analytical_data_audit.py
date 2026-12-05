
import csv
import hashlib
import json
import math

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

CUTOFF = "2026-10-31"
TOLERANCE = 1e-12

TICKERS = sorted([
    "AAPL", "JPM", "XOM", "JNJ", "WMT",
    "AMZN", "CAT", "GOOGL", "NEE", "NEM"
])

MONTHS = pd.period_range(
    "2021-11",
    "2026-10",
    freq="M"
).astype(str).tolist()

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

AUDIT_FILES = [
    "financial_statement_extraction_audit.json",
    "market_returns_audit.json",
    "risk_factors_audit.json",
    "macroeconomic_factors_audit.json",
    "financial_sector_data_audit.json",
    "panel_esg_data_audit.json"
]

ACCEPTED_STATUSES = [
    "PASS",
    "PASS_WITH_WARNINGS",
    "PASS_WITH_LIMITATIONS"
]

PRIMARY_FACTORS = [
    "inflation_log",
    "industrial_production_log",
    "term_spread_change",
    "credit_spread_change",
    "wti_log_change"
]

BASE_REGRESSORS = [
    "sp500_excess_ff3",
    "sector_minus_sp500_return"
]

FUNDAMENTAL_REGRESSORS = [
    "financial_log_assets",
    "financial_liabilities_to_assets",
    "financial_net_profit_margin"
]

DEPENDENT_VARIABLE = "stock_excess_ff3"

AUDIT_OUTPUT = (
    RESULTS / "final_analytical_data_audit.json"
)

READINESS_OUTPUT = (
    RESULTS / "model_readiness.csv"
)

VERIFIED_HASHES = dict()
AUDITS = dict()

CHECKS = []
NUMERICAL_ERRORS = []
LIMITATIONS = []
READINESS = []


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


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


def read_records(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


def write_json(path, payload):

    temporary = path.with_suffix(
        ".json.tmp"
    )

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


def passed(label, count=None):

    CHECKS.append(
        dict(
            test=label,
            status="PASS",
            count=count
        )
    )

    print(
        f"PASS | {label}",
        flush=True
    )


def verify_hash(path, expected):

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    key = relative(path)

    if key in VERIFIED_HASHES:

        actual = VERIFIED_HASHES[key]

    else:

        actual = sha256(path)

    require(
        actual == expected,
        f"SHA-256 mismatch: {key}"
    )

    VERIFIED_HASHES[key] = actual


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
        f"{label}: error {error:.6e}"
    )

    NUMERICAL_ERRORS.append(error)

    return error


def verify_unique(frame, keys, label):

    require(
        not frame.duplicated(keys).any(),
        f"{label}: duplicate keys"
    )

    require(
        not frame[keys].isna().any().any(),
        f"{label}: missing keys"
    )


def verify_finite(frame, columns, label):

    require(
        set(columns) <= set(frame.columns),
        f"{label}: required columns missing"
    )

    require(
        np.isfinite(
            frame[columns].to_numpy(dtype=float)
        ).all(),
        f"{label}: incomplete or invalid values"
    )


def verify_frame_values(
    first,
    second,
    keys,
    columns,
    label
):

    verify_unique(first, keys, label)
    verify_unique(second, keys, label)

    a = first.set_index(keys).sort_index()
    b = second.set_index(keys).sort_index()

    require(
        a.index.equals(b.index),
        f"{label}: observation keys differ"
    )

    for column in columns:

        require(
            column in a.columns
            and column in b.columns,
            f"{label}: missing column {column}"
        )

        x = a[column]
        y = b[column]

        if (
            pd.api.types.is_numeric_dtype(x)
            and pd.api.types.is_numeric_dtype(y)
        ):

            verify_numeric(
                x,
                y,
                f"{label}: {column}"
            )

        else:

            require(
                x.fillna("").astype(str).tolist()
                == y.fillna("").astype(str).tolist(),
                f"{label}: text mismatch {column}"
            )


# ============================================================
# 01. VERIFY GLOBAL INVENTORY
# ============================================================

def verify_global_inventory():

    audit_path = (
        RESULTS / "global_data_audit.json"
    )

    inventory_path = (
        RESULTS / "global_data_inventory.csv"
    )

    audit = read_json(audit_path)

    require(
        audit["status"] in ACCEPTED_STATUSES,
        "Global data audit failed"
    )

    require(
        audit["analysis_cutoff"] == CUTOFF,
        "Global audit cutoff mismatch"
    )

    require(
        audit["failed_modules"] == 0,
        "Global audit contains failed modules"
    )

    verify_hash(
        inventory_path,
        audit["inventory_sha256"]
    )

    inventory = read_records(inventory_path)

    require(
        len(inventory) == 201,
        "Expected 201 global inventory files"
    )

    require(
        len(inventory)
        == audit["registered_files"],
        "Inventory count mismatch"
    )

    paths = [
        row["file"]
        for row in inventory
    ]

    require(
        len(set(paths)) == len(paths),
        "Duplicate inventory files"
    )

    for row in inventory:

        verify_hash(
            ROOT / row["file"],
            row["sha256"]
        )

    for module in audit["results"]:

        require(
            module["status"] in ACCEPTED_STATUSES,
            f"Failed global module: {module['test']}"
        )

    require(
        len(audit["results"]) == 8,
        "Global module count mismatch"
    )

    passed(
        "Global inventory integrity: 201/201",
        201
    )

    passed(
        "Global source modules: 8/8",
        8
    )

    return audit


# ============================================================
# 02. VERIFY ORIGINAL ANNUAL REPORTS
# ============================================================

def verify_annual_reports():

    audit_path = (
        RESULTS / "annual_reports_audit.json"
    )

    manifest_path = (
        RAW
        / "financial_statements"
        / "annual_reports"
        / "annual_reports_manifest.json"
    )

    audit = read_json(audit_path)
    manifest = read_json(manifest_path)

    require(
        audit == manifest,
        "Annual reports manifest mismatch"
    )

    require(
        audit["status"] in ACCEPTED_STATUSES,
        "Annual reports audit failed"
    )

    require(
        audit["analysis_cutoff"] == CUTOFF,
        "Annual reports cutoff mismatch"
    )

    reports = audit["reports"]

    require(
        len(reports) == 50,
        "Expected 50 original annual reports"
    )

    report_keys = set()

    html_paths = set()
    evidence_paths = set()

    table_count = 0

    for report in reports:

        key = (
            report["ticker"],
            report["fiscal_period_end"]
        )

        require(
            key not in report_keys,
            f"Duplicate annual report: {key}"
        )

        report_keys.add(key)

        require(
            report["fiscal_period_end"]
            <= report["filing_date"]
            <= CUTOFF,
            f"Invalid filing chronology: {key}"
        )

        html = ROOT / report["file"]

        evidence = ROOT / report["evidence_file"]

        verify_hash(
            html,
            report["sha256"]
        )

        verify_hash(
            evidence,
            report["evidence_sha256"]
        )

        require(
            html.stat().st_size == report["bytes"],
            f"Annual report size mismatch: {key}"
        )

        document = read_json(evidence)

        require(
            document["source_sha256"]
            == report["sha256"],
            f"Evidence source mismatch: {key}"
        )

        require(
            document["accession"]
            == report["accession"],
            f"Evidence accession mismatch: {key}"
        )

        require(
            document["ticker"] == report["ticker"]
            and document["fiscal_period_end"]
            == report["fiscal_period_end"],
            f"Evidence period mismatch: {key}"
        )

        html_paths.add(relative(html))

        evidence_paths.add(relative(evidence))

        table_count += len(
            document["tables"]
        )

    require(
        len(html_paths) == 50
        and len(evidence_paths) == 50,
        "Annual report file count mismatch"
    )

    require(
        table_count == 722,
        "Financial evidence table count mismatch"
    )

    passed(
        "Original annual HTML reports: 50/50",
        50
    )

    passed(
        "Annual financial evidence: 50/50",
        50
    )

    passed(
        "Candidate financial tables: 722/722",
        722
    )


# ============================================================
# 03. VERIFY ALL PREVIOUS ANALYTICAL AUDITS
# ============================================================

def verify_analytical_audits():

    output_paths = set()

    for filename in AUDIT_FILES:

        audit = read_json(
            RESULTS / filename
        )

        require(
            audit["status"] in ACCEPTED_STATUSES,
            f"Previous audit failed: {filename}"
        )

        require(
            audit.get("error_count", 0) == 0,
            f"Previous errors: {filename}"
        )

        require(
            audit["analysis_cutoff"] == CUTOFF,
            f"Previous cutoff mismatch: {filename}"
        )

        require(
            audit.get(
                "max_absolute_numerical_error",
                0.0
            ) <= TOLERANCE,
            f"Previous numerical error: {filename}"
        )

        for key, digest in audit.get(
            "source_sha256",
            dict()
        ).items():

            verify_hash(
                ROOT / key,
                digest
            )

        for key, digest in audit[
            "output_sha256"
        ].items():

            verify_hash(
                ROOT / key,
                digest
            )

            output_paths.add(key)

        AUDITS[filename] = audit

        passed(
            f"Analytical audit: {filename}"
        )

    require(
        len(output_paths) == 22,
        "Expected 22 analytical output files "
        "from scripts 15-20"
    )

    passed(
        "Analytical output hashes: 22/22",
        22
    )

    return sorted(output_paths)


# ============================================================
# 04. VERIFY MARKET PRICES AND RETURNS
# ============================================================

def verify_market_returns():

    prices = read_csv(
        PROCESSED / "market_prices_aligned.csv"
    )

    dates = pd.to_datetime(
        prices.pop("session_date"),
        format="%Y-%m-%d",
        errors="raise"
    )

    prices.index = pd.DatetimeIndex(dates)

    symbols = TICKERS + ["SP500", "SPY"]

    require(
        prices.shape == (1276, 12),
        "Market price matrix mismatch"
    )

    require(
        not prices.index.has_duplicates,
        "Duplicate market dates"
    )

    require(
        prices.index.is_monotonic_increasing,
        "Unordered market dates"
    )

    require(
        prices.index[0]
        == pd.Timestamp("2021-10-01")
        and prices.index[-1]
        == pd.Timestamp("2026-10-30"),
        "Market price calendar mismatch"
    )

    verify_finite(
        prices,
        symbols,
        "Market prices"
    )

    require(
        (prices[symbols] > 0).all().all(),
        "Nonpositive market prices"
    )

    monthly_prices = prices.groupby(
        prices.index.to_period("M"),
        sort=True
    ).tail(1)

    require(
        len(monthly_prices) == 61,
        "Invalid month-end price count"
    )

    daily = read_csv(
        PROCESSED / "market_returns_daily.csv"
    )

    monthly = read_csv(
        PROCESSED / "market_returns_monthly.csv"
    )

    price_checks = 0
    return_checks = 0

    for frame, matrix, expected, label in [
        (daily, prices, 250, "Daily"),
        (monthly, monthly_prices, 60, "Monthly")
    ]:

        require(
            len(frame) == expected * 10,
            f"{label}: incorrect row count"
        )

        require(
            set(frame["ticker"]) == set(TICKERS),
            f"{label}: incorrect company set"
        )

        verify_unique(
            frame,
            ["ticker", "session_date"],
            label
        )

        previous = matrix.shift(1)

        previous_dates = pd.Series(
            matrix.index,
            index=matrix.index
        ).shift(1)

        for ticker, group in frame.groupby(
            "ticker"
        ):

            require(
                len(group) == expected,
                f"{ticker}: {label} coverage mismatch"
            )

            sessions = pd.DatetimeIndex(
                pd.to_datetime(
                    group["session_date"]
                )
            )

            actual_previous = pd.DatetimeIndex(
                pd.to_datetime(
                    group["previous_session_date"]
                )
            )

            expected_previous = pd.DatetimeIndex(
                previous_dates.loc[sessions]
            )

            require(
                actual_previous.equals(
                    expected_previous
                ),
                f"{ticker}: invalid previous session"
            )

            if label == "Monthly":

                require(
                    sessions.to_period("M")
                    .astype(str).tolist() == MONTHS,
                    f"{ticker}: month coverage mismatch"
                )

            for prefix, symbol in [
                ("stock", ticker),
                ("sp500", "SP500"),
                ("spy", "SPY")
            ]:

                current = matrix.loc[
                    sessions,
                    symbol
                ].to_numpy()

                prior = previous.loc[
                    sessions,
                    symbol
                ].to_numpy()

                verify_numeric(
                    group[prefix + "_close"],
                    current,
                    f"{ticker}: {label} current prices"
                )

                verify_numeric(
                    group[prefix + "_previous_close"],
                    prior,
                    f"{ticker}: {label} previous prices"
                )

                simple = (
                    current - prior
                ) / prior

                logarithmic = np.asarray([
                    math.log(c / p)
                    for c, p in zip(
                        current,
                        prior
                    )
                ])

                verify_numeric(
                    group[prefix + "_return"],
                    simple,
                    f"{ticker}: {label} simple returns"
                )

                verify_numeric(
                    group[prefix + "_log_return"],
                    logarithmic,
                    f"{ticker}: {label} log returns"
                )

                price_checks += 2 * len(group)
                return_checks += 2 * len(group)

    require(
        price_checks == 18600
        and return_checks == 18600,
        "Market verification count mismatch"
    )

    passed(
        "Market price checks: 18600/18600",
        price_checks
    )

    passed(
        "Market return checks: 18600/18600",
        return_checks
    )

    return prices, daily, monthly


# ============================================================
# 05. VERIFY FAMA-FRENCH DATA
# ============================================================

def verify_risk_factors(daily, monthly):

    merged_daily = read_csv(
        PROCESSED / "market_factors_daily.csv"
    )

    merged_monthly = read_csv(
        PROCESSED / "market_factors_monthly.csv"
    )

    factor_daily = read_csv(
        PROCESSED / "risk_factors_daily.csv"
    )

    factor_monthly = read_csv(
        PROCESSED / "risk_factors_monthly.csv"
    )

    verify_frame_values(
        daily,
        merged_daily,
        ["ticker", "session_date"],
        list(daily.columns.difference([
            "ticker",
            "session_date"
        ])),
        "Original daily market data"
    )

    verify_frame_values(
        monthly,
        merged_monthly,
        ["ticker", "session_date"],
        list(monthly.columns.difference([
            "ticker",
            "session_date"
        ])),
        "Original monthly market data"
    )

    configurations = [
        (
            merged_daily,
            factor_daily,
            "session_date",
            "ff3",
            ["mkt_rf", "smb", "hml", "rf"],
            228
        ),
        (
            merged_monthly,
            factor_monthly,
            "month",
            "ff3",
            ["mkt_rf", "smb", "hml", "rf"],
            59
        ),
        (
            merged_monthly,
            factor_monthly,
            "month",
            "ff5",
            [
                "mkt_rf", "smb", "hml",
                "rmw", "cma", "rf"
            ],
            59
        )
    ]

    checked = 0

    for (
        frame,
        factors,
        key,
        prefix,
        names,
        expected
    ) in configurations:

        columns = [
            prefix + "_" + name
            for name in names
        ]

        verify_unique(
            factors,
            [key],
            prefix + " factor source"
        )

        require(
            len(factors) == expected,
            f"{prefix}: factor coverage mismatch"
        )

        for ticker, group in frame.groupby(
            "ticker"
        ):

            available = group[
                prefix + "_available"
            ].eq(1)

            require(
                int(available.sum()) == expected,
                f"{ticker}: {prefix} sample mismatch"
            )

            require(
                group[columns]
                .notna().all(axis=1)
                .equals(available),
                f"{ticker}: factor mask mismatch"
            )

            selected = group.loc[
                available
            ]

            verify_frame_values(
                selected,
                factors,
                [key],
                columns,
                f"{ticker}: {prefix} factor consistency"
            )

            for instrument in [
                "stock",
                "sp500",
                "spy"
            ]:

                verify_numeric(
                    group[
                        instrument + "_excess_" + prefix
                    ],
                    group[
                        instrument + "_return"
                    ] - group[prefix + "_rf"],
                    f"{ticker}: {prefix} excess return"
                )

                checked += len(selected)

    require(
        checked == 10380,
        "Excess-return check count mismatch"
    )

    passed(
        "Excess-return checks: 10380/10380",
        checked
    )

    passed(
        "Daily FF3 coverage: 228/250",
        228
    )

    passed(
        "Monthly FF3 and FF5 coverage: 59/60",
        59
    )

    return merged_daily, merged_monthly


# ============================================================
# 06. VERIFY MACROECONOMIC FACTORS AND APT
# ============================================================

def verify_macro_data(monthly_factors):

    history = read_csv(
        PROCESSED / "macro_factors_history.csv"
    )

    macro = read_csv(
        PROCESSED / "macro_factors_monthly.csv"
    )

    apt = read_csv(
        PROCESSED / "market_macro_monthly.csv"
    )

    require(
        len(history) == 131
        and len(macro) == 60
        and len(apt) == 600,
        "Macroeconomic dataset size mismatch"
    )

    verify_unique(
        history,
        ["month"],
        "Macro history"
    )

    verify_unique(
        apt,
        ["ticker", "month"],
        "APT"
    )

    history = history.sort_values(
        "month"
    ).reset_index(drop=True)

    for level, factor in [
        ("cpiaucsl", "inflation_log"),
        ("indpro", "industrial_production_log"),
        ("dcoilwtico", "wti_log_change")
    ]:

        expected = np.log(
            history[level]
            / history[level].shift(1)
        )

        verify_numeric(
            history[factor],
            expected,
            factor
        )

    term = (
        history["gs10"]
        - history["tb3ms"]
    ) / 100.0

    credit = (
        history["baa"]
        - history["aaa"]
    ) / 100.0

    verify_numeric(
        history["term_spread_change"],
        term.diff(),
        "Term spread change"
    )

    verify_numeric(
        history["credit_spread_change"],
        credit.diff(),
        "Credit spread change"
    )

    innovation_columns = [
        column + "_innovation"
        for column in PRIMARY_FACTORS
    ]

    for column in PRIMARY_FACTORS:

        source = history[column]

        independent_expectation = []

        for position in range(len(source)):

            prior = source.iloc[
                :position
            ].dropna().tolist()

            expected = (
                math.fsum(prior) / len(prior)
                if len(prior) >= 36
                else np.nan
            )

            independent_expectation.append(
                expected
            )

        verify_numeric(
            history[column + "_expected"],
            independent_expectation,
            f"{column}: historical expectation"
        )

        verify_numeric(
            history[column + "_innovation"],
            source.to_numpy()
            - np.asarray(
                independent_expectation
            ),
            f"{column}: innovation"
        )

    selected = history.loc[
        history["month"].isin(MONTHS)
    ]

    verify_frame_values(
        selected,
        macro,
        ["month"],
        PRIMARY_FACTORS + innovation_columns,
        "Macro historical alignment"
    )

    verify_frame_values(
        monthly_factors,
        apt,
        ["ticker", "month"],
        [
            "stock_return",
            "ff3_rf",
            "stock_excess_ff3",
            "ff3_mkt_rf"
        ],
        "APT market consistency"
    )

    expected_excluded = [
        "2025-10",
        "2025-11",
        "2026-10"
    ]

    for ticker, group in apt.groupby(
        "ticker"
    ):

        verify_frame_values(
            macro,
            group,
            ["month"],
            PRIMARY_FACTORS + innovation_columns,
            f"{ticker}: macro integration"
        )

        specifications = [
            (
                "apt_available",
                PRIMARY_FACTORS
                + ["stock_excess_ff3"]
            ),
            (
                "apt_innovations_available",
                innovation_columns
                + ["stock_excess_ff3"]
            ),
            (
                "apt_market_augmented_available",
                PRIMARY_FACTORS
                + [
                    "stock_excess_ff3",
                    "ff3_mkt_rf"
                ]
            )
        ]

        for flag, columns in specifications:

            expected = (
                group[columns]
                .notna().all(axis=1)
            )

            actual = group[flag].eq(1)

            require(
                actual.equals(expected),
                f"{ticker}: invalid APT flag"
            )

            require(
                int(actual.sum()) == 57,
                f"{ticker}: APT sample mismatch"
            )

            excluded = sorted(
                group.loc[
                    ~actual,
                    "month"
                ].tolist()
            )

            require(
                excluded == expected_excluded,
                f"{ticker}: incorrect APT exclusions"
            )

            verify_finite(
                group.loc[actual],
                columns,
                f"{ticker}: APT"
            )

    passed(
        "Macroeconomic historical periods: 131/131",
        131
    )

    passed(
        "APT variants: 570 observations each",
        570
    )

    return apt


# ============================================================
# 07. VERIFY SECTOR DATA
# ============================================================

def verify_sector_data(daily_factors, apt):

    prices = read_csv(
        PROCESSED / "sector_prices_aligned.csv"
    )

    dates = pd.to_datetime(
        prices.pop("session_date")
    )

    prices.index = pd.DatetimeIndex(dates)

    require(
        prices.shape == (1276, 10),
        "Sector price matrix mismatch"
    )

    require(
        not prices.index.has_duplicates
        and prices.index.is_monotonic_increasing,
        "Invalid sector calendar"
    )

    require(
        set(prices.columns)
        == set(SECTOR_MAP.values()),
        "Invalid sector ETF set"
    )

    require(
        (prices > 0).all().all(),
        "Invalid adjusted sector prices"
    )

    monthly_prices = prices.groupby(
        prices.index.to_period("M")
    ).tail(1)

    daily = read_csv(
        PROCESSED / "market_sector_daily.csv"
    )

    monthly = read_csv(
        PROCESSED / "market_sector_monthly.csv"
    )

    verify_frame_values(
        daily_factors,
        daily,
        ["ticker", "session_date"],
        [
            "stock_return",
            "sp500_return",
            "ff3_rf",
            "stock_excess_ff3"
        ],
        "Daily sector source consistency"
    )

    verify_frame_values(
        apt,
        monthly,
        ["ticker", "month"],
        [
            "stock_return",
            "ff3_rf",
            "apt_available",
            *PRIMARY_FACTORS
        ],
        "Monthly sector source consistency"
    )

    checked = 0

    for frame, matrix in [
        (daily, prices),
        (monthly, monthly_prices)
    ]:

        previous = matrix.shift(1)

        for ticker, group in frame.groupby(
            "ticker"
        ):

            etf = SECTOR_MAP[ticker]

            require(
                group["sector_etf"].eq(etf).all(),
                f"{ticker}: sector assignment mismatch"
            )

            sessions = pd.DatetimeIndex(
                pd.to_datetime(
                    group["session_date"]
                )
            )

            current = matrix.loc[
                sessions,
                etf
            ].to_numpy()

            prior = previous.loc[
                sessions,
                etf
            ].to_numpy()

            expected = current / prior - 1

            verify_numeric(
                group["sector_adjusted_close"],
                current,
                f"{ticker}: sector close"
            )

            verify_numeric(
                group["sector_previous_adjusted_close"],
                prior,
                f"{ticker}: previous sector close"
            )

            verify_numeric(
                group["sector_return"],
                expected,
                f"{ticker}: sector return"
            )

            verify_numeric(
                group["sector_log_return"],
                np.log(current / prior),
                f"{ticker}: sector log return"
            )

            verify_numeric(
                group["stock_minus_sector_return"],
                group["stock_return"] - expected,
                f"{ticker}: relative sector performance"
            )

            checked += len(group)

    require(
        checked == 3100,
        "Sector observation count mismatch"
    )

    snapshot = read_csv(
        PROCESSED / "company_sector_snapshot.csv"
    )

    metrics = [
        "forward_pe",
        "price_to_book",
        "dividend_yield_pct",
        "eps_growth_3_5y_pct",
        "average_market_cap_usd_m",
        "number_of_holdings",
        "expense_ratio_pct",
        "sec_yield_pct"
    ]

    require(
        len(snapshot) == 10,
        "Sector snapshot count mismatch"
    )

    verify_finite(
        snapshot,
        metrics,
        "Sector valuation metrics"
    )

    require(
        snapshot["report_date"]
        .eq("2026-09-30").all(),
        "Sector snapshot date mismatch"
    )

    require(
        snapshot[
            "historical_panel_eligible"
        ].eq(0).all(),
        "Sector snapshot historical leakage"
    )

    passed(
        "Sector return observations: 3100/3100",
        checked
    )

    passed(
        "Sector valuation metrics: 80/80",
        80
    )

    return daily, monthly


# ============================================================
# 08. VERIFY FINANCIAL DATA AND LINEAGE
# ============================================================

def verify_financial_data():

    annual = read_records(
        PROCESSED / "financial_statements_annual.csv"
    )

    lineage = read_records(
        PROCESSED / "financial_statement_lineage.csv"
    )

    core_metrics = [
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

    lookup = dict()

    for row in lineage:

        key = (
            row["ticker"],
            row["fiscal_period_end"],
            row["metric"]
        )

        require(
            key not in lookup,
            f"Duplicate lineage key: {key}"
        )

        lookup[key] = row

    require(
        len(annual) == 50,
        "Financial annual count mismatch"
    )

    checked = 0
    available = 0
    balance_checks = 0

    for row in annual:

        ticker = row["ticker"]
        period = row["fiscal_period_end"]

        metrics = core_metrics.copy()

        if ticker == "JPM":

            metrics += [
                "net_interest_income",
                "noninterest_income"
            ]

        for metric in metrics:

            evidence = lookup[
                ticker,
                period,
                metric
            ]["value"]

            original = row[metric]

            require(
                (original == "") == (evidence == ""),
                "Financial missing-value mismatch"
            )

            if original != "":

                require(
                    Decimal(original)
                    == Decimal(evidence),
                    f"Financial lineage mismatch: "
                    f"{ticker} {period} {metric}"
                )

                available += 1

            checked += 1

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

        require(
            assets
            - liabilities
            - equity
            - temporary_equity == 0,
            f"Balance mismatch: {ticker} {period}"
        )

        balance_checks += 1

    require(
        checked == 560
        and available == 545
        and balance_checks == 50,
        "Financial verification count mismatch"
    )

    financial = read_csv(
        PROCESSED
        / "company_financial_ratios_annual.csv"
    )

    require(
        len(financial) == 50,
        "Financial ratio dataset mismatch"
    )

    require(
        int(financial["fcf_available"].sum()) == 40,
        "Unexpected FCF coverage"
    )

    verify_numeric(
        financial["free_cash_flow"],
        financial["operating_cash_flow"]
        - financial["capex"],
        "Free cash flow"
    )

    verify_numeric(
        financial["liabilities_to_assets"],
        financial["total_liabilities"]
        / financial["total_assets"],
        "Financial leverage"
    )

    verify_numeric(
        financial["net_profit_margin_parent"],
        financial["net_income"]
        / financial["revenue"],
        "Net profit margin"
    )

    passed(
        "Financial lineage checks: 560/560",
        checked
    )

    passed(
        "Balance sheet checks: 50/50",
        balance_checks
    )

    passed(
        "Available core financial values: 545/560",
        available
    )

    return pd.DataFrame(annual)


# ============================================================
# 09. VERIFY EVENT STUDY DATA
# ============================================================

def verify_event_study(prices):

    path = (
        PROCESSED / "event_study_dataset.csv"
    )

    audit = read_json(
        RESULTS / "event_dataset_audit.json"
    )

    require(
        audit["status"] in ACCEPTED_STATUSES,
        "Event Study source audit failed"
    )

    verify_hash(
        path,
        audit["output_sha256"]
    )

    event = read_csv(path)

    require(
        len(event) == 1410,
        "Event Study row count mismatch"
    )

    require(
        set(event["ticker"]) == set(TICKERS),
        "Event Study company mismatch"
    )

    verify_unique(
        event,
        ["ticker", "relative_day"],
        "Event Study"
    )

    expected_days = (
        list(range(-150, -30))
        + list(range(-10, 11))
    )

    previous = prices.shift(1)

    previous_dates = pd.Series(
        prices.index,
        index=prices.index
    ).shift(1)

    checked_returns = 0
    checked_sessions = 0

    for ticker, group in event.groupby(
        "ticker"
    ):

        group = group.sort_values(
            "relative_day"
        )

        require(
            group["relative_day"].tolist()
            == expected_days,
            f"{ticker}: invalid event window"
        )

        require(
            group["event_trading_date"]
            .nunique() == 1,
            f"{ticker}: inconsistent event date"
        )

        event_date = pd.Timestamp(
            group["event_trading_date"].iloc[0]
        )

        event_position = prices.index.get_loc(
            event_date
        )

        positions = [
            event_position + day
            for day in expected_days
        ]

        require(
            min(positions) > 0
            and max(positions) < len(prices),
            f"{ticker}: event window outside calendar"
        )

        expected_sessions = prices.index[
            positions
        ]

        sessions = pd.DatetimeIndex(
            pd.to_datetime(
                group["session_date"]
            )
        )

        require(
            expected_sessions.equals(sessions),
            f"{ticker}: incorrect relative event days"
        )

        require(
            pd.DatetimeIndex(
                previous_dates.loc[sessions]
            ).equals(
                pd.DatetimeIndex(
                    pd.to_datetime(
                        group["previous_session_date"]
                    )
                )
            ),
            f"{ticker}: event previous session mismatch"
        )

        checked_sessions += len(group)

        for prefix, symbol in [
            ("stock", ticker),
            ("sp500", "SP500"),
            ("spy", "SPY")
        ]:

            current = prices.loc[
                sessions,
                symbol
            ].to_numpy()

            prior = previous.loc[
                sessions,
                symbol
            ].to_numpy()

            verify_numeric(
                group[prefix + "_return"],
                current / prior - 1,
                f"{ticker}: event simple returns"
            )

            verify_numeric(
                group[prefix + "_log_return"],
                np.log(current / prior),
                f"{ticker}: event log returns"
            )

            checked_returns += 2 * len(group)

    require(
        checked_sessions == 1410
        and checked_returns == 8460,
        "Event Study verification count mismatch"
    )

    passed(
        "Event Study session checks: 1410/1410",
        checked_sessions
    )

    passed(
        "Event Study return checks: 8460/8460",
        checked_returns
    )

    passed(
        "Event Study estimation observations: 1200",
        1200
    )

    passed(
        "Event Study extended window observations: 210",
        210
    )


# ============================================================
# 10. VERIFY PANEL DATASETS
# ============================================================

def verify_panel_data(monthly, annual):

    panel = read_csv(
        PROCESSED / "panel_monthly_full.csv"
    )

    base = read_csv(
        PROCESSED / "panel_model_monthly.csv"
    )

    fundamental = read_csv(
        PROCESSED / "panel_fundamental_monthly.csv"
    )

    keys = ["ticker", "month"]

    require(
        len(panel) == 600,
        "Full panel size mismatch"
    )

    require(
        len(base) == 590,
        "Base panel size mismatch"
    )

    require(
        len(fundamental) == 552,
        "Fundamental panel size mismatch"
    )

    for label, frame in [
        ("Full", panel),
        ("Base", base),
        ("Fundamental", fundamental)
    ]:

        verify_unique(
            frame,
            keys,
            label
        )

        require(
            set(frame["ticker"]) == set(TICKERS),
            f"{label}: company coverage mismatch"
        )

        require(
            "esg_risk_score" not in frame.columns,
            f"{label}: historical ESG leakage"
        )

        require(
            "forward_pe" not in frame.columns,
            f"{label}: sector snapshot leakage"
        )

    verify_frame_values(
        monthly,
        panel,
        keys,
        [
            "stock_return",
            "sector_return",
            "ff3_rf",
            "apt_available",
            DEPENDENT_VARIABLE,
            *BASE_REGRESSORS
        ],
        "Panel source consistency"
    )

    base_columns = [
        DEPENDENT_VARIABLE,
        *BASE_REGRESSORS
    ]

    fundamental_columns = (
        base_columns
        + FUNDAMENTAL_REGRESSORS
    )

    base_mask = panel[
        base_columns
    ].notna().all(axis=1)

    fundamental_mask = (
        panel[fundamental_columns]
        .notna().all(axis=1)
        & panel["financial_available"].eq(1)
    )

    require(
        base_mask.equals(
            panel["panel_available"].eq(1)
        ),
        "Invalid base sample flags"
    )

    require(
        fundamental_mask.equals(
            panel[
                "panel_fundamental_available"
            ].eq(1)
        ),
        "Invalid fundamental sample flags"
    )

    verify_frame_values(
        panel.loc[base_mask],
        base,
        keys,
        base_columns,
        "Base sample selection"
    )

    verify_frame_values(
        panel.loc[fundamental_mask],
        fundamental,
        keys,
        fundamental_columns,
        "Fundamental sample selection"
    )

    for ticker, group in panel.groupby(
        "ticker"
    ):

        require(
            sorted(group["month"].tolist())
            == MONTHS,
            f"{ticker}: incomplete full calendar"
        )

    for ticker, group in base.groupby(
        "ticker"
    ):

        require(
            sorted(group["month"].tolist())
            == MONTHS[:-1],
            f"{ticker}: incomplete base calendar"
        )

    expected_coverage = dict(
        AAPL=58,
        AMZN=55,
        CAT=55,
        GOOGL=55,
        JNJ=55,
        JPM=55,
        NEE=55,
        NEM=55,
        WMT=54,
        XOM=55
    )

    actual_coverage = (
        fundamental.groupby("ticker")
        .size().to_dict()
    )

    require(
        actual_coverage == expected_coverage,
        "Fundamental company coverage mismatch"
    )

    # Independently verify historical financial assignment.

    records = annual.to_dict("records")

    historical_checks = 0
    available_checks = 0

    for row in panel.itertuples(index=False):

        eligible = [
            item
            for item in records
            if (
                item["ticker"] == row.ticker
                and item["original_filing_date"]
                < row.previous_session_date
            )
        ]

        if not eligible:

            require(
                row.financial_available == 0,
                "Invalid early financial assignment"
            )

        else:

            latest = max(
                eligible,
                key=lambda item: (
                    item["original_filing_date"],
                    item["fiscal_period_end"]
                )
            )

            require(
                row.financial_available == 1,
                "Eligible financial report not assigned"
            )

            require(
                row.financial_accession
                == latest["original_accession"],
                "Incorrect historical filing selection"
            )

            require(
                row.financial_filing_date
                == latest["original_filing_date"],
                "Incorrect historical filing date"
            )

            require(
                row.financial_period_end
                == latest["fiscal_period_end"],
                "Incorrect financial period"
            )

            for panel_column, source_column in [
                ("financial_total_assets", "total_assets"),
                (
                    "financial_total_liabilities",
                    "total_liabilities"
                ),
                ("financial_revenue", "revenue"),
                ("financial_net_income", "net_income")
            ]:

                actual = Decimal(
                    str(
                        getattr(
                            row,
                            panel_column
                        )
                    )
                )

                expected = Decimal(
                    latest[source_column]
                )

                require(
                    actual == expected,
                    f"Historical financial value mismatch: "
                    f"{row.ticker} {row.month} {source_column}"
                )

            available_checks += 1

        historical_checks += 1

    require(
        historical_checks == 600
        and available_checks == 562,
        "Financial availability mismatch"
    )

    # Check pooled and within-transformed regressors.

    designs = []

    for label, frame, regressors in [
        (
            "Base",
            base,
            BASE_REGRESSORS
        ),
        (
            "Fundamental",
            fundamental,
            BASE_REGRESSORS
            + FUNDAMENTAL_REGRESSORS
        )
    ]:

        verify_finite(
            frame,
            [DEPENDENT_VARIABLE, *regressors],
            label
        )

        x = frame[regressors].to_numpy(
            dtype=float
        )

        pooled = np.column_stack([
            np.ones(len(x)),
            x
        ])

        within = (
            frame[regressors]
            - frame.groupby("ticker")[
                regressors
            ].transform("mean")
        ).to_numpy(dtype=float)

        pooled_rank = int(
            np.linalg.matrix_rank(pooled)
        )

        within_rank = int(
            np.linalg.matrix_rank(within)
        )

        require(
            pooled_rank == pooled.shape[1],
            f"{label}: pooled rank deficiency"
        )

        require(
            within_rank == within.shape[1],
            f"{label}: within rank deficiency"
        )

        designs.append(
            dict(
                specification=label,
                observations=len(frame),
                pooled_rank=pooled_rank,
                within_rank=within_rank
            )
        )

        passed(
            f"{label} pooled rank: "
            f"{pooled_rank}/{pooled.shape[1]}"
        )

        passed(
            f"{label} within rank: "
            f"{within_rank}/{within.shape[1]}"
        )

    passed(
        "Historical financial timing: 600/600",
        historical_checks
    )

    passed(
        "Financial look-ahead violations: 0",
        0
    )

    passed(
        "Full panel: 600/600",
        600
    )

    passed(
        "Base regression panel: 590/590",
        590
    )

    passed(
        "Fundamental regression panel: 552/552",
        552
    )

    return designs


# ============================================================
# 11. VERIFY ESG CROSS-SECTION
# ============================================================

def verify_esg(monthly):

    source = read_csv(
        RAW / "esg/esg_ratings.csv"
    )

    esg = read_csv(
        PROCESSED / "esg_cross_section.csv"
    )

    require(
        len(source) == 10
        and len(esg) == 10,
        "ESG company count mismatch"
    )

    require(
        set(esg["ticker"]) == set(TICKERS),
        "ESG company set mismatch"
    )

    verify_unique(
        esg,
        ["ticker"],
        "ESG cross-section"
    )

    panel_audit = AUDITS[
        "panel_esg_data_audit.json"
    ]

    score_column = panel_audit[
        "esg_score_source_column"
    ]

    source = source.rename(
        columns=dict([
            (score_column, "verified_score")
        ])
    )

    source["ticker"] = (
        source["ticker"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    source = source.sort_values(
        "ticker"
    ).reset_index(drop=True)

    esg = esg.sort_values(
        "ticker"
    ).reset_index(drop=True)

    require(
        source["ticker"].tolist()
        == esg["ticker"].tolist(),
        "ESG source ticker mismatch"
    )

    verify_numeric(
        esg["esg_risk_score"],
        source["verified_score"],
        "Original ESG risk scores"
    )

    require(
        esg["esg_retrospective_only"]
        .eq(1).all(),
        "Incorrect ESG research classification"
    )

    require(
        esg["esg_historical_panel_eligible"]
        .eq(0).all(),
        "Historical ESG leakage"
    )

    require(
        esg["esg_historical_date_verified"]
        .eq(0).all(),
        "Unexpected ESG historical dates"
    )

    checked = 0

    lookup = esg.set_index("ticker")

    for ticker, group in monthly.groupby(
        "ticker"
    ):

        returns = group[
            "stock_return"
        ].to_numpy(dtype=float)

        require(
            len(returns) == 60,
            f"{ticker}: ESG return coverage mismatch"
        )

        expected_mean = (
            math.fsum(returns)
            / len(returns)
        )

        expected_cumulative = math.expm1(
            math.fsum(
                math.log1p(value)
                for value in returns
            )
        )

        expected_geometric = math.expm1(
            math.fsum(
                math.log1p(value)
                for value in returns
            ) / len(returns)
        )

        row = lookup.loc[ticker]

        verify_numeric(
            [row["mean_monthly_return"]],
            [expected_mean],
            f"{ticker}: ESG mean return"
        )

        verify_numeric(
            [row["cumulative_60_month_return"]],
            [expected_cumulative],
            f"{ticker}: ESG cumulative return"
        )

        verify_numeric(
            [row["geometric_monthly_return"]],
            [expected_geometric],
            f"{ticker}: ESG geometric return"
        )

        require(
            int(row["monthly_observations"]) == 60,
            f"{ticker}: invalid ESG observation count"
        )

        checked += len(returns)

    require(
        checked == 600,
        "ESG underlying return count mismatch"
    )

    passed(
        "ESG original scores: 10/10",
        10
    )

    passed(
        "ESG underlying monthly returns: 600/600",
        checked
    )

    passed(
        "ESG statistical sample size: 10",
        10
    )


# ============================================================
# 12. MODEL READINESS REGISTRY
# ============================================================

def build_model_readiness():

    specifications = [
        (
            "DAILY_RETURN_ANALYSIS",
            "market_returns_daily.csv",
            2500, 10, 250,
            "Complete daily return history"
        ),
        (
            "MONTHLY_RETURN_ANALYSIS",
            "market_returns_monthly.csv",
            600, 10, 60,
            "Complete monthly return history"
        ),
        (
            "VAR_DAILY",
            "market_returns_daily.csv",
            2500, 10, 250,
            "Historical and parametric VaR input"
        ),
        (
            "CAPM_DAILY",
            "market_factors_daily.csv",
            2280, 10, 228,
            "FF3 risk-free rate available"
        ),
        (
            "CAPM_MONTHLY",
            "market_factors_monthly.csv",
            590, 10, 59,
            "October 2026 factors unavailable"
        ),
        (
            "FAMA_FRENCH_3",
            "market_factors_monthly.csv",
            590, 10, 59,
            "Monthly FF3 complete cases"
        ),
        (
            "FAMA_FRENCH_5",
            "market_factors_monthly.csv",
            590, 10, 59,
            "Monthly FF5 complete cases"
        ),
        (
            "APT_PRIMARY",
            "market_macro_monthly.csv",
            570, 10, 57,
            "Five macroeconomic factors"
        ),
        (
            "APT_INNOVATIONS",
            "market_macro_monthly.csv",
            570, 10, 57,
            "Historical expectation proxies"
        ),
        (
            "APT_MARKET_AUGMENTED",
            "market_macro_monthly.csv",
            570, 10, 57,
            "Macro factors plus market premium"
        ),
        (
            "POOLED_OLS",
            "panel_model_monthly.csv",
            590, 10, 59,
            "Balanced panel"
        ),
        (
            "FIXED_EFFECTS",
            "panel_model_monthly.csv",
            590, 10, 59,
            "Entity fixed effects"
        ),
        (
            "RANDOM_EFFECTS",
            "panel_model_monthly.csv",
            590, 10, 59,
            "Random-effects assumptions to be tested"
        ),
        (
            "PANEL_FUNDAMENTAL",
            "panel_fundamental_monthly.csv",
            552, 10, None,
            "Unbalanced panel; 54-58 per company"
        ),
        (
            "EVENT_STUDY_ESTIMATION",
            "event_study_dataset.csv",
            1200, 10, 120,
            "Market-model estimation window"
        ),
        (
            "EVENT_STUDY_MAIN",
            "event_study_dataset.csv",
            30, 10, 3,
            "Event window [-1,+1]"
        ),
        (
            "EVENT_STUDY_EXTENDED",
            "event_study_dataset.csv",
            210, 10, 21,
            "Event window [-10,+10]"
        ),
        (
            "ESG_CROSS_SECTION",
            "esg_cross_section.csv",
            10, 10, 1,
            "Retrospective association only"
        ),
        (
            "FINANCIAL_STATEMENTS",
            "company_financial_ratios_annual.csv",
            50, 10, 5,
            "Five fiscal periods per company"
        ),
        (
            "SECTOR_COMPARISON",
            "company_sector_snapshot.csv",
            10, 10, 1,
            "September 2026 valuation snapshot"
        )
    ]

    for (
        name,
        filename,
        observations,
        entities,
        per_entity,
        note
    ) in specifications:

        path = PROCESSED / filename

        require(
            path.is_file(),
            f"Missing model source: {filename}"
        )

        READINESS.append(
            dict(
                analysis=name,
                source_file=relative(path),
                eligible_observations=observations,
                companies=entities,
                observations_per_company=per_entity,
                status="DATA_READY",
                models_estimated=False,
                notes=note
            )
        )

    frame = pd.DataFrame(READINESS)

    temporary = READINESS_OUTPUT.with_suffix(
        ".csv.tmp"
    )

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig"
    )

    saved = read_records(temporary)

    require(
        len(saved) == len(READINESS),
        "Model readiness CSV count mismatch"
    )

    require(
        [row["analysis"] for row in saved]
        == frame["analysis"].tolist(),
        "Model readiness CSV key mismatch"
    )

    require(
        [
            int(row["eligible_observations"])
            for row in saved
        ]
        == frame["eligible_observations"].tolist(),
        "Model readiness observation mismatch"
    )

    temporary.replace(
        READINESS_OUTPUT
    )

    passed(
        f"Analysis readiness entries: "
        f"{len(READINESS)}/{len(specifications)}",
        len(READINESS)
    )


# ============================================================
# 13. CONSOLIDATE METHODOLOGICAL LIMITATIONS
# ============================================================

def collect_limitations():

    LIMITATIONS.extend([
        (
            "FRED SP500 is a price index. "
            "Return adjustment conventions may differ "
            "from Stooq and adjusted ETF prices."
        ),
        (
            "October 2026 Fama-French factors are "
            "unavailable in the frozen source dataset."
        ),
        (
            "October and November 2025 CPI changes "
            "are missing."
        ),
        (
            "FRED macroeconomic data can contain "
            "historical revisions."
        ),
        (
            "Macro innovations are expectation proxies, "
            "not observed economic forecast surprises."
        ),
        (
            "Historical report availability controls "
            "do not make the entire dataset point-in-time."
        ),
        (
            "JPM and NEE comparable CAPEX and FCF "
            "remain unavailable."
        ),
        (
            "JPM industrial operating income "
            "is not applicable."
        ),
        (
            "Fifteen operating income observations "
            "are derived proxies."
        ),
        (
            "Sector valuation data are a single "
            "September 2026 snapshot."
        ),
        (
            "Each selected company represents "
            "a different sector; entity and sector "
            "fixed effects cannot be separated."
        ),
        (
            "Common market factors cannot be identified "
            "alongside unrestricted month fixed effects."
        ),
        (
            "The panel contains only ten companies. "
            "Small-cluster statistical inference "
            "requires caution."
        ),
        (
            "The fundamental panel is unbalanced "
            "because of financial report availability."
        ),
        (
            "ESG scores have no verified historical "
            "rating dates and were collected after "
            "the analytical cutoff."
        ),
        (
            "ESG inference uses ten companies, "
            "not six hundred independent observations."
        ),
        (
            "XOM ESG rating uses an alternative "
            "distribution platform."
        ),
        (
            "ESG associations are retrospective "
            "and do not establish causality."
        ),
        (
            "Event Study event windows overlap. "
            "Cross-sectional dependence requires caution."
        ),
        (
            "GOOGL and NEE event publication times "
            "have previously documented limitations."
        ),
        (
            "A VaR sample of 250 daily returns has "
            "limited information about extreme tails."
        ),
        (
            "Data integrity and numerical agreement "
            "do not establish statistical model validity."
        )
    ])


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 75, flush=True)
    print("FINANCIAL ANALYSIS PROJECT", flush=True)
    print("FINAL ANALYTICAL DATA AUDIT", flush=True)
    print("=" * 75, flush=True)

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n01 | VERIFY GLOBAL INVENTORY")

    global_audit = verify_global_inventory()

    print("\n02 | VERIFY ANNUAL REPORTS")

    verify_annual_reports()

    print("\n03 | VERIFY ANALYTICAL AUDITS")

    analytical_outputs = (
        verify_analytical_audits()
    )

    print("\n04 | VERIFY MARKET RETURNS")

    prices, daily, monthly = (
        verify_market_returns()
    )

    print("\n05 | VERIFY RISK FACTORS")

    daily_factors, monthly_factors = (
        verify_risk_factors(
            daily,
            monthly
        )
    )

    print("\n06 | VERIFY MACROECONOMIC FACTORS")

    apt = verify_macro_data(
        monthly_factors
    )

    print("\n07 | VERIFY SECTOR DATA")

    sector_daily, sector_monthly = (
        verify_sector_data(
            daily_factors,
            apt
        )
    )

    print("\n08 | VERIFY FINANCIAL DATA")

    annual = verify_financial_data()

    print("\n09 | VERIFY EVENT STUDY")

    verify_event_study(prices)

    print("\n10 | VERIFY PANEL DATA")

    designs = verify_panel_data(
        sector_monthly,
        annual
    )

    print("\n11 | VERIFY ESG")

    verify_esg(monthly)

    print("\n12 | MODEL READINESS REGISTRY")

    build_model_readiness()

    collect_limitations()

    maximum_error = max(
        NUMERICAL_ERRORS,
        default=0.0
    )

    require(
        maximum_error <= TOLERANCE,
        "Final numerical tolerance exceeded"
    )

    previous_statuses = dict(
        (
            filename,
            audit["status"]
        )
        for filename, audit in AUDITS.items()
    )

    report = dict(
        created_utc=datetime.now(
            timezone.utc
        ).isoformat(),

        script_version="1.0",

        status="PASS_WITH_LIMITATIONS",

        analysis_cutoff=CUTOFF,

        numerical_tolerance=TOLERANCE,

        global_inventory_files=201,

        global_modules=8,

        original_annual_reports=50,

        annual_evidence_files=50,

        annual_candidate_tables=722,

        verified_analytical_audits=len(AUDITS),

        verified_analytical_outputs=len(
            analytical_outputs
        ),

        analytical_output_files=analytical_outputs,

        unique_verified_files=len(
            VERIFIED_HASHES
        ),

        companies=len(TICKERS),

        daily_returns=2500,

        monthly_returns=600,

        daily_ff3_available=2280,

        monthly_ff3_available=590,

        monthly_ff5_available=590,

        apt_available=570,

        sector_return_observations=3100,

        sector_fundamental_metrics=80,

        financial_company_years=50,

        financial_lineage_checks=560,

        available_financial_values=545,

        balance_checks=50,

        full_panel_rows=600,

        base_panel_rows=590,

        fundamental_panel_rows=552,

        financial_information_available=562,

        financial_timing_checks=600,

        financial_lookahead_violations=0,

        panel_designs=designs,

        event_estimation_rows=1200,

        event_extended_rows=210,

        event_return_checks=8460,

        esg_companies=10,

        esg_underlying_returns=600,

        esg_historical_dates_verified=0,

        esg_retrospective_only=True,

        readiness_entries=len(READINESS),

        models_estimated=False,

        data_engineering_completed=True,

        ready_for_model_estimation=True,

        successful_quality_checks=len(CHECKS),

        numerical_checks=len(NUMERICAL_ERRORS),

        max_absolute_numerical_error=maximum_error,

        error_count=0,

        limitation_count=len(LIMITATIONS),

        limitations=LIMITATIONS,

        previous_audit_statuses=previous_statuses,

        quality_checks=CHECKS,

        verified_file_sha256=VERIFIED_HASHES,

        output_sha256=dict([
            (
                relative(READINESS_OUTPUT),
                sha256(READINESS_OUTPUT)
            )
        ]),

        software=dict(
            pandas=pd.__version__,
            numpy=np.__version__
        )
    )

    write_json(
        AUDIT_OUTPUT,
        report
    )

    print("\n" + "=" * 75)
    print("FINAL ANALYTICAL DATA AUDIT SUMMARY")
    print("=" * 75)

    print("Companies: 10/10")
    print("Global source modules: 8/8")
    print("Global inventory files: 201/201")
    print("Original annual reports: 50/50")
    print("Annual evidence files: 50/50")
    print("Analytical audits: 6/6")
    print("Analytical output files: 22/22")

    print(
        f"Unique verified files: "
        f"{len(VERIFIED_HASHES)}"
    )

    print("-" * 75)

    print("Daily market observations: 2500/2500")
    print("Monthly market observations: 600/600")
    print("Daily FF3 observations: 2280/2500")
    print("Monthly FF3 observations: 590/600")
    print("Monthly FF5 observations: 590/600")
    print("APT observations: 570/600")
    print("Sector observations: 3100/3100")

    print("-" * 75)

    print("Financial company-years: 50/50")
    print("Financial lineage: 560/560")
    print("Available financial values: 545/560")
    print("Balance sheet checks: 50/50")
    print("Full monthly panel: 600/600")
    print("Base regression panel: 590/590")
    print("Fundamental regression panel: 552/552")
    print("Financial timing checks: 600/600")
    print("Financial look-ahead violations: 0")

    print("-" * 75)

    print("Event Study observations: 1410/1410")
    print("Event Study return checks: 8460/8460")
    print("ESG companies: 10/10")
    print("ESG underlying returns: 600/600")
    print("ESG statistical sample size: 10")

    print("-" * 75)

    print(
        f"Analysis readiness entries: "
        f"{len(READINESS)}/20"
    )

    print(
        f"Successful quality checks: "
        f"{len(CHECKS)}"
    )

    print(
        f"Numerical checks: "
        f"{len(NUMERICAL_ERRORS)}"
    )

    print(
        f"Maximum numerical error: "
        f"{maximum_error:.3e}"
    )

    print(
        f"Accepted tolerance: {TOLERANCE:.1e}"
    )

    print("Errors: 0")

    print(
        f"Consolidated limitations: "
        f"{len(LIMITATIONS)}"
    )

    print("Models estimated: NO")

    print("Data engineering completed: YES")

    print("Ready for model estimation: YES")

    print(
        f"Audit status: {report['status']}"
    )

    print("\nGenerated files:")

    print(relative(READINESS_OUTPUT))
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

            ready_for_model_estimation=False,

            error_count=1,

            error_type=type(error).__name__,

            error_message=str(error),

            completed_checks=CHECKS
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
            f"\nAUDIT FAILED: {error}",
            flush=True
        )

        raise
