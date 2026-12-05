import csv
import hashlib
import json
import math
import re
import runpy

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

CUTOFF = "2026-10-31"
TOLERANCE = 1e-12

TICKERS = [
    "AAPL", "JPM", "XOM", "JNJ", "WMT",
    "AMZN", "CAT", "GOOGL", "NEE", "NEM"
]

MONTHS = pd.period_range(
    "2021-11",
    "2026-10",
    freq="M"
).astype(str).tolist()

GLOBAL_AUDIT = RESULTS / "global_data_audit.json"
INVENTORY = RESULTS / "global_data_inventory.csv"

SECTOR_AUDIT = (
    RESULTS / "financial_sector_data_audit.json"
)

FINANCIAL_AUDIT = (
    RESULTS / "financial_statement_extraction_audit.json"
)

MARKET_INPUT = (
    PROCESSED / "market_sector_monthly.csv"
)

FINANCIAL_INPUT = (
    PROCESSED / "company_financial_ratios_annual.csv"
)

STATEMENTS_INPUT = (
    PROCESSED / "financial_statements_annual.csv"
)

ESG_INPUT = RAW / "esg/esg_ratings.csv"

PANEL_OUTPUT = (
    PROCESSED / "panel_monthly_full.csv"
)

MODEL_OUTPUT = (
    PROCESSED / "panel_model_monthly.csv"
)

FUNDAMENTAL_OUTPUT = (
    PROCESSED / "panel_fundamental_monthly.csv"
)

ESG_OUTPUT = (
    PROCESSED / "esg_cross_section.csv"
)

AUDIT_OUTPUT = (
    RESULTS / "panel_esg_data_audit.json"
)

DEPENDENT_VARIABLE = "stock_excess_ff3"

BASE_REGRESSORS = [
    "sp500_excess_ff3",
    "sector_minus_sp500_return"
]

FUNDAMENTAL_REGRESSORS = [
    "financial_log_assets",
    "financial_liabilities_to_assets",
    "financial_net_profit_margin"
]

SOURCE_HASHES = dict()

NUMERICAL_ERRORS = []

WARNINGS = []


# ============================================================
# REUSE VERIFIED CSV VALIDATION FROM SCRIPT 19
# ============================================================

previous = runpy.run_path(
    str(
        ROOT
        / "scripts/19_prepare_financial_sector_data.py"
    )
)

save_verified_csv = previous["save_verified_csv"]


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
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def read_csv(path):

    return pd.read_csv(
        path,
        encoding="utf-8-sig"
    )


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


def write_json(path, payload):

    temporary = path.with_suffix(
        ".json.tmp"
    )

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
        f"{label}: numerical tolerance exceeded"
    )

    NUMERICAL_ERRORS.append(error)

    return error


def normalize_column(value):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


# ============================================================
# VERIFY PREVIOUS AUDITS AND SOURCE FILES
# ============================================================

def verify_sources():

    global_audit = read_json(GLOBAL_AUDIT)

    sector_audit = read_json(SECTOR_AUDIT)

    financial_audit = read_json(
        FINANCIAL_AUDIT
    )

    accepted = (
        "PASS",
        "PASS_WITH_WARNINGS",
        "PASS_WITH_LIMITATIONS"
    )

    for label, audit in [
        ("Global", global_audit),
        ("Financial sector", sector_audit),
        ("Financial statements", financial_audit)
    ]:

        require(
            audit["status"] in accepted,
            f"{label}: previous audit failed"
        )

        require(
            audit.get("error_count", 0) == 0,
            f"{label}: previous errors"
        )

        require(
            audit["analysis_cutoff"] == CUTOFF,
            f"{label}: cutoff mismatch"
        )

        if "max_absolute_numerical_error" in audit:

            require(
                audit["max_absolute_numerical_error"]
                <= TOLERANCE,
                f"{label}: numerical tolerance exceeded"
            )

    require(
        global_audit["failed_modules"] == 0,
        "Global audit contains failed modules"
    )

    require(
        sector_audit["monthly_sector_rows"] == 600,
        "Monthly sector coverage mismatch"
    )

    require(
        sector_audit["financial_company_years"] == 50,
        "Financial company-year coverage mismatch"
    )

    require(
        sector_audit["preserved_apt_rows"] == 570,
        "APT coverage mismatch"
    )

    require(
        financial_audit["balance_checks_passed"] == 50,
        "Financial balance checks incomplete"
    )

    verify_hash(
        INVENTORY,
        global_audit["inventory_sha256"]
    )

    with INVENTORY.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(
            csv.DictReader(file)
        )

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

    for path in [
        MARKET_INPUT,
        FINANCIAL_INPUT
    ]:

        verify_hash(
            path,
            sector_audit["output_sha256"][
                relative(path)
            ]
        )

    verify_hash(
        STATEMENTS_INPUT,
        financial_audit["output_sha256"][
            relative(STATEMENTS_INPUT)
        ]
    )

    require(
        relative(ESG_INPUT) in inventory,
        "ESG source missing from global inventory"
    )

    verify_hash(
        ESG_INPUT,
        inventory[relative(ESG_INPUT)]
    )

    esg_modules = [
        item
        for item in global_audit["results"]
        if item["test"].startswith("06 | ESG")
    ]

    require(
        len(esg_modules) == 1,
        "Cannot identify previous ESG audit"
    )

    esg_module = esg_modules[0]

    require(
        esg_module["status"] in accepted,
        "Previous ESG audit failed"
    )

    esg_details = esg_module["details"]

    require(
        esg_details["ratings"] == 10,
        "Incorrect ESG coverage"
    )

    require(
        esg_details["provider"] == "Sustainalytics",
        "Unexpected ESG provider"
    )

    require(
        esg_details["historical_rating_dates"] == 0,
        "Historical ESG metadata changed"
    )

    print("Previous audits: PASS")
    print("Source SHA-256 checks: PASS")

    return esg_details


# ============================================================
# LOAD AND VALIDATE MONTHLY MARKET PANEL
# ============================================================

def load_market_panel():

    frame = read_csv(MARKET_INPUT)

    required = [
        "ticker",
        "month",
        "session_date",
        "previous_session_date",
        "stock_return",
        "stock_log_return",
        "sp500_return",
        "spy_return",
        "sector_return",
        "sector_etf",
        "ff3_available",
        "ff3_rf",
        "apt_available",
        DEPENDENT_VARIABLE,
        *BASE_REGRESSORS
    ]

    require(
        set(required) <= set(frame.columns),
        "Missing panel input columns"
    )

    require(
        len(frame) == 600,
        "Expected 600 monthly observations"
    )

    require(
        set(frame["ticker"]) == set(TICKERS),
        "Incorrect company set"
    )

    require(
        not frame.duplicated(
            ["ticker", "month"]
        ).any(),
        "Duplicate company-month observations"
    )

    frame = frame.sort_values(
        ["ticker", "month"]
    ).reset_index(drop=True)

    for ticker, group in frame.groupby("ticker"):

        require(
            group["month"].tolist() == MONTHS,
            f"{ticker}: monthly calendar mismatch"
        )

        require(
            int(group["ff3_available"].sum()) == 59,
            f"{ticker}: FF3 coverage mismatch"
        )

        require(
            int(group["apt_available"].sum()) == 57,
            f"{ticker}: APT coverage mismatch"
        )

    dates = pd.to_datetime(
        frame["session_date"],
        format="%Y-%m-%d",
        errors="raise"
    )

    previous_dates = pd.to_datetime(
        frame["previous_session_date"],
        format="%Y-%m-%d",
        errors="raise"
    )

    require(
        (previous_dates < dates).all(),
        "Invalid previous trading dates"
    )

    require(
        dates.max() <= pd.Timestamp(CUTOFF),
        "Market cutoff exceeded"
    )

    require(
        (
            dates.dt.strftime("%Y-%m")
            == frame["month"]
        ).all(),
        "Market month/date mismatch"
    )

    required_returns = [
        "stock_return",
        "stock_log_return",
        "sp500_return",
        "spy_return",
        "sector_return"
    ]

    require(
        np.isfinite(
            frame[required_returns]
            .to_numpy(dtype=float)
        ).all(),
        "Invalid original return values"
    )

    require(
        (frame["stock_return"] > -1).all(),
        "Invalid stock return"
    )

    verify_numeric(
        frame["stock_log_return"],
        np.log1p(frame["stock_return"]),
        "Stock simple/log consistency"
    )

    verify_numeric(
        frame["stock_excess_ff3"],
        frame["stock_return"] - frame["ff3_rf"],
        "Panel dependent variable"
    )

    verify_numeric(
        frame["sp500_excess_ff3"],
        frame["sp500_return"] - frame["ff3_rf"],
        "Panel market factor"
    )

    verify_numeric(
        frame["sector_minus_sp500_return"],
        frame["sector_return"] - frame["sp500_return"],
        "Panel sector factor"
    )

    print("Full market panel: 600/600")

    return frame


# ============================================================
# VERIFY ANNUAL FUNDAMENTAL SOURCE VALUES
# ============================================================

def load_financial_data():

    financial = read_csv(FINANCIAL_INPUT)

    statements = read_csv(STATEMENTS_INPUT)

    keys = [
        "ticker",
        "fiscal_period_end"
    ]

    columns = [
        "original_filing_date",
        "original_accession",
        "total_assets",
        "total_liabilities",
        "revenue",
        "net_income"
    ]

    for label, frame in [
        ("Financial ratios", financial),
        ("Financial statements", statements)
    ]:

        require(
            len(frame) == 50,
            f"{label}: expected 50 annual periods"
        )

        require(
            set(frame["ticker"]) == set(TICKERS),
            f"{label}: incorrect company set"
        )

        require(
            not frame.duplicated(keys).any(),
            f"{label}: duplicate annual keys"
        )

        require(
            set(keys + columns) <= set(frame.columns),
            f"{label}: missing source columns"
        )

    financial = financial.sort_values(
        keys
    ).reset_index(drop=True)

    statements = statements.sort_values(
        keys
    ).reset_index(drop=True)

    for column in keys + [
        "original_filing_date",
        "original_accession"
    ]:

        require(
            financial[column].astype(str).tolist()
            == statements[column].astype(str).tolist(),
            f"Financial metadata mismatch: {column}"
        )

    numeric_columns = [
        "total_assets",
        "total_liabilities",
        "revenue",
        "net_income"
    ]

    for column in numeric_columns:

        verify_numeric(
            financial[column],
            statements[column],
            f"Original financial value: {column}"
        )

    require(
        np.isfinite(
            financial[numeric_columns]
            .to_numpy(dtype=float)
        ).all(),
        "Invalid fundamental source values"
    )

    require(
        (financial["total_assets"] > 0).all()
        and (financial["revenue"] > 0).all(),
        "Invalid financial denominators"
    )

    verify_numeric(
        financial["liabilities_to_assets"],
        financial["total_liabilities"]
        / financial["total_assets"],
        "Liabilities-to-assets verification"
    )

    verify_numeric(
        financial["net_profit_margin_parent"],
        financial["net_income"]
        / financial["revenue"],
        "Net profit margin verification"
    )

    financial["filing_date_parsed"] = pd.to_datetime(
        financial["original_filing_date"],
        format="%Y-%m-%d",
        errors="raise"
    )

    financial["period_end_parsed"] = pd.to_datetime(
        financial["fiscal_period_end"],
        format="%Y-%m-%d",
        errors="raise"
    )

    require(
        (
            financial["period_end_parsed"]
            <= financial["filing_date_parsed"]
        ).all(),
        "Report filed before fiscal period end"
    )

    require(
        financial["filing_date_parsed"].max()
        <= pd.Timestamp(CUTOFF),
        "Financial filing cutoff exceeded"
    )

    for ticker, group in financial.groupby("ticker"):

        require(
            len(group) == 5,
            f"{ticker}: expected five annual periods"
        )

        require(
            group["filing_date_parsed"]
            .is_monotonic_increasing,
            f"{ticker}: inconsistent filing chronology"
        )

    print("Financial source verification: 50/50")

    return financial


# ============================================================
# ALIGN FINANCIAL INFORMATION WITHOUT LOOK-AHEAD
#
# A filing is eligible only when filed strictly
# before the previous trading session.
#
# Only original financial statement amounts are used.
# ============================================================

def attach_financial_information(market, financial):

    company_reports = dict(
        (ticker, group.copy())
        for ticker, group
        in financial.groupby("ticker")
    )

    records = []

    for row in market.itertuples(index=False):

        ticker = row.ticker

        information_cutoff = pd.Timestamp(
            row.previous_session_date
        )

        eligible = company_reports[ticker].loc[
            company_reports[ticker][
                "filing_date_parsed"
            ] < information_cutoff
        ]

        if eligible.empty:

            record = dict(
                financial_period_end=np.nan,
                financial_filing_date=np.nan,
                financial_accession=np.nan,
                financial_age_days=np.nan,
                financial_total_assets=np.nan,
                financial_total_liabilities=np.nan,
                financial_revenue=np.nan,
                financial_net_income=np.nan,
                financial_log_assets=np.nan,
                financial_liabilities_to_assets=np.nan,
                financial_net_profit_margin=np.nan,
                financial_available=0
            )

        else:

            selected = eligible.sort_values(
                [
                    "filing_date_parsed",
                    "period_end_parsed"
                ]
            ).iloc[-1]

            assets = float(
                selected["total_assets"]
            )

            liabilities = float(
                selected["total_liabilities"]
            )

            revenue = float(
                selected["revenue"]
            )

            income = float(
                selected["net_income"]
            )

            age_days = (
                information_cutoff
                - selected["filing_date_parsed"]
            ).days

            require(
                age_days > 0,
                "Future or same-day filing used"
            )

            record = dict(
                financial_period_end=(
                    selected["fiscal_period_end"]
                ),

                financial_filing_date=(
                    selected["original_filing_date"]
                ),

                financial_accession=(
                    selected["original_accession"]
                ),

                financial_age_days=age_days,

                financial_total_assets=assets,

                financial_total_liabilities=liabilities,

                financial_revenue=revenue,

                financial_net_income=income,

                financial_log_assets=math.log(
                    assets
                ),

                financial_liabilities_to_assets=(
                    liabilities / assets
                ),

                financial_net_profit_margin=(
                    income / revenue
                ),

                financial_available=1
            )

        records.append(record)

    attached = pd.DataFrame(records)

    require(
        len(attached) == len(market),
        "Financial alignment changed row count"
    )

    result = pd.concat(
        [
            market.reset_index(drop=True),
            attached.reset_index(drop=True)
        ],
        axis=1
    )

    available = result["financial_available"] == 1

    require(
        available.any(),
        "No eligible historical financial information"
    )

    known = result.loc[available]

    filing_dates = pd.to_datetime(
        known["financial_filing_date"]
    )

    previous_dates = pd.to_datetime(
        known["previous_session_date"]
    )

    require(
        (filing_dates < previous_dates).all(),
        "Financial look-ahead detected"
    )

    # Independent row-by-row selection verification.

    timing_checks = 0

    for row in result.itertuples(index=False):

        cutoff = pd.Timestamp(
            row.previous_session_date
        )

        candidates = [
            report
            for report in company_reports[
                row.ticker
            ].to_dict("records")
            if report["filing_date_parsed"] < cutoff
        ]

        if not candidates:

            require(
                row.financial_available == 0,
                "Unexpected financial assignment"
            )

        else:

            best = max(
                candidates,
                key=lambda item: (
                    item["filing_date_parsed"],
                    item["period_end_parsed"]
                )
            )

            require(
                row.financial_available == 1
                and row.financial_accession
                == best["original_accession"],
                "Incorrect historical filing selection"
            )

        timing_checks += 1

    verify_numeric(
        known["financial_log_assets"],
        np.log(
            known["financial_total_assets"]
        ),
        "Historical log assets"
    )

    verify_numeric(
        known["financial_liabilities_to_assets"],
        known["financial_total_liabilities"]
        / known["financial_total_assets"],
        "Historical leverage"
    )

    verify_numeric(
        known["financial_net_profit_margin"],
        known["financial_net_income"]
        / known["financial_revenue"],
        "Historical profitability"
    )

    require(
        result[market.columns].equals(market),
        "Original market observations changed"
    )

    print(
        f"Financial information available: "
        f"{int(available.sum())}/600"
    )

    print(
        f"Financial timing checks: "
        f"{timing_checks}/600"
    )

    return result, timing_checks


# ============================================================
# PREPARE PANEL MODEL SAMPLES
# ============================================================

def prepare_panel_samples(panel):

    primary_columns = [
        DEPENDENT_VARIABLE,
        *BASE_REGRESSORS
    ]

    fundamental_columns = [
        *primary_columns,
        *FUNDAMENTAL_REGRESSORS
    ]

    basic = (
        panel[primary_columns]
        .notna()
        .all(axis=1)
    )

    fundamental = (
        panel[fundamental_columns]
        .notna()
        .all(axis=1)
        & (panel["financial_available"] == 1)
    )

    require(
        basic.equals(
            panel["ff3_available"] == 1
        ),
        "Base model availability mismatch"
    )

    panel["panel_available"] = (
        basic.astype(int)
    )

    panel["panel_fundamental_available"] = (
        fundamental.astype(int)
    )

    model = panel.loc[basic].copy()

    extended = panel.loc[fundamental].copy()

    require(
        len(model) == 590,
        "Expected 590 base panel observations"
    )

    require(
        model["month"].nunique() == 59,
        "Expected 59 base panel months"
    )

    require(
        int(panel["apt_available"].sum()) == 570,
        "APT coverage changed"
    )

    require(
        len(extended) > 0,
        "Empty fundamental panel"
    )

    require(
        set(extended["ticker"]) == set(TICKERS),
        "Fundamental panel excludes a company"
    )

    for ticker, group in model.groupby("ticker"):

        require(
            len(group) == 59,
            f"{ticker}: base panel is unbalanced"
        )

    for frame, columns in [
        (model, primary_columns),
        (extended, fundamental_columns)
    ]:

        require(
            np.isfinite(
                frame[columns]
                .to_numpy(dtype=float)
            ).all(),
            "Invalid model regression values"
        )

    require(
        not model.duplicated(
            ["ticker", "month"]
        ).any(),
        "Duplicate base panel keys"
    )

    require(
        not extended.duplicated(
            ["ticker", "month"]
        ).any(),
        "Duplicate fundamental panel keys"
    )

    return (
        panel,
        model.reset_index(drop=True),
        extended.reset_index(drop=True)
    )


# ============================================================
# DESIGN MATRIX IDENTIFICATION CHECK
#
# Checks pooled and entity-demeaned regressors.
# No regression is estimated here.
# ============================================================

def check_design_matrix(frame, regressors, label):

    x = frame[regressors].to_numpy(dtype=float)

    pooled = np.column_stack(
        [
            np.ones(len(x)),
            x
        ]
    )

    means = frame.groupby("ticker")[
        regressors
    ].transform("mean")

    within = (
        frame[regressors] - means
    ).to_numpy(dtype=float)

    pooled_rank = int(
        np.linalg.matrix_rank(pooled)
    )

    within_rank = int(
        np.linalg.matrix_rank(within)
    )

    pooled_full_rank = (
        pooled_rank == pooled.shape[1]
    )

    within_full_rank = (
        within_rank == within.shape[1]
    )

    if not pooled_full_rank:

        warn(
            f"{label}: pooled design matrix "
            "is rank deficient"
        )

    if not within_full_rank:

        warn(
            f"{label}: fixed-effects design "
            "matrix is rank deficient"
        )

    counts = frame.groupby("ticker").size()

    return dict(
        observations=len(frame),

        entities=int(
            frame["ticker"].nunique()
        ),

        unique_months=int(
            frame["month"].nunique()
        ),

        minimum_observations_per_entity=int(
            counts.min()
        ),

        maximum_observations_per_entity=int(
            counts.max()
        ),

        balanced=bool(
            counts.nunique() == 1
            and len(frame)
            == frame["ticker"].nunique()
            * frame["month"].nunique()
        ),

        pooled_rank=pooled_rank,

        pooled_columns=pooled.shape[1],

        pooled_full_rank=pooled_full_rank,

        within_rank=within_rank,

        within_columns=within.shape[1],

        within_full_rank=within_full_rank
    )


# ============================================================
# IDENTIFY ESG SCORE COLUMN
#
# Do not assume one rigid source column name.
# Reject ambiguous definitions.
# ============================================================

def identify_esg_score_column(frame):

    preferred = [
        "esgriskscore",
        "total_esg_risk_score",
        "esg_risk_rating_score",
        "esg_risk_rating",
        "esg_score",
        "total_esg_risk",
        "total_esg_risk_rating",
        "total_risk_score",
        "esg_total_risk_score",
        "esg_total_score",
        "sustainalytics_esg_risk_score",
        "sustainalytics_risk_score",
        "risk_score"
    ]

    aliases = set(
        normalize_column(name)
        for name in preferred
    )

    matches = [
        column
        for column in frame.columns
        if normalize_column(column) in aliases
    ]

    numeric_matches = []

    for column in matches:

        values = pd.to_numeric(
            frame[column],
            errors="coerce"
        )

        if values.notna().all():

            numeric_matches.append(column)

    if not numeric_matches:

        for column in frame.columns:

            name = normalize_column(column)

            excluded = any(
                word in name
                for word in [
                    "category",
                    "rank",
                    "percentile",
                    "controvers",
                    "environment",
                    "social",
                    "governance",
                    "exposure",
                    "management",
                    "breakdown",
                    "industry",
                    "peer",
                    "date",
                    "source"
                ]
            )

            if (
                "esg" in name
                and (
                    "risk" in name
                    or "score" in name
                )
                and not excluded
            ):

                values = pd.to_numeric(
                    frame[column],
                    errors="coerce"
                )

                if values.notna().all():

                    numeric_matches.append(
                        column
                    )

    require(
        bool(numeric_matches),
        "Cannot identify numeric ESG risk score. "
        f"Source columns: {frame.columns.tolist()}"
    )

    selected = numeric_matches[0]

    selected_values = pd.to_numeric(
        frame[selected],
        errors="raise"
    )

    for column in numeric_matches[1:]:

        other = pd.to_numeric(
            frame[column],
            errors="raise"
        )

        require(
            np.array_equal(
                selected_values.to_numpy(),
                other.to_numpy()
            ),
            "Ambiguous ESG score columns: "
            f"{numeric_matches}"
        )

    print(
        f"ESG risk score column: {selected}"
    )

    return selected


# ============================================================
# LOAD AND VALIDATE ESG RATINGS
# ============================================================

def load_esg_ratings(esg_details):

    source = read_csv(ESG_INPUT)

    require(
        len(source) == 10,
        "Expected ten ESG ratings"
    )

    ticker_columns = [
        column
        for column in source.columns
        if normalize_column(column)
        in ("ticker", "symbol")
    ]

    require(
        len(ticker_columns) == 1,
        "Cannot uniquely identify ESG ticker"
    )

    ticker_column = ticker_columns[0]

    source[ticker_column] = (
        source[ticker_column]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    require(
        set(source[ticker_column]) == set(TICKERS),
        "Incorrect ESG company set"
    )

    require(
        not source[ticker_column].duplicated().any(),
        "Duplicate ESG ratings"
    )

    score_column = identify_esg_score_column(
        source
    )

    scores = pd.to_numeric(
        source[score_column],
        errors="raise"
    )

    require(
        np.isfinite(
            scores.to_numpy(dtype=float)
        ).all(),
        "Invalid ESG risk score"
    )

    require(
        (scores >= 0).all(),
        "Negative ESG risk score"
    )

    require(
        scores.nunique() > 1,
        "No variation in ESG scores"
    )

    provider_columns = [
        column
        for column in source.columns
        if normalize_column(column)
        in (
            "provider",
            "ratingprovider",
            "esgprovider",
            "esgratingprovider",
            "ratingagency"
        )
    ]

    for column in provider_columns:

        require(
            source[column]
            .astype(str)
            .str.contains(
                "sustainalytics",
                case=False,
                regex=False
            )
            .all(),
            f"Unexpected ESG provider: {column}"
        )

    ratings = pd.DataFrame(
        dict(
            ticker=source[ticker_column],

            esg_risk_score=scores,

            esg_provider=esg_details[
                "provider"
            ]
        )
    )

    # Preserve all original ESG source fields
    # without using them as historical observations.

    original_metadata = source.add_prefix(
        "esg_source_"
    )

    ratings = pd.concat(
        [
            ratings.reset_index(drop=True),
            original_metadata.reset_index(drop=True)
        ],
        axis=1
    )

    ratings["esg_historical_date_verified"] = 0

    ratings["esg_retrospective_only"] = 1

    ratings["esg_historical_panel_eligible"] = 0

    return ratings, score_column


# ============================================================
# BUILD ESG CROSS-SECTION
#
# One observation per company.
# Arithmetic mean of all 60 monthly stock returns.
# ============================================================

def build_esg_cross_section(market, ratings):

    records = []

    for ticker, group in market.groupby("ticker"):

        require(
            len(group) == 60,
            f"{ticker}: ESG requires 60 returns"
        )

        returns = group[
            "stock_return"
        ].to_numpy(dtype=float)

        sector_returns = group[
            "sector_return"
        ].to_numpy(dtype=float)

        market_returns = group[
            "sp500_return"
        ].to_numpy(dtype=float)

        mean_return = float(
            np.mean(returns)
        )

        independent_mean = (
            math.fsum(returns)
            / len(returns)
        )

        verify_numeric(
            [mean_return],
            [independent_mean],
            f"{ticker}: ESG arithmetic return"
        )

        cumulative_return = float(
            np.prod(1 + returns) - 1
        )

        independent_cumulative = math.expm1(
            math.fsum(
                math.log1p(value)
                for value in returns
            )
        )

        verify_numeric(
            [cumulative_return],
            [independent_cumulative],
            f"{ticker}: ESG cumulative return"
        )

        geometric_return = math.expm1(
            math.fsum(
                math.log1p(value)
                for value in returns
            ) / len(returns)
        )

        records.append(
            dict(
                ticker=ticker,

                sector_etf=group[
                    "sector_etf"
                ].iloc[0],

                return_period_start=MONTHS[0],

                return_period_end=MONTHS[-1],

                monthly_observations=len(returns),

                mean_monthly_return=mean_return,

                geometric_monthly_return=(
                    geometric_return
                ),

                cumulative_60_month_return=(
                    cumulative_return
                ),

                monthly_return_std=float(
                    np.std(
                        returns,
                        ddof=1
                    )
                ),

                mean_monthly_sector_return=float(
                    np.mean(sector_returns)
                ),

                mean_monthly_sp500_return=float(
                    np.mean(market_returns)
                ),

                mean_monthly_stock_minus_sector=float(
                    np.mean(
                        returns - sector_returns
                    )
                )
            )
        )

    performance = pd.DataFrame(records)

    result = ratings.merge(
        performance,
        on="ticker",
        how="inner",
        validate="one_to_one"
    )

    require(
        len(result) == 10,
        "ESG cross-sectional merge mismatch"
    )

    require(
        not result["ticker"].duplicated().any(),
        "Duplicate ESG cross-section keys"
    )

    require(
        int(
            result["monthly_observations"].sum()
        ) == 600,
        "ESG return count mismatch"
    )

    result["esg_risk_rank"] = (
        result["esg_risk_score"]
        .rank(
            method="average",
            ascending=True
        )
    )

    result["mean_return_rank"] = (
        result["mean_monthly_return"]
        .rank(
            method="average",
            ascending=False
        )
    )

    require(
        np.isfinite(
            result[
                [
                    "esg_risk_score",
                    "mean_monthly_return",
                    "geometric_monthly_return",
                    "cumulative_60_month_return"
                ]
            ].to_numpy(dtype=float)
        ).all(),
        "Invalid ESG analytical values"
    )

    return result.sort_values(
        "ticker"
    ).reset_index(drop=True)


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 75, flush=True)

    print(
        "FINANCIAL ANALYSIS PROJECT",
        flush=True
    )

    print(
        "PANEL AND ESG DATA ENGINEERING",
        flush=True
    )

    print("=" * 75, flush=True)

    PROCESSED.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 01. Verify previous sources.
    # --------------------------------------------------------

    print("\n01 | VERIFY SOURCE AUDITS")

    esg_details = verify_sources()

    # --------------------------------------------------------
    # 02. Load market and financial data.
    # --------------------------------------------------------

    print("\n02 | LOAD MARKET AND FINANCIAL DATA")

    market = load_market_panel()

    financial = load_financial_data()

    # --------------------------------------------------------
    # 03. Align annual reports.
    # --------------------------------------------------------

    print("\n03 | ALIGN HISTORICAL FINANCIAL INFORMATION")

    panel, timing_checks = (
        attach_financial_information(
            market,
            financial
        )
    )

    # --------------------------------------------------------
    # 04. Prepare regression samples.
    # --------------------------------------------------------

    print("\n04 | BUILD PANEL MODEL SAMPLES")

    panel, model, extended = (
        prepare_panel_samples(panel)
    )

    print(
        f"Full monthly panel: {len(panel)}/600"
    )

    print(
        f"Base model sample: {len(model)}/590"
    )

    print(
        f"Fundamental model sample: {len(extended)}"
    )

    # --------------------------------------------------------
    # 05. Design matrix checks.
    # --------------------------------------------------------

    print("\n05 | CHECK REGRESSION DESIGN MATRICES")

    base_design = check_design_matrix(
        model,
        BASE_REGRESSORS,
        "Base model"
    )

    fundamental_design = check_design_matrix(
        extended,
        BASE_REGRESSORS
        + FUNDAMENTAL_REGRESSORS,
        "Fundamental model"
    )

    require(
        base_design["balanced"],
        "Base panel is not balanced"
    )

    require(
        base_design["pooled_full_rank"]
        and base_design["within_full_rank"],
        "Base model identification failed"
    )

    print(
        "Base pooled rank: "
        f"{base_design['pooled_rank']}/"
        f"{base_design['pooled_columns']}"
    )

    print(
        "Base within rank: "
        f"{base_design['within_rank']}/"
        f"{base_design['within_columns']}"
    )

    print(
        "Fundamental pooled rank: "
        f"{fundamental_design['pooled_rank']}/"
        f"{fundamental_design['pooled_columns']}"
    )

    print(
        "Fundamental within rank: "
        f"{fundamental_design['within_rank']}/"
        f"{fundamental_design['within_columns']}"
    )

    # --------------------------------------------------------
    # 06. ESG data.
    # --------------------------------------------------------

    print("\n06 | BUILD ESG CROSS-SECTION")

    ratings, score_column = (
        load_esg_ratings(
            esg_details
        )
    )

    esg = build_esg_cross_section(
        market,
        ratings
    )

    require(
        len(esg) == 10,
        "ESG cross-section is incomplete"
    )

    require(
        "esg_risk_score" not in panel.columns,
        "Contemporary ESG ratings entered historical panel"
    )

    print(
        f"ESG companies: {len(esg)}/10"
    )

    print(
        "ESG underlying monthly returns: "
        f"{int(esg['monthly_observations'].sum())}/600"
    )

    print(
        "ESG statistical sample size: 10"
    )

    # --------------------------------------------------------
    # 07. Methodological limitations.
    # --------------------------------------------------------

    warn(
        "October 2026 remains in the full panel "
        "but is unavailable for excess-return models."
    )

    warn(
        "Early months without an eligible annual report "
        "remain missing in the fundamental panel."
    )

    warn(
        "Financial report assignment uses filing dates "
        "strictly before the return baseline session."
    )

    warn(
        "Contemporaneous market and sector returns "
        "are explanatory factors, not forecast inputs."
    )

    warn(
        "There is one selected company per sector. "
        "Company and sector fixed effects cannot "
        "be separately identified."
    )

    warn(
        "Common monthly market factors are absorbed "
        "by complete month fixed effects."
    )

    warn(
        "The panel contains only ten entities. "
        "Small-cluster inference requires caution."
    )

    warn(
        "JPM financial ratio comparability is limited "
        "because of bank-specific accounting."
    )

    warn(
        "ESG ratings are retrospective snapshots "
        "without verified historical rating dates."
    )

    warn(
        "XOM ESG rating uses an alternative platform."
    )

    warn(
        "ESG statistical inference uses ten companies, "
        "not six hundred monthly observations."
    )

    warn(
        "ESG association does not establish causality."
    )

    # --------------------------------------------------------
    # 08. Save and independently verify output CSV files.
    # --------------------------------------------------------

    print("\n07 | SAVE AND VERIFY DATASETS")

    datasets = [
        (PANEL_OUTPUT, panel),
        (MODEL_OUTPUT, model),
        (FUNDAMENTAL_OUTPUT, extended),
        (ESG_OUTPUT, esg)
    ]

    saved_errors = []

    for path, frame in datasets:

        error = save_verified_csv(
            frame,
            path
        )

        saved_errors.append(error)

    max_error = max(
        [
            *NUMERICAL_ERRORS,
            *saved_errors
        ],
        default=0.0
    )

    require(
        max_error <= TOLERANCE,
        "Final numerical tolerance exceeded"
    )

    # --------------------------------------------------------
    # 09. Company sample coverage.
    # --------------------------------------------------------

    company_results = []

    for ticker, group in panel.groupby("ticker"):

        company_results.append(
            dict(
                ticker=ticker,

                full_months=len(group),

                base_model_months=int(
                    group[
                        "panel_available"
                    ].sum()
                ),

                financial_available_months=int(
                    group[
                        "financial_available"
                    ].sum()
                ),

                fundamental_model_months=int(
                    group[
                        "panel_fundamental_available"
                    ].sum()
                ),

                apt_model_months=int(
                    group[
                        "apt_available"
                    ].sum()
                ),

                missing_financial_months=group.loc[
                    group["financial_available"] == 0,
                    "month"
                ].tolist()
            )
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

        full_panel_rows=len(panel),

        full_panel_months=int(
            panel["month"].nunique()
        ),

        full_panel_balanced=True,

        base_panel_rows=len(model),

        fundamental_panel_rows=len(extended),

        financial_information_available_rows=int(
            panel[
                "financial_available"
            ].sum()
        ),

        financial_information_missing_rows=int(
            (
                panel["financial_available"] == 0
            ).sum()
        ),

        financial_timing_checks=timing_checks,

        financial_lookahead_violations=0,

        financial_alignment_rule=(
            "Original filing date strictly before "
            "previous trading session"
        ),

        dependent_variable=DEPENDENT_VARIABLE,

        base_regressors=BASE_REGRESSORS,

        fundamental_regressors=FUNDAMENTAL_REGRESSORS,

        base_panel_design=base_design,

        fundamental_panel_design=fundamental_design,

        preserved_apt_rows=int(
            panel["apt_available"].sum()
        ),

        esg_companies=len(esg),

        esg_underlying_returns=int(
            esg["monthly_observations"].sum()
        ),

        esg_statistical_sample_size=len(esg),

        esg_score_source_column=score_column,

        esg_provider=esg_details["provider"],

        esg_historical_dates_verified=0,

        esg_historical_panel_eligible=False,

        esg_retrospective_only=True,

        esg_dependent_variable=(
            "mean_monthly_return"
        ),

        esg_risk_score_direction=(
            "Lower score indicates lower ESG risk"
        ),

        regression_models_estimated=False,

        company_results=company_results,

        numerical_checks=len(NUMERICAL_ERRORS),

        csv_readback_checks=len(saved_errors),

        max_csv_roundtrip_error=max(saved_errors),

        max_absolute_numerical_error=max_error,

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
            "All 600 monthly observations preserved.",
            "No missing financial or risk-factor values imputed.",
            "Base panel uses 59 common monthly periods.",
            "Financial information uses original annual filings.",
            "No same-day or future filings are assigned.",
            "Restated EPS and retrospectively adjusted revenue growth are excluded from historical regressors.",
            "Annual financial ratios are not interpolated.",
            "Sector valuation snapshots are not copied backward.",
            "ESG ratings remain outside the historical panel.",
            "ESG arithmetic mean uses all 60 monthly returns.",
            "ESG cross-section contains one row per company.",
            "No regression or correlation estimates are produced at this stage.",
            "Selection of annual filings does not make revised macro data point-in-time."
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
        "PANEL AND ESG DATA ENGINEERING SUMMARY"
    )

    print("=" * 75)

    print(
        f"Companies: {len(TICKERS)}/10"
    )

    print(
        f"Verified source files: "
        f"{len(SOURCE_HASHES)}"
    )

    print(
        f"Full monthly panel: {len(panel)}/600"
    )

    print(
        f"Full panel months: "
        f"{report['full_panel_months']}/60"
    )

    print(
        f"Base regression panel: {len(model)}/590"
    )

    print(
        f"Base regression months: "
        f"{base_design['unique_months']}/59"
    )

    print(
        "Base panel balanced: YES"
    )

    print(
        f"Fundamental regression panel: "
        f"{len(extended)}"
    )

    print(
        "Fundamental panel balanced: "
        + (
            "YES"
            if fundamental_design["balanced"]
            else "NO"
        )
    )

    print("-" * 75)

    print(
        "Financial information available: "
        f"{report['financial_information_available_rows']}/600"
    )

    print(
        f"Financial timing checks: "
        f"{timing_checks}/600"
    )

    print(
        "Financial look-ahead violations: 0"
    )

    print(
        f"Preserved APT observations: "
        f"{report['preserved_apt_rows']}/570"
    )

    print("-" * 75)

    print(
        "Base pooled design rank: "
        f"{base_design['pooled_rank']}/"
        f"{base_design['pooled_columns']}"
    )

    print(
        "Base within design rank: "
        f"{base_design['within_rank']}/"
        f"{base_design['within_columns']}"
    )

    print(
        "Fundamental pooled design rank: "
        f"{fundamental_design['pooled_rank']}/"
        f"{fundamental_design['pooled_columns']}"
    )

    print(
        "Fundamental within design rank: "
        f"{fundamental_design['within_rank']}/"
        f"{fundamental_design['within_columns']}"
    )

    print("-" * 75)

    print(
        f"ESG companies: {len(esg)}/10"
    )

    print(
        "ESG underlying monthly returns: "
        f"{report['esg_underlying_returns']}/600"
    )

    print(
        "ESG statistical sample size: 10"
    )

    print(
        "ESG ratings copied into historical panel: NO"
    )

    print(
        "Historical ESG rating dates verified: 0/10"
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
        f"Maximum numerical error: {max_error:.3e}"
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

    print("\nCompany sample coverage:")

    for item in company_results:

        print(
            f"  {item['ticker']} | "
            f"Base: {item['base_model_months']}/59 | "
            f"Fundamental: "
            f"{item['fundamental_model_months']}"
        )

    print("\nESG source score column:")

    print(f"  {score_column}")

    print("\nGenerated files:")

    for path, frame in datasets:

        print(relative(path))

    print(relative(AUDIT_OUTPUT))

    print("=" * 75)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())