
import json
import runpy

from pathlib import Path
from datetime import datetime, timezone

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
SIGNIFICANCE = 0.05

TICKERS = sorted([
    "AAPL", "AMZN", "CAT", "GOOGL", "JNJ",
    "JPM", "NEE", "NEM", "WMT", "XOM"
])

COMPANIES = {
    "AAPL": "Apple",
    "AMZN": "Amazon",
    "CAT": "Caterpillar",
    "GOOGL": "Alphabet",
    "JNJ": "Johnson & Johnson",
    "JPM": "JPMorgan Chase",
    "NEE": "NextEra Energy",
    "NEM": "Newmont",
    "WMT": "Walmart",
    "XOM": "ExxonMobil"
}

SECTORS = {
    "AAPL": "Information Technology",
    "AMZN": "Consumer Discretionary",
    "CAT": "Industrials",
    "GOOGL": "Communication Services",
    "JNJ": "Health Care",
    "JPM": "Financials",
    "NEE": "Utilities",
    "NEM": "Materials",
    "WMT": "Consumer Staples",
    "XOM": "Energy"
}

SECTOR_ETFS = {
    "AAPL": "XLK",
    "AMZN": "XLY",
    "CAT": "XLI",
    "GOOGL": "XLC",
    "JNJ": "XLV",
    "JPM": "XLF",
    "NEE": "XLU",
    "NEM": "XLB",
    "WMT": "XLP",
    "XOM": "XLE"
}

FINAL_AUDIT = (
    RESULTS / "final_analytical_data_audit.json"
)

AUDIT_OUTPUT = RESULTS / "consolidated_results_audit.json"

ACCEPTED_STATUSES = {
    "PASS",
    "PASS_WITH_WARNINGS",
    "PASS_WITH_LIMITATIONS"
}

# Each module is identified by its main output file.
# Expected counts include all CSV files from that module.

MODULES = {
    "DESCRIPTIVE": {
        "script": 22,
        "anchor": "descriptive_statistics.csv",
        "rows": [44, 60, 200, 6864, 20]
    },

    "CAPM": {
        "script": 23,
        "anchor": "capm_results.csv",
        "rows": [60, 120, 8610]
    },

    "FAMA_FRENCH": {
        "script": 24,
        "anchor": "fama_french_results.csv",
        "rows": [30, 140, 3460, 110, 40]
    },

    "APT": {
        "script": 25,
        "anchor": "apt_results.csv",
        "rows": [30, 190, 1710, 160, 30, 110, 10]
    },

    "VAR_ES": {
        "script": 26,
        "anchor": "var_es_results.csv",
        "rows": [60, 15000, 60, 60]
    },

    "PANEL": {
        "script": 27,
        "anchor": "panel_model_results.csv",
        "rows": [6, 25, 3426, 10, 20, 2]
    },

    "EVENT_STUDY": {
        "script": 28,
        "anchor": "event_study_models.csv",
        "rows": [20, 2400, 420, 80, 42, 8, 200, 40]
    },

    "ESG": {
        "script": 29,
        "anchor": "esg_regression_results.csv",
        "rows": [10, 12, 4, 8, 38, 10]
    }
}

SOURCE_HASHES = {}
MODULE_AUDITS = {}
TABLES = {}
INVENTORY = []
WARNINGS = []


# ============================================================
# REUSE VERIFIED UTILITIES
# ============================================================

previous = runpy.run_path(
    str(ROOT / "scripts/26_estimate_var_es.py")
)

require = previous["require"]
sha256 = previous["sha256"]
relative = previous["relative"]
read_json = previous["read_json"]
write_json = previous["write_json"]

verify_numeric = previous["verify_numeric"]
compare_scaled = previous["compare_scaled"]
save_verified_csv = previous["save_verified_csv"]

NUMERICAL_ERRORS = previous["NUMERICAL_ERRORS"]


def warn(message):

    WARNINGS.append(message)
    print(f"WARNING: {message}", flush=True)


# ============================================================
# PATH RESOLUTION
# ============================================================

def resolve_project_path(value):

    normalized = str(value).replace("\\", "/")

    path = ROOT / normalized

    if not path.is_file():

        candidates = [
            RESULTS / normalized,
            PROCESSED / normalized
        ]

        existing = [
            candidate
            for candidate in candidates
            if candidate.is_file()
        ]

        require(
            len(existing) == 1,
            f"Missing or ambiguous source: {value}"
        )

        path = existing[0]

    path = path.resolve()

    require(
        path.is_relative_to(ROOT.resolve()),
        "Source outside project directory"
    )

    require(
        path.is_file(),
        f"Source not found: {path}"
    )

    return path


def verify_file(path, expected):

    require(
        isinstance(expected, str)
        and len(expected) == 64,
        f"Invalid SHA-256 reference: {path.name}"
    )

    actual = sha256(path)

    require(
        actual.lower() == expected.lower(),
        f"SHA-256 mismatch: {relative(path)}"
    )

    key = relative(path)

    if key in SOURCE_HASHES:

        require(
            SOURCE_HASHES[key] == actual,
            f"Conflicting source hashes: {key}"
        )

    SOURCE_HASHES[key] = actual

    return actual


# ============================================================
# VERIFY AUDIT STATUS
# ============================================================

def validate_audit(audit, label):

    require(
        audit.get("status") in ACCEPTED_STATUSES,
        f"{label}: audit status not accepted"
    )

    require(
        audit.get("error_count") == 0,
        f"{label}: audit contains errors"
    )

    require(
        audit.get("analysis_cutoff") == CUTOFF,
        f"{label}: analysis cutoff mismatch"
    )

    error = audit.get(
        "max_absolute_numerical_error"
    )

    require(
        error is not None
        and np.isfinite(float(error))
        and 0 <= float(error) <= TOLERANCE,
        f"{label}: numerical tolerance exceeded"
    )

    return float(error)


# ============================================================
# VERIFY APPROVED ANALYTICAL DATA
# ============================================================

def verify_analytical_sources():

    final = read_json(FINAL_AUDIT)

    validate_audit(
        final,
        "Final analytical data audit"
    )

    require(
        final.get("ready_for_model_estimation") is True,
        "Analytical data not approved"
    )

    hashes = final.get(
        "verified_file_sha256"
    )

    require(
        isinstance(hashes, dict),
        "Missing approved file hash inventory"
    )

    count = 0

    for key, expected in hashes.items():

        normalized = str(key).replace("\\", "/")

        if not normalized.lower().endswith(".csv"):
            continue

        if not normalized.startswith(
            ("data/processed/", "results/")
        ):
            continue

        path = resolve_project_path(normalized)

        digest = verify_file(
            path,
            expected
        )

        frame = pd.read_csv(
            path,
            encoding="utf-8-sig",
            low_memory=False
        )

        INVENTORY.append(
            dict(
                module="APPROVED_ANALYTICAL_DATA",
                source_file=relative(path),
                rows=len(frame),
                columns=len(frame.columns),
                size_bytes=path.stat().st_size,
                sha256=digest,
                verification_status="PASS"
            )
        )

        count += 1

    require(
        count > 0,
        "No approved analytical CSV files identified"
    )

    print("Final analytical audit: PASS")

    print(
        f"Approved analytical CSV files: "
        f"{count}"
    )

    return final, count


# ============================================================
# DISCOVER MODULE AUDITS
#
# Identification uses the main output filename rather
# than assuming every earlier audit filename.
# ============================================================

def discover_module_audits():

    candidates = []

    for path in RESULTS.glob("*audit*.json"):

        if path == AUDIT_OUTPUT:
            continue

        try:

            audit = read_json(path)

        except (ValueError, OSError):

            continue

        outputs = audit.get(
            "output_sha256"
        )

        if not isinstance(outputs, dict):
            continue

        filenames = {
            Path(
                str(key).replace("\\", "/")
            ).name
            for key in outputs
        }

        candidates.append(
            (path, audit, filenames)
        )

    for module, config in MODULES.items():

        matching = [
            (path, audit)
            for path, audit, filenames in candidates
            if config["anchor"] in filenames
        ]

        require(
            len(matching) == 1,
            f"{module}: expected one matching audit, "
            f"found {len(matching)}"
        )

        path, audit = matching[0]

        MODULE_AUDITS[module] = (
            path,
            audit
        )

    require(
        len(MODULE_AUDITS) == 8,
        "Incomplete module audit coverage"
    )


# ============================================================
# VERIFY ALL MODEL OUTPUT FILES
# ============================================================

def verify_module_outputs():

    summary = []

    registered_paths = set()

    final_hash = sha256(FINAL_AUDIT)

    for module, config in MODULES.items():

        path, audit = MODULE_AUDITS[module]

        maximum_error = validate_audit(
            audit,
            module
        )

        if "parent_audit_sha256" in audit:

            require(
                audit["parent_audit_sha256"]
                == final_hash,
                f"{module}: parent audit mismatch"
            )

        outputs = audit["output_sha256"]

        csv_outputs = {
            key: value
            for key, value in outputs.items()
            if str(key).lower().endswith(".csv")
        }

        require(
            len(csv_outputs) == len(config["rows"]),
            f"{module}: incorrect CSV output count"
        )

        actual_counts = []

        for key, expected in csv_outputs.items():

            source = resolve_project_path(key)

            rel = relative(source)

            require(
                rel not in registered_paths,
                f"Duplicate module output: {rel}"
            )

            require(
                source.name not in TABLES,
                f"Duplicate output filename: {source.name}"
            )

            digest = verify_file(
                source,
                expected
            )

            frame = pd.read_csv(
                source,
                encoding="utf-8-sig",
                low_memory=False
            )

            require(
                len(frame) > 0,
                f"Empty result file: {rel}"
            )

            TABLES[source.name] = frame

            registered_paths.add(rel)

            actual_counts.append(len(frame))

            INVENTORY.append(
                dict(
                    module=module,
                    source_file=rel,
                    rows=len(frame),
                    columns=len(frame.columns),
                    size_bytes=source.stat().st_size,
                    sha256=digest,
                    verification_status="PASS"
                )
            )

        require(
            sorted(actual_counts)
            == sorted(config["rows"]),
            f"{module}: output row counts differ "
            "from expected module totals"
        )

        summary.append(
            dict(
                module=module,
                script_number=config["script"],
                audit_file=relative(path),
                audit_sha256=sha256(path),
                status=audit["status"],
                verified_csv_files=len(csv_outputs),
                output_rows=sum(actual_counts),
                numerical_checks=int(
                    audit.get("numerical_checks", 0)
                ),
                maximum_reported_numerical_error=(
                    maximum_error
                ),
                numerical_tolerance=TOLERANCE,
                errors=int(audit["error_count"]),
                warnings=int(
                    audit.get("warning_count", 0)
                )
            )
        )

        print(
            f"{module:15s} | "
            f"{len(csv_outputs)} CSV files | "
            f"{sum(actual_counts)} rows | PASS"
        )

    require(
        len(registered_paths) == 44,
        "Expected 44 unique module output files"
    )

    return pd.DataFrame(summary)


# ============================================================
# VERIFY AUDIT CHAIN
# ============================================================

def verify_audit_chain():

    links = [
        (
            "FAMA_FRENCH",
            "capm_audit_sha256",
            "CAPM"
        ),
        (
            "APT",
            "capm_audit_sha256",
            "CAPM"
        ),
        (
            "APT",
            "fama_french_audit_sha256",
            "FAMA_FRENCH"
        ),
        (
            "VAR_ES",
            "apt_audit_sha256",
            "APT"
        ),
        (
            "PANEL",
            "var_audit_sha256",
            "VAR_ES"
        ),
        (
            "EVENT_STUDY",
            "panel_audit_sha256",
            "PANEL"
        ),
        (
            "ESG",
            "event_study_audit_sha256",
            "EVENT_STUDY"
        )
    ]

    for child, field, parent in links:

        child_audit = MODULE_AUDITS[child][1]

        parent_path = MODULE_AUDITS[parent][0]

        require(
            child_audit.get(field)
            == sha256(parent_path),
            f"Broken audit chain: {child} -> {parent}"
        )

    print(
        f"Verified inter-module audit links: "
        f"{len(links)}/{len(links)}"
    )

    return len(links)


# ============================================================
# VERIFY ADDITIONAL RECORDED SOURCE HASHES
# ============================================================

def verify_module_dependencies():

    count = 0

    for module, (_, audit) in MODULE_AUDITS.items():

        sources = audit.get(
            "source_sha256",
            {}
        )

        require(
            isinstance(sources, dict),
            f"{module}: invalid source hash structure"
        )

        for key, expected in sources.items():

            path = resolve_project_path(key)

            verify_file(
                path,
                expected
            )

            count += 1

    print(
        f"Recorded source dependency checks: "
        f"{count}"
    )

    return count


# ============================================================
# TABLE ACCESS AND STRUCTURAL VALIDATION
# ============================================================

def table(name, required=None, rows=None):

    require(
        name in TABLES,
        f"Required result table unavailable: {name}"
    )

    frame = TABLES[name].copy()

    if required is not None:

        missing = (
            set(required)
            - set(frame.columns)
        )

        require(
            not missing,
            f"{name}: missing columns {sorted(missing)}"
        )

    if rows is not None:

        require(
            len(frame) == rows,
            f"{name}: expected {rows} rows"
        )

    return frame


def validate_keys(frame, keys, label):

    require(
        not frame[keys].isna().any().any(),
        f"{label}: missing key values"
    )

    require(
        not frame.duplicated(keys).any(),
        f"{label}: duplicate keys"
    )


def validate_companies(frame, label):

    require(
        set(frame["ticker"]) == set(TICKERS),
        f"{label}: incorrect company coverage"
    )


# ============================================================
# CONSOLIDATE 150 MAIN REGRESSION MODELS
#
# Original model columns are retained.
# Missing columns across model families are expected.
# The resulting registry is not a common-sample ranking.
# ============================================================

def build_model_registry():

    configurations = [
        ("CAPM", "capm_results.csv", 60),

        (
            "FAMA_FRENCH",
            "fama_french_results.csv",
            30
        ),

        ("APT", "apt_results.csv", 30),

        (
            "PANEL",
            "panel_model_results.csv",
            6
        ),

        (
            "EVENT_STUDY",
            "event_study_models.csv",
            20
        ),

        (
            "ESG",
            "esg_regression_results.csv",
            4
        )
    ]

    parts = []

    for module, filename, expected in configurations:

        frame = table(
            filename,
            rows=expected
        )

        frame.insert(
            0,
            "registry_source_row",
            np.arange(1, len(frame) + 1)
        )

        frame.insert(
            0,
            "registry_source_file",
            filename
        )

        frame.insert(
            0,
            "registry_module",
            module
        )

        parts.append(frame)

    registry = pd.concat(
        parts,
        ignore_index=True,
        sort=False
    )

    require(
        len(registry) == 150,
        "Main regression model count mismatch"
    )

    validate_keys(
        registry,
        [
            "registry_module",
            "registry_source_row"
        ],
        "Main regression registry"
    )

    print("Main regression models: 150/150")

    return registry


# ============================================================
# COMMON-SAMPLE MODEL COMPARISON
#
# 10 companies x 6 model specifications.
# All fits refer to the same approved 57-month sample.
# ============================================================

def build_common_sample_comparison():

    columns = [
        "model_id",
        "ticker",
        "specification",
        "observations",
        "parameters",
        "first_date",
        "last_date",
        "r_squared",
        "adjusted_r_squared",
        "aic",
        "bic",
        "rmse"
    ]

    apt = table(
        "apt_results.csv",
        required=columns,
        rows=30
    )[columns]

    baselines = table(
        "apt_common_sample_baselines.csv",
        required=columns,
        rows=30
    )[columns]

    comparison = pd.concat(
        [apt, baselines],
        ignore_index=True
    )

    validate_companies(
        comparison,
        "Common sample models"
    )

    validate_keys(
        comparison,
        ["ticker", "specification"],
        "Common sample models"
    )

    require(
        comparison["observations"].eq(57).all(),
        "Common sample observation mismatch"
    )

    require(
        comparison["first_date"].nunique() == 1
        and comparison["last_date"].nunique() == 1,
        "Common sample date mismatch"
    )

    expected_months = pd.period_range(
        "2021-11",
        "2026-10",
        freq="M"
    ).astype(str).tolist()

    excluded = {
        "2025-10",
        "2025-11",
        "2026-10"
    }

    expected_months = [
        month for month in expected_months
        if month not in excluded
    ]

    apt_audit = MODULE_AUDITS["APT"][1]

    require(
        apt_audit["common_sample_months"]
        == expected_months,
        "APT common sample audit calendar mismatch"
    )

    residuals = table(
        "apt_residuals.csv",
        required=["model_id", "month"],
        rows=1710
    )

    for model_id, group in residuals.groupby(
        "model_id"
    ):

        require(
            sorted(group["month"].tolist())
            == expected_months,
            f"{model_id}: inconsistent APT calendar"
        )

    expected_models = {
        "CAPM",
        "FF3",
        "FF5",
        "APT_A",
        "APT_B",
        "APT_C"
    }

    for ticker, group in comparison.groupby(
        "ticker"
    ):

        require(
            len(group) == 6
            and set(group["specification"])
            == expected_models,
            f"{ticker}: model coverage mismatch"
        )

    metrics = {
        "adjusted_r_squared": False,
        "aic": True,
        "bic": True,
        "rmse": True
    }

    for metric, ascending in metrics.items():

        require(
            np.isfinite(
                comparison[metric]
            ).all(),
            f"Invalid model metric: {metric}"
        )

        comparison[metric + "_rank"] = (
            comparison.groupby("ticker")[metric]
            .rank(
                method="min",
                ascending=ascending
            )
        )

        comparison[
            "best_by_" + metric
        ] = (
            comparison[
                metric + "_rank"
            ].eq(1).astype(int)
        )

    model_summary = (
        comparison.groupby("specification")
        .agg(
            companies=("ticker", "size"),

            mean_adjusted_r_squared=(
                "adjusted_r_squared",
                "mean"
            ),

            mean_aic=("aic", "mean"),

            mean_bic=("bic", "mean"),

            mean_rmse=("rmse", "mean"),

            best_adjusted_r2_count=(
                "best_by_adjusted_r_squared",
                "sum"
            ),

            best_aic_count=(
                "best_by_aic",
                "sum"
            ),

            best_bic_count=(
                "best_by_bic",
                "sum"
            ),

            best_rmse_count=(
                "best_by_rmse",
                "sum"
            )
        )
        .reset_index()
    )

    require(
        len(comparison) == 60,
        "Incorrect common-sample comparison size"
    )

    require(
        len(model_summary) == 6,
        "Incorrect specification summary size"
    )

    print("Common-sample model fits: 60/60")
    print("Common-sample specifications: 6/6")

    return (
        comparison.sort_values(
            ["ticker", "specification"]
        ).reset_index(drop=True),

        model_summary
    )


# ============================================================
# COMPANY MASTER SUMMARY
#
# No subjective composite investment score is created.
# ============================================================

def build_company_summary():

    esg = table(
        "esg_company_results.csv",
        required=[
            "ticker",
            "esg_risk_score",
            "mean_monthly_return",
            "monthly_volatility",
            "annualized_volatility",
            "annualized_geometric_return",
            "cumulative_60_month_return"
        ],
        rows=10
    )

    validate_keys(
        esg,
        ["ticker"],
        "ESG company results"
    )

    validate_companies(
        esg,
        "ESG company results"
    )

    summary = esg.sort_values(
        "ticker"
    ).reset_index(drop=True)

    summary.insert(
        1,
        "company",
        summary["ticker"].map(COMPANIES)
    )

    summary.insert(
        2,
        "country",
        "United States"
    )

    summary.insert(
        3,
        "sector",
        summary["ticker"].map(SECTORS)
    )

    summary.insert(
        4,
        "sector_etf",
        summary["ticker"].map(SECTOR_ETFS)
    )

    summary.insert(
        5,
        "currency",
        "USD"
    )

    # --------------------------------------------------------
    # Final VaR and Expected Shortfall.
    # --------------------------------------------------------

    risk = table(
        "var_es_results.csv",
        required=[
            "ticker",
            "method",
            "confidence",
            "var_return",
            "es_return",
            "var_usd",
            "es_usd"
        ],
        rows=60
    )

    validate_keys(
        risk,
        ["ticker", "method", "confidence"],
        "Final risk estimates"
    )

    validate_companies(
        risk,
        "Final risk estimates"
    )

    require(
        set(risk["method"]) == {
            "HISTORICAL",
            "NORMAL",
            "EWMA_NORMAL"
        },
        "Risk method mismatch"
    )

    require(
        set(risk["confidence"]) == {95, 99},
        "Risk confidence mismatch"
    )

    risk_wide = risk.pivot(
        index="ticker",
        columns=["method", "confidence"],
        values=[
            "var_return",
            "es_return",
            "var_usd",
            "es_usd"
        ]
    )

    risk_wide.columns = [
        f"{metric}_{method.lower()}_{int(confidence)}"

        for metric, method, confidence
        in risk_wide.columns
    ]

    require(
        risk_wide.shape == (10, 24),
        "Incorrect company risk summary shape"
    )

    summary = summary.merge(
        risk_wide.reset_index(),
        on="ticker",
        validate="one_to_one"
    )

    # --------------------------------------------------------
    # Primary Event Study window.
    # --------------------------------------------------------

    cars = table(
        "event_cumulative_abnormal_returns.csv",
        required=[
            "ticker",
            "benchmark",
            "primary_window",
            "car",
            "car_p",
            "car_p_holm",
            "car_p_fdr_bh",
            "significant_holm"
        ],
        rows=80
    )

    primary = cars.loc[
        cars["primary_window"].eq(1)
        & cars["benchmark"].eq("SP500")
    ].copy()

    primary = primary[
        [
            "ticker",
            "event_trading_date",
            "car",
            "car_p",
            "car_p_holm",
            "car_p_fdr_bh",
            "significant_holm"
        ]
    ]

    primary = primary.rename(
        columns={
            "car": "event_car_sp500",
            "car_p": "event_car_p",
            "car_p_holm": "event_car_p_holm",
            "car_p_fdr_bh": "event_car_p_fdr",
            "significant_holm": (
                "event_car_significant_holm"
            )
        }
    )

    validate_companies(
        primary,
        "Primary Event Study results"
    )

    validate_keys(
        primary,
        ["ticker"],
        "Primary Event Study results"
    )

    sensitivity = cars.loc[
        cars["primary_window"].eq(1)
        & cars["benchmark"].eq("SPY"),

        ["ticker", "car"]
    ].rename(
        columns={
            "car": "event_car_spy"
        }
    )

    summary = summary.merge(
        primary,
        on="ticker",
        validate="one_to_one"
    )

    summary = summary.merge(
        sensitivity,
        on="ticker",
        validate="one_to_one"
    )

    # --------------------------------------------------------
    # Separate descriptive rankings.
    # --------------------------------------------------------

    ranking_columns = {
        "cumulative_return_rank": (
            "cumulative_60_month_return",
            False
        ),

        "annualized_volatility_rank": (
            "annualized_volatility",
            True
        ),

        "historical_var_99_rank": (
            "var_return_historical_99",
            True
        ),

        "historical_es_99_rank": (
            "es_return_historical_99",
            True
        ),

        "event_car_rank": (
            "event_car_sp500",
            False
        )
    }

    for rank_name, (
        column,
        ascending
    ) in ranking_columns.items():

        summary[rank_name] = (
            summary[column].rank(
                method="average",
                ascending=ascending
            )
        )

    validate_keys(
        summary,
        ["ticker"],
        "Company master summary"
    )

    require(
        len(summary) == 10,
        "Incomplete company master summary"
    )

    require(
        not summary.isna().any().any(),
        "Missing company summary observations"
    )

    verify_numeric(
        summary["event_car_sp500"].mean(),
        MODULE_AUDITS["EVENT_STUDY"][1][
            "statistical_summary"
        ]["primary_caar"],
        "Primary CAAR consolidation"
    )

    print("Company master summary: 10/10")

    return summary


# ============================================================
# PANEL SPECIFICATION AND MODEL SELECTION RESULTS
# ============================================================

def build_panel_summary():

    tests = table(
        "panel_specification_tests.csv",
        required=[
            "specification",
            "test",
            "p_value",
            "available",
            "decision"
        ],
        rows=10
    )

    selection = table(
        "panel_model_selection.csv",
        required=[
            "specification",
            "model_indication",
            "final_selection_confirmed"
        ],
        rows=2
    )

    models = table(
        "panel_model_results.csv",
        required=[
            "specification",
            "model",
            "observations",
            "sigma_u2_re",
            "rho_re",
            "within_r_squared"
        ],
        rows=6
    )

    validate_keys(
        tests,
        ["specification", "test"],
        "Panel specification tests"
    )

    probabilities = tests.pivot(
        index="specification",
        columns="test",
        values="p_value"
    )

    probabilities.columns = [
        str(column).lower() + "_p"
        for column in probabilities.columns
    ]

    random_effects = models.loc[
        models["model"].eq("RANDOM_EFFECTS"),

        [
            "specification",
            "observations",
            "sigma_u2_re",
            "rho_re"
        ]
    ]

    summary = selection.merge(
        probabilities.reset_index(),
        on="specification",
        validate="one_to_one"
    )

    summary = summary.merge(
        random_effects,
        on="specification",
        validate="one_to_one"
    )

    require(
        len(summary) == 2,
        "Incomplete panel selection summary"
    )

    summary["selection_review_required"] = 1

    summary["selection_status"] = (
        "PROVISIONAL_REQUIRES_INTERPRETATION"
    )

    print("\nPANEL MODEL SELECTION")

    print(
        summary[
            [
                "specification",
                "model_indication",
                "sigma_u2_re",
                "rho_re"
            ]
        ].to_string(index=False)
    )

    print("\nPANEL TEST PROBABILITIES")

    print(
        probabilities.to_string(
            float_format=lambda x: f"{x:.6f}"
        )
    )

    return summary


# ============================================================
# CONSOLIDATE RISK BACKTESTING
# ============================================================

def build_risk_summary():

    backtests = table(
        "var_backtesting_results.csv",
        required=[
            "ticker",
            "method",
            "confidence",
            "actual_breaches",
            "expected_breaches",
            "mean_quantile_loss",
            "kupiec_p",
            "exact_binomial_p",
            "independence_p",
            "conditional_coverage_p",
            "es_calibration_p"
        ],
        rows=60
    )

    comparison = table(
        "var_method_comparison.csv",
        required=[
            "ticker",
            "method",
            "confidence",
            "quantile_loss_rank"
        ],
        rows=60
    )

    keys = [
        "ticker",
        "method",
        "confidence"
    ]

    merged = backtests.merge(
        comparison[
            keys + ["quantile_loss_rank"]
        ],
        on=keys,
        validate="one_to_one"
    )

    records = []

    test_columns = {
        "kupiec": "kupiec_p",

        "exact_binomial": "exact_binomial_p",

        "independence": "independence_p",

        "conditional_coverage": (
            "conditional_coverage_p"
        ),

        "es_calibration": "es_calibration_p"
    }

    for (
        method,
        confidence
    ), group in merged.groupby(
        ["method", "confidence"]
    ):

        require(
            len(group) == 10,
            "Risk group company coverage mismatch"
        )

        row = dict(
            method=method,

            confidence=int(confidence),

            companies=len(group),

            actual_breaches=int(
                group["actual_breaches"].sum()
            ),

            expected_breaches=float(
                group["expected_breaches"].sum()
            ),

            mean_quantile_loss=float(
                group["mean_quantile_loss"].mean()
            ),

            mean_quantile_loss_rank=float(
                group["quantile_loss_rank"].mean()
            )
        )

        for test, column in test_columns.items():

            row[test + "_available"] = int(
                group[column].notna().sum()
            )

            row[test + "_rejected"] = int(
                group[column].lt(SIGNIFICANCE).sum()
            )

        records.append(row)

    summary = pd.DataFrame(records)

    require(
        len(summary) == 6,
        "Expected six risk configurations"
    )

    print("Risk method summaries: 6/6")

    return summary


# ============================================================
# PRESERVE METHODOLOGICAL LIMITATIONS
# ============================================================

def build_limitations(final):

    records = []

    sources = {
        "DATA_ENGINEERING": (
            FINAL_AUDIT,
            final
        ),

        **MODULE_AUDITS
    }

    for module, (path, audit) in sources.items():

        fields = [
            "warnings",
            "limitations",
            "consolidated_limitations",
            "methodological_notes"
        ]

        for field in fields:

            values = audit.get(field, [])

            if isinstance(values, dict):

                values = [
                    {
                        "key": key,
                        "value": value
                    }
                    for key, value in values.items()
                ]

            if not isinstance(values, list):
                continue

            for position, item in enumerate(
                values,
                start=1
            ):

                description = (
                    item
                    if isinstance(item, str)
                    else json.dumps(
                        item,
                        ensure_ascii=False
                    )
                )

                records.append(
                    dict(
                        module=module,
                        source_audit=relative(path),
                        category=field,
                        source_position=position,
                        description=description
                    )
                )

    require(
        len(records) > 0,
        "No methodological limitations recovered"
    )

    return pd.DataFrame(records)


# ============================================================
# CONSOLIDATION WARNINGS
# ============================================================

def collect_warnings():

    messages = [
        "Consolidation verifies file integrity and result coverage; it is not an independent statistical replication.",

        "The main model registry contains different dependent variables and estimation samples.",

        "Registry R-squared values must not be used to rank different model families directly.",

        "The common-sample comparison is based on previously estimated 57-month models.",

        "Common-sample baseline observation-level residuals are not available in the consolidated inputs.",

        "Common-sample model rankings measure in-sample fit rather than predictive performance.",

        "Panel model indications remain provisional until the specification tests are interpreted.",

        "Company rankings are separate descriptive measures rather than an investment recommendation.",

        "The ESG analysis is retrospective and does not establish historical rating availability.",

        "All previous statistical and data limitations remain applicable.",

        "Missing model-registry columns may be structurally inapplicable to particular model families.",

        "Financial and sector source tables remain separate and are referenced through the verified inventory."
    ]

    for message in messages:

        warn(message)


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
    print("CONSOLIDATED FINANCIAL AND ECONOMETRIC RESULTS")
    print("=" * 75, flush=True)

    print("\n01 | VERIFY APPROVED ANALYTICAL DATA")

    final, analytical_count = (
        verify_analytical_sources()
    )

    print("\n02 | DISCOVER AND VERIFY MODEL AUDITS")

    discover_module_audits()

    audit_summary = verify_module_outputs()

    chain_checks = verify_audit_chain()

    dependency_checks = (
        verify_module_dependencies()
    )

    print("\n03 | CONSOLIDATE MAIN REGRESSION MODELS")

    registry = build_model_registry()

    print("\n04 | COMPARE MODELS ON COMMON SAMPLE")

    common_models, model_summary = (
        build_common_sample_comparison()
    )

    print("\n05 | BUILD COMPANY MASTER SUMMARY")

    companies = build_company_summary()

    print("\n06 | CONSOLIDATE PANEL MODEL RESULTS")

    panel_summary = build_panel_summary()

    print("\n07 | CONSOLIDATE RISK BACKTESTING")

    risk_summary = build_risk_summary()

    print("\n08 | BUILD DATA INVENTORY AND LIMITATIONS")

    inventory = pd.DataFrame(INVENTORY)

    validate_keys(
        inventory,
        ["module", "source_file"],
        "Consolidated source inventory"
    )

    limitations = build_limitations(final)

    collect_warnings()

    # --------------------------------------------------------
    # Verify structural coverage.
    # --------------------------------------------------------

    require(
        len(audit_summary) == 8,
        "Incorrect completed module count"
    )

    require(
        audit_summary["verified_csv_files"].sum()
        == 44,
        "Incorrect module output count"
    )

    require(
        audit_summary["errors"].sum() == 0,
        "Previous modules contain errors"
    )

    require(
        len(companies) == 10,
        "Incorrect company master count"
    )

    require(
        len(registry) == 150,
        "Incorrect main regression model count"
    )

    # --------------------------------------------------------
    # Output datasets.
    # --------------------------------------------------------

    datasets = [
        (
            RESULTS / "consolidated_company_summary.csv",
            companies
        ),

        (
            RESULTS / "consolidated_model_registry.csv",
            registry
        ),

        (
            RESULTS / "consolidated_common_sample_models.csv",
            common_models
        ),

        (
            RESULTS / "consolidated_model_comparison.csv",
            model_summary
        ),

        (
            RESULTS / "consolidated_panel_selection.csv",
            panel_summary
        ),

        (
            RESULTS / "consolidated_risk_backtesting.csv",
            risk_summary
        ),

        (
            RESULTS / "consolidated_module_audits.csv",
            audit_summary
        ),

        (
            RESULTS / "consolidated_source_inventory.csv",
            inventory
        ),

        (
            RESULTS / "consolidated_limitations.csv",
            limitations
        )
    ]

    print("\n09 | SAVE AND VERIFY CONSOLIDATED RESULTS")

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
        "Consolidation numerical tolerance exceeded"
    )

    previous_maximum_error = float(
        audit_summary[
            "maximum_reported_numerical_error"
        ].max()
    )

    # --------------------------------------------------------
    # Central consolidation audit.
    # --------------------------------------------------------

    report = dict(
        created_utc=datetime.now(
            timezone.utc
        ).isoformat(),

        script_version="1.0",

        status="PASS_WITH_WARNINGS",

        analysis_cutoff=CUTOFF,

        numerical_tolerance=TOLERANCE,

        parent_audit_sha256=sha256(
            FINAL_AUDIT
        ),

        companies=len(companies),

        completed_analytical_modules=len(
            audit_summary
        ),

        verified_module_output_files=int(
            audit_summary[
                "verified_csv_files"
            ].sum()
        ),

        approved_analytical_csv_files=(
            analytical_count
        ),

        verified_audit_links=chain_checks,

        recorded_source_dependency_checks=(
            dependency_checks
        ),

        unique_verified_source_files=len(
            SOURCE_HASHES
        ),

        main_regression_models=len(
            registry
        ),

        common_sample_model_fits=len(
            common_models
        ),

        common_sample_specifications=len(
            model_summary
        ),

        common_sample_observations_per_model=57,

        panel_selection_rows=len(
            panel_summary
        ),

        final_panel_selection_confirmed=False,

        risk_summary_rows=len(
            risk_summary
        ),

        preserved_methodological_records=len(
            limitations
        ),

        consolidated_output_files=len(
            datasets
        ),

        previous_module_numerical_checks=int(
            audit_summary[
                "numerical_checks"
            ].sum()
        ),

        previous_module_maximum_numerical_error=(
            previous_maximum_error
        ),

        numerical_checks=len(
            NUMERICAL_ERRORS
        ),

        max_absolute_numerical_error=(
            maximum_error
        ),

        csv_readback_checks=len(
            saved_errors
        ),

        max_csv_roundtrip_error=max(
            saved_errors
        ),

        independent_replication_completed=False,

        consolidation_completed=True,

        ready_for_independent_validation=True,

        duplicate_keys=0,

        error_count=0,

        warning_count=len(WARNINGS),

        warnings=WARNINGS,

        module_audit_sha256={
            module: sha256(path)

            for module, (path, audit)
            in MODULE_AUDITS.items()
        },

        source_sha256=SOURCE_HASHES,

        output_sha256={
            relative(path): sha256(path)

            for path, frame in datasets
        }
    )

    write_json(
        AUDIT_OUTPUT,
        report
    )

    # --------------------------------------------------------
    # Terminal previews.
    # --------------------------------------------------------

    print("\nCOMMON SAMPLE MODEL COMPARISON SUMMARY")

    print(
        model_summary.to_string(
            index=False,

            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nRISK BACKTESTING SUMMARY")

    print(
        risk_summary[
            [
                "method",
                "confidence",
                "actual_breaches",
                "expected_breaches",
                "kupiec_rejected",
                "conditional_coverage_rejected",
                "mean_quantile_loss_rank"
            ]
        ].to_string(
            index=False,

            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nCOMPANY MASTER SUMMARY")

    preview = companies[
        [
            "ticker",
            "esg_risk_score",
            "mean_monthly_return",
            "annualized_geometric_return",
            "annualized_volatility",
            "var_return_historical_99",
            "es_return_historical_99",
            "event_car_sp500"
        ]
    ].copy()

    for column in preview.columns:

        if column not in [
            "ticker",
            "esg_risk_score"
        ]:

            preview[column] = (
                preview[column].map(
                    lambda x: f"{x:.2%}"
                )
            )

    print(
        preview.to_string(index=False)
    )

    # --------------------------------------------------------
    # Final terminal summary.
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("CONSOLIDATED RESULTS SUMMARY")
    print("=" * 75)

    print(
        f"Companies: {len(companies)}/10"
    )

    print(
        f"Completed analytical modules: "
        f"{len(audit_summary)}/8"
    )

    print(
        f"Verified module output files: "
        f"{report['verified_module_output_files']}/44"
    )

    print(
        f"Approved analytical CSV files: "
        f"{analytical_count}"
    )

    print(
        f"Verified inter-module audit links: "
        f"{chain_checks}/7"
    )

    print(
        f"Recorded dependency checks: "
        f"{dependency_checks}"
    )

    print(
        f"Unique verified source files: "
        f"{len(SOURCE_HASHES)}"
    )

    print("-" * 75)

    print(
        f"Main regression models: "
        f"{len(registry)}/150"
    )

    print(
        f"Common-sample model fits: "
        f"{len(common_models)}/60"
    )

    print(
        f"Common-sample specifications: "
        f"{len(model_summary)}/6"
    )

    print(
        "Common-sample observations per model: 57"
    )

    print(
        f"Company master records: "
        f"{len(companies)}/10"
    )

    print(
        f"Panel selection records: "
        f"{len(panel_summary)}/2"
    )

    print(
        f"Risk method summaries: "
        f"{len(risk_summary)}/6"
    )

    print("-" * 75)

    print(
        f"Preserved methodological records: "
        f"{len(limitations)}"
    )

    print(
        f"Previous module numerical checks: "
        f"{report['previous_module_numerical_checks']}"
    )

    print(
        "Previous maximum reported numerical error: "
        f"{previous_maximum_error:.3e}"
    )

    print(
        f"Consolidation numerical checks: "
        f"{len(NUMERICAL_ERRORS)}"
    )

    print(
        f"Consolidated output files: "
        f"{len(datasets)}/9"
    )

    print(
        f"CSV read-back checks: "
        f"{len(saved_errors)}/9"
    )

    print(
        "Maximum CSV round-trip error: "
        f"{max(saved_errors):.3e}"
    )

    print(
        "Maximum consolidation numerical error: "
        f"{maximum_error:.3e}"
    )

    print(
        f"Accepted tolerance: {TOLERANCE:.1e}"
    )

    print("-" * 75)

    print("Duplicate keys: 0")
    print("Errors: 0")

    print(
        f"Warnings: {len(WARNINGS)}"
    )

    print("Consolidation completed: YES")

    print("Independent replication completed: NO")

    print("Ready for independent validation: YES")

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
            f"\nCONSOLIDATION FAILED: {error}",
            flush=True
        )

        raise
