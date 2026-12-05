import csv
import json
import re
import runpy

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"

PREVIOUS_SCRIPT = (
    ROOT / "scripts/12_financial_data_readiness.py"
)

PREVIOUS_CSV = (
    RESULTS / "financial_fact_readiness.csv"
)

PREVIOUS_AUDIT = (
    RESULTS / "financial_readiness_audit.json"
)

OUTPUT = (
    RESULTS / "financial_fact_readiness_v2.csv"
)

AUDIT = (
    RESULTS / "financial_readiness_audit_v2.json"
)

PERIOD_OUTPUT = (
    RESULTS / "annual_reporting_periods.csv"
)

REVIEW_OUTPUT = (
    RESULTS / "financial_semantic_review.csv"
)

MANIFEST = (
    ROOT / "data/raw/financial_statements/sec_manifest.json"
)

EXPECTED_ARCHIVES = 45
EXPECTED_PERIODS = 50
EXPECTED_DIAGNOSTIC_ROWS = 560


# ============================================================
# LOAD VERIFIED FUNCTIONS FROM SCRIPT 12
# ============================================================

base = runpy.run_path(
    str(PREVIOUS_SCRIPT)
)

require = base["require"]
sha256 = base["sha256"]
read_json = base["read_json"]
parse_date = base["parse_date"]

COMPANIES = base["COMPANIES"]
METRICS = base["METRICS"]
CUTOFF = base["CUTOFF"]

verify_inventory = base["verify_inventory"]
discover_sec_files = base["discover_sec_files"]
find_candidates = base["find_candidates"]

HISTORY_START = parse_date("2021-01-01")


# ============================================================
# EXTENDED US GAAP CONCEPT DISCOVERY
#
# Alternative concepts require semantic review.
# They are not automatically equivalent financial metrics.
# ============================================================

REVIEW_PATTERNS = {

    "operating_income": [
        r"OperatingIncome",
        r"OperatingProfit",
        r"OperatingLoss",
        r"IncomeLossFromContinuingOperationsBeforeIncomeTaxes",
        r"IncomeBeforeIncomeTaxes",
        r"NoninterestExpense",
        r"OperatingExpenses",
        r"CostsAndExpenses",
        r"GrossProfit",
    ],

    "total_liabilities": [
        r"^Liabilities$",
        r"^LiabilitiesCurrent$",
        r"^LiabilitiesNoncurrent$",
        r"^LiabilitiesAndStockholdersEquity$",
        r"^StockholdersEquity$",
        r"^StockholdersEquityIncluding",
        r"RedeemableNoncontrollingInterest",
        r"TemporaryEquity",
        r"^MinorityInterest$",
        r"^Assets$",
    ],

    "capex": [
        r"PaymentsToAcquireProperty",
        r"PaymentsToAcquireProductiveAssets",
        r"PaymentsToAcquireFixedAssets",
        r"PaymentsToAcquireBuildings",
        r"PaymentsToAcquireMachinery",
        r"PaymentsToAcquireRealEstate",
        r"CapitalExpenditures",
        r"CapitalAdditions",
        r"CapitalSpending",
        r"PurchasesOfProperty",
        r"ConstructionExpenditures",
        r"PaymentsForCapital",
        r"PaymentsToDevelop",
        r"PaymentsToAcquireAndDevelop",
    ],

    "revenue": [
        r"^Revenues$",
        r"^SalesRevenue",
        r"^RevenueFromContractWithCustomer",
        r"^InterestIncomeExpenseNet$",
        r"^NoninterestIncome$",
        r"^OperatingRevenue",
    ],

    "cash": [
        r"^CashAndCashEquivalents",
        r"^CashCashEquivalentsRestrictedCash",
        r"^CashAndDueFromBanks",
        r"^RestrictedCash",
    ],

    "equity": [
        r"^StockholdersEquity",
        r"^PartnersCapital",
        r"^MinorityInterest$",
        r"^TemporaryEquity",
        r"RedeemableNoncontrollingInterest",
    ],

    "net_income": [
        r"^NetIncomeLoss$",
        r"^ProfitLoss$",
        r"^NetIncomeLossAvailableToCommon",
    ],

}


# ============================================================
# OUTPUT FUNCTIONS
# ============================================================

def write_csv(path, rows, fields=None):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if fields is None:

        require(
            bool(rows),
            f"No rows for {path.name}"
        )

        fields = list(rows[0].keys())

    temporary = path.with_suffix(
        ".csv.tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(path)


def write_json(path, payload):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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


# ============================================================
# VERIFY PREVIOUS DIAGNOSTICS
# ============================================================

def verify_previous_diagnostics():

    report = read_json(
        PREVIOUS_AUDIT
    )

    require(

        report["status"]
        == "DIAGNOSTICS_COMPLETED",

        "Previous diagnostics not completed"

    )

    require(

        sha256(PREVIOUS_CSV)
        == report["output_sha256"],

        "Previous diagnostic CSV hash mismatch"

    )

    return report


# ============================================================
# INDEX ALL DOWNLOADED SEC ARCHIVES
# ============================================================

def build_archive_index():

    manifest = read_json(MANIFEST)

    archive_index = {}

    expected_ciks = {

        cik

        for ciks in COMPANIES.values()

        for cik in ciks

    }

    for item in manifest["files"]:

        filename = Path(
            urlparse(item["url"]).path
        ).name

        match = re.fullmatch(

            r"CIK(\d{10})-submissions-(\d+)\.json",

            filename,

            flags=re.IGNORECASE

        )

        if match is None:
            continue

        cik = int(match.group(1))

        require(

            cik in expected_ciks,

            f"Unexpected archive CIK: {cik}"

        )

        path = ROOT / item.get(

            "path",

            item.get("file", "")

        )

        require(

            path.is_file(),

            f"Missing downloaded archive: {path}"

        )

        require(

            sha256(path) == item["sha256"],

            f"Archive hash mismatch: {path.name}"

        )

        key = (

            cik,

            filename.lower()

        )

        require(

            key not in archive_index,

            f"Duplicate archive: {filename}"

        )

        archive_index[key] = path

    require(

        len(archive_index) == EXPECTED_ARCHIVES,

        f"Expected {EXPECTED_ARCHIVES} archives, "
        f"found {len(archive_index)}"

    )

    return archive_index


# ============================================================
# CHECK WHETHER AN ARCHIVE IS REQUIRED
#
# Corrected archive selection logic.
# Missing archives outside the required period are allowed.
# Missing archives overlapping the required period are errors.
# ============================================================

def archive_date_range(descriptor):

    filing_from = parse_date(
        descriptor["filingFrom"]
    )

    filing_to = parse_date(
        descriptor["filingTo"]
    )

    require(

        filing_from <= filing_to,

        f"Invalid archive date range: "
        f"{descriptor['name']}"

    )

    return filing_from, filing_to


def archive_is_required(descriptor):

    filing_from, filing_to = (
        archive_date_range(descriptor)
    )

    return not (

        filing_to < HISTORY_START

        or filing_from > CUTOFF

    )


# ============================================================
# LOAD COMPLETE AVAILABLE SEC FILING HISTORY
# ============================================================

def load_full_history(submissions):

    archive_index = build_archive_index()

    histories = {}

    used_archives = set()

    skipped_archives = []

    for cik, payload in submissions.items():

        sources = [

            (

                "RECENT",

                payload["filings"]["recent"]

            )

        ]

        descriptors = payload[
            "filings"
        ].get("files", [])

        for descriptor in descriptors:

            filename = descriptor["name"]

            key = (

                cik,

                filename.lower()

            )

            # ------------------------------------------------
            # CORRECTED ARCHIVE SELECTION
            # ------------------------------------------------

            if key not in archive_index:

                filing_from, filing_to = (
                    archive_date_range(
                        descriptor
                    )
                )

                if not archive_is_required(
                    descriptor
                ):

                    skipped_archives.append({

                        "cik": cik,

                        "archive": filename,

                        "filing_from": (
                            filing_from.isoformat()
                        ),

                        "filing_to": (
                            filing_to.isoformat()
                        ),

                        "reason": (
                            "OUTSIDE_REQUIRED_PERIOD"
                        ),

                    })

                    continue

                raise ValueError(

                    f"Missing required archive: "
                    f"{filename} | "
                    f"{filing_from} to {filing_to}"

                )

            # ------------------------------------------------
            # LOAD DOWNLOADED ARCHIVE
            # ------------------------------------------------

            path = archive_index[key]

            archive = read_json(path)

            sources.append(

                (filename, archive)

            )

            used_archives.add(key)

        records = {}

        for source_name, source in sources:

            required_fields = [

                "accessionNumber",

                "form",

                "reportDate",

                "filingDate",

                "primaryDocument",

            ]

            lengths = [

                len(source[field])

                for field in required_fields

            ]

            require(

                len(set(lengths)) == 1,

                f"Inconsistent SEC arrays: "
                f"{cik} / {source_name}"

            )

            for i in range(lengths[0]):

                form = source["form"][i]

                if form not in (

                    "10-K",

                    "10-K/A"

                ):

                    continue

                end = source["reportDate"][i]

                filed = source["filingDate"][i]

                accession = source[
                    "accessionNumber"
                ][i]

                if not end or not filed:
                    continue

                end_date = parse_date(end)

                filed_date = parse_date(filed)

                if not (

                    end_date.year >= 2020

                    and end_date
                    <= filed_date
                    <= CUTOFF

                ):

                    continue

                require(

                    bool(

                        re.fullmatch(

                            r"\d{10}-\d{2}-\d{6}",

                            accession

                        )

                    ),

                    f"Invalid accession: {accession}"

                )

                record = {

                    "cik": cik,

                    "accession": accession,

                    "form": form,

                    "period_end": end,

                    "filed": filed,

                    "primary_document": source[
                        "primaryDocument"
                    ][i],

                    "history_source": source_name,

                }

                if accession in records:

                    old = records[accession]

                    require(

                        all(

                            old[field] == record[field]

                            for field in (

                                "cik",

                                "form",

                                "period_end",

                                "filed",

                                "primary_document",

                            )

                        ),

                        f"Conflicting filing metadata: "
                        f"{accession}"

                    )

                else:

                    records[accession] = record

        histories[cik] = sorted(

            records.values(),

            key=lambda item: (

                item["period_end"],

                item["filed"],

                item["accession"],

            )

        )

    require(

        used_archives == set(archive_index),

        "Some downloaded archives were not inspected"

    )

    return (

        histories,

        len(used_archives),

        skipped_archives

    )


# ============================================================
# IDENTIFY LAST FIVE AVAILABLE ANNUAL PERIODS
# ============================================================

def identify_periods(
    ticker,
    ciks,
    histories
):

    filings = [

        item

        for cik in ciks

        for item in histories[cik]

    ]

    # Form 10-K/A does not independently establish
    # a new annual reporting period.

    periods = sorted({

        parse_date(
            item["period_end"]
        )

        for item in filings

        if item["form"] == "10-K"

    })

    selected = periods[-5:]

    period_rows = []

    for period in selected:

        end = period.isoformat()

        annual_filings = [

            item

            for item in filings

            if item["period_end"] == end

        ]

        original_filings = [

            item

            for item in annual_filings

            if item["form"] == "10-K"

        ]

        require(

            bool(original_filings),

            f"{ticker}: missing original 10-K"

        )

        original = min(

            original_filings,

            key=lambda item: (

                item["filed"],

                item["accession"]

            )

        )

        cik = original["cik"]

        accession = original["accession"]

        filing_url = (

            "https://www.sec.gov/Archives/edgar/data/"

            f"{cik}/"

            f"{accession.replace('-', '')}/"

            f"{original['primary_document']}"

        )

        period_rows.append({

            "ticker": ticker,

            "fiscal_period_end": end,

            "original_filing_date": original["filed"],

            "original_accession": accession,

            "original_cik": cik,

            "history_source": original[
                "history_source"
            ],

            "filing_url": filing_url,

            "annual_filing_count": len(
                annual_filings
            ),

            "filings_json": json.dumps(

                annual_filings,

                ensure_ascii=False

            ),

        })

    return selected, period_rows


# ============================================================
# DISCOVER ALTERNATIVE US GAAP CONCEPTS
# ============================================================

def discover_alternative_tags(
    facts,
    ciks,
    metric,
    original_tags,
    unit
):

    patterns = REVIEW_PATTERNS.get(

        metric,

        []

    )

    if not patterns:
        return []

    matched = set()

    for cik in ciks:

        gaap = facts[cik]["facts"].get(

            "us-gaap",

            {}

        )

        for tag, concept in gaap.items():

            if tag in original_tags:
                continue

            if unit not in concept.get(

                "units",

                {}

            ):

                continue

            if any(

                re.search(

                    pattern,

                    tag,

                    re.IGNORECASE

                )

                for pattern in patterns

            ):

                matched.add(tag)

    return sorted(matched)


# ============================================================
# LINK FACTS TO VERIFIED SEC FILINGS
# ============================================================

def link_candidates(
    candidates,
    filing_lookup,
    original_accession
):

    verified = []

    unlinked = []

    for item in candidates:

        key = (

            item["cik"],

            item["accession"]

        )

        filing = filing_lookup.get(key)

        if filing is None:

            copy = dict(item)

            copy["unlinked_reason"] = (
                "ACCESSION_NOT_FOUND"
            )

            unlinked.append(copy)

            continue

        if filing["filed"] != item["filed"]:

            copy = dict(item)

            copy["unlinked_reason"] = (
                "FILING_DATE_MISMATCH"
            )

            unlinked.append(copy)

            continue

        if filing["form"] not in (

            "10-K",

            "10-K/A"

        ):

            copy = dict(item)

            copy["unlinked_reason"] = (
                "INVALID_FILING_FORM"
            )

            unlinked.append(copy)

            continue

        copy = dict(item)

        copy["filing_form"] = filing["form"]

        copy["filing_period_end"] = (
            filing["period_end"]
        )

        copy["is_original_annual_filing"] = (

            item["accession"]
            == original_accession

        )

        copy["filing_history_source"] = (
            filing["history_source"]
        )

        verified.append(copy)

    return verified, unlinked


# ============================================================
# PROCESS SINGLE COMPANY
# ============================================================

def process_company(
    ticker,
    ciks,
    facts,
    histories
):

    periods, period_rows = identify_periods(

        ticker,

        ciks,

        histories

    )

    period_lookup = {

        row["fiscal_period_end"]: row

        for row in period_rows

    }

    filing_lookup = {

        (cik, item["accession"]): item

        for cik in ciks

        for item in histories[cik]

    }

    metrics = {

        name: config

        for name, config in METRICS.items()

        if (

            ticker == "JPM"

            or name not in (

                "net_interest_income",

                "noninterest_income"

            )

        )

    }

    rows = []

    reviews = []

    for metric, config in metrics.items():

        unit, period_type, tags = config

        alternative_tags = (

            discover_alternative_tags(

                facts,

                ciks,

                metric,

                tags,

                unit

            )

        )

        for period in periods:

            period_info = period_lookup[

                period.isoformat()

            ]

            # ------------------------------------------------
            # DIRECT FINANCIAL FACT CANDIDATES
            # ------------------------------------------------

            direct_raw = find_candidates(

                facts,

                ciks,

                tags,

                unit,

                period_type,

                period

            )

            # ------------------------------------------------
            # ALTERNATIVE CONCEPT CANDIDATES
            # ------------------------------------------------

            alternative_raw = find_candidates(

                facts,

                ciks,

                alternative_tags,

                unit,

                period_type,

                period

            )

            # ------------------------------------------------
            # VALIDATE ACCESSION AND FILING DATE
            # ------------------------------------------------

            direct, unlinked_direct = (

                link_candidates(

                    direct_raw,

                    filing_lookup,

                    period_info[
                        "original_accession"
                    ]

                )

            )

            alternative, unlinked_alternative = (

                link_candidates(

                    alternative_raw,

                    filing_lookup,

                    period_info[
                        "original_accession"
                    ]

                )

            )

            direct_values = {

                item["value"]

                for item in direct

            }

            direct_tags = sorted({

                item["tag"]

                for item in direct

            })

            alternative_found = sorted({

                item["tag"]

                for item in alternative

            })

            # ------------------------------------------------
            # DIAGNOSTIC CLASSIFICATION
            # ------------------------------------------------

            if len(direct_values) > 1:

                status = (
                    "MULTIPLE_DIRECT_VALUES"
                )

            elif direct:

                status = (
                    "DIRECT_CANDIDATES_FOUND"
                )

            elif alternative:

                status = (
                    "ALTERNATIVE_REVIEW_REQUIRED"
                )

            else:

                status = (
                    "NO_CANDIDATES"
                )

            unlinked = (

                unlinked_direct

                + unlinked_alternative

            )

            review_required = (

                status != "DIRECT_CANDIDATES_FOUND"

                or len(direct_tags) > 1

                or bool(unlinked)

            )

            row = {

                "ticker": ticker,

                "fiscal_period_end": (
                    period.isoformat()
                ),

                "metric": metric,

                "unit": unit,

                "period_type": period_type,

                "original_accession": period_info[
                    "original_accession"
                ],

                "direct_candidate_count": len(
                    direct
                ),

                "distinct_direct_value_count": len(
                    direct_values
                ),

                "direct_tags": "|".join(
                    direct_tags
                ),

                "alternative_candidate_count": len(
                    alternative
                ),

                "alternative_tags": "|".join(
                    alternative_found
                ),

                "unlinked_candidate_count": len(
                    unlinked
                ),

                "status": status,

                "review_required": int(
                    review_required
                ),

                "direct_candidates_json": json.dumps(

                    direct,

                    ensure_ascii=False

                ),

                "alternative_candidates_json": json.dumps(

                    alternative,

                    ensure_ascii=False

                ),

                "unlinked_candidates_json": json.dumps(

                    unlinked,

                    ensure_ascii=False

                ),

            }

            rows.append(row)

            if review_required:

                reviews.append(
                    row.copy()
                )

    counts = Counter(

        row["status"]

        for row in rows

    )

    company_result = {

        "ticker": ticker,

        "annual_periods": [

            period.isoformat()

            for period in periods

        ],

        "periods_available": len(periods),

        "diagnostic_rows": len(rows),

        "direct_metric_periods": (

            counts["DIRECT_CANDIDATES_FOUND"]

            + counts["MULTIPLE_DIRECT_VALUES"]

        ),

        "multiple_value_periods": counts[
            "MULTIPLE_DIRECT_VALUES"
        ],

        "alternative_review_periods": counts[
            "ALTERNATIVE_REVIEW_REQUIRED"
        ],

        "missing_metric_periods": counts[
            "NO_CANDIDATES"
        ],

        "semantic_review_rows": len(
            reviews
        ),

        "unlinked_candidates": sum(

            row["unlinked_candidate_count"]

            for row in rows

        ),

    }

    return (

        rows,

        period_rows,

        reviews,

        company_result

    )


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 75)

    print("FINANCIAL ANALYSIS PROJECT")

    print("EXTENDED FINANCIAL DATA READINESS")

    print("VERSION 2 - CORRECTED ARCHIVE SELECTION")

    print("=" * 75)

    # ========================================================
    # VERIFY PREVIOUS STAGES
    # ========================================================

    previous = verify_previous_diagnostics()

    global_report, checked = verify_inventory()

    print(
        f"Verified inventory files: {checked}"
    )

    facts, submissions = discover_sec_files()

    print(
        f"CompanyFacts: {len(facts)}/11"
    )

    print(
        f"Submissions: {len(submissions)}/11"
    )

    # ========================================================
    # LOAD ARCHIVES
    # ========================================================

    (

        histories,

        archive_count,

        skipped_archives

    ) = load_full_history(

        submissions

    )

    print(

        f"Archives inspected: "
        f"{archive_count}/{EXPECTED_ARCHIVES}"

    )

    print(

        "Historical archives skipped outside "
        f"required period: {len(skipped_archives)}"

    )

    print(
        "Missing required archives: 0"
    )

    # ========================================================
    # PROCESS ALL COMPANIES
    # ========================================================

    rows = []

    annual_rows = []

    semantic_rows = []

    company_results = []

    warnings = []

    for ticker, ciks in COMPANIES.items():

        print(f"\n{ticker}")

        (

            company_rows,

            company_periods,

            company_reviews,

            result

        ) = process_company(

            ticker,

            ciks,

            facts,

            histories

        )

        rows.extend(
            company_rows
        )

        annual_rows.extend(
            company_periods
        )

        semantic_rows.extend(
            company_reviews
        )

        company_results.append(
            result
        )

        if result["periods_available"] < 5:

            warnings.append(

                f"{ticker}: fewer than five "
                "annual reporting periods"

            )

        selected_dates = result[
            "annual_periods"
        ]

        for earlier, later in zip(

            selected_dates,

            selected_dates[1:]

        ):

            difference = (

                parse_date(later)

                - parse_date(earlier)

            ).days

            if not 330 <= difference <= 385:

                warnings.append(

                    f"{ticker}: unusual annual "
                    f"period interval: {earlier} "
                    f"to {later} ({difference} days)"

                )

        print(

            "  Annual periods:",

            selected_dates

        )

        print(

            "  Direct metric-periods: "

            f"{result['direct_metric_periods']}"

        )

        print(

            "  Alternative review periods: "

            f"{result['alternative_review_periods']}"

        )

        print(

            "  Multiple direct values: "

            f"{result['multiple_value_periods']}"

        )

        print(

            "  No candidates: "

            f"{result['missing_metric_periods']}"

        )

        print(

            "  Unlinked candidates: "

            f"{result['unlinked_candidates']}"

        )

    # ========================================================
    # STRUCTURAL VALIDATION
    # ========================================================

    require(

        bool(rows),

        "No diagnostic rows"

    )

    require(

        len(company_results) == 10,

        "Incomplete company results"

    )

    keys = [

        (

            row["ticker"],

            row["fiscal_period_end"],

            row["metric"]

        )

        for row in rows

    ]

    require(

        len(keys) == len(set(keys)),

        "Duplicate diagnostic rows"

    )

    period_keys = [

        (

            row["ticker"],

            row["fiscal_period_end"]

        )

        for row in annual_rows

    ]

    require(

        len(period_keys)
        == len(set(period_keys)),

        "Duplicate annual periods"

    )

    counts = Counter(

        row["status"]

        for row in rows

    )

    complete_companies = sum(

        item["periods_available"] == 5

        for item in company_results

    )

    direct_count = (

        counts["DIRECT_CANDIDATES_FOUND"]

        + counts["MULTIPLE_DIRECT_VALUES"]

    )

    alternative_count = counts[
        "ALTERNATIVE_REVIEW_REQUIRED"
    ]

    missing_count = counts[
        "NO_CANDIDATES"
    ]

    multiple_count = counts[
        "MULTIPLE_DIRECT_VALUES"
    ]

    unlinked_count = sum(

        row["unlinked_candidate_count"]

        for row in rows

    )

    # ========================================================
    # COMPLETENESS CONTROLS
    # ========================================================

    if complete_companies != 10:

        warnings.append(

            "Five annual periods not identified "
            "for every company"

        )

    if len(annual_rows) != EXPECTED_PERIODS:

        warnings.append(

            f"Expected {EXPECTED_PERIODS} annual "
            f"periods, found {len(annual_rows)}"

        )

    if len(rows) != EXPECTED_DIAGNOSTIC_ROWS:

        warnings.append(

            f"Expected {EXPECTED_DIAGNOSTIC_ROWS} "
            f"diagnostic rows, found {len(rows)}"

        )

    if missing_count:

        warnings.append(

            f"{missing_count} metric-periods "
            "without candidates"

        )

    if alternative_count:

        warnings.append(

            f"{alternative_count} metric-periods "
            "require alternative concept review"

        )

    if multiple_count:

        warnings.append(

            f"{multiple_count} metric-periods "
            "have multiple direct values"

        )

    if unlinked_count:

        warnings.append(

            f"{unlinked_count} candidates "
            "could not be linked to filing history"

        )

    require(

        direct_count
        + alternative_count
        + missing_count
        == len(rows),

        "Inconsistent diagnostic classification"

    )

    # ========================================================
    # COMPLETENESS METRICS
    # ========================================================

    period_completeness = (

        len(annual_rows)
        / EXPECTED_PERIODS
        * 100

    )

    direct_completeness = (

        direct_count
        / EXPECTED_DIAGNOSTIC_ROWS
        * 100

    )

    candidate_completeness = (

        (

            direct_count

            + alternative_count

        )

        / EXPECTED_DIAGNOSTIC_ROWS

        * 100

    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    write_csv(

        OUTPUT,

        rows

    )

    write_csv(

        PERIOD_OUTPUT,

        annual_rows

    )

    write_csv(

        REVIEW_OUTPUT,

        semantic_rows,

        fields=list(rows[0].keys())

    )

    status = (

        "DIAGNOSTICS_COMPLETED_WITH_WARNINGS"

        if warnings

        else "DIAGNOSTICS_COMPLETED"

    )

    # ========================================================
    # FINAL AUDIT REPORT
    # ========================================================

    report = {

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "script_version": "2.0",

        "status": status,

        "analysis_cutoff": CUTOFF.isoformat(),

        "required_history_start": (
            HISTORY_START.isoformat()
        ),

        "verified_inventory_files": checked,

        "global_warning_count": global_report[
            "warning_count"
        ],

        "companyfacts_files": len(facts),

        "submission_files": len(submissions),

        "archives_inspected": archive_count,

        "expected_archives": EXPECTED_ARCHIVES,

        "archives_skipped_outside_period": len(
            skipped_archives
        ),

        "skipped_archive_details": (
            skipped_archives
        ),

        "missing_required_archives": 0,

        "companies": len(company_results),

        "companies_with_five_periods": (
            complete_companies
        ),

        "annual_periods": len(annual_rows),

        "expected_annual_periods": (
            EXPECTED_PERIODS
        ),

        "annual_period_completeness_pct": (
            period_completeness
        ),

        "diagnostic_rows": len(rows),

        "expected_diagnostic_rows": (
            EXPECTED_DIAGNOSTIC_ROWS
        ),

        "direct_metric_periods": direct_count,

        "direct_completeness_pct": (
            direct_completeness
        ),

        "candidate_completeness_pct": (
            candidate_completeness
        ),

        "alternative_review_periods": (
            alternative_count
        ),

        "missing_metric_periods": missing_count,

        "multiple_direct_value_periods": (
            multiple_count
        ),

        "semantic_review_rows": len(
            semantic_rows
        ),

        "unlinked_candidates": unlinked_count,

        "previous_diagnostics": {

            "diagnostic_rows": previous[
                "diagnostic_rows"
            ],

            "available_metric_periods": previous[
                "available_metric_periods"
            ],

            "missing_metric_periods": previous[
                "missing_metric_periods"
            ],

            "companies_with_five_periods": previous[
                "companies_with_five_periods"
            ],

        },

        "warnings": warnings,

        "warning_count": len(warnings),

        "financial_values_selected": False,

        "financial_values_derived": False,

        "output_sha256": {

            path.relative_to(ROOT).as_posix():

                sha256(path)

            for path in [

                OUTPUT,

                PERIOD_OUTPUT,

                REVIEW_OUTPUT,

            ]

        },

        "company_results": company_results,

        "methodological_notes": [

            "Downloaded SEC archives are verified "
            "against original SHA-256 hashes.",

            "Missing archives outside the required "
            "filing period are intentionally skipped.",

            "Missing archives overlapping the required "
            "filing period generate an error.",

            "Original annual reporting periods "
            "are identified using Form 10-K.",

            "Form 10-K/A is supplementary evidence.",

            "Only filings available at the "
            "analysis cutoff are considered.",

            "Alternative concepts are not "
            "automatically equivalent metrics.",

            "Direct candidate availability does not "
            "establish semantic equivalence.",

            "No missing values were imputed.",

            "No final financial values "
            "were selected.",

        ],

    }

    write_json(

        AUDIT,

        report

    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 75)

    print(

        "EXTENDED FINANCIAL READINESS SUMMARY"

    )

    print("=" * 75)

    print(

        f"Companies: {len(company_results)}/10"

    )

    print(

        f"Companies with five annual periods: "
        f"{complete_companies}/10"

    )

    print(

        f"Annual periods: "
        f"{len(annual_rows)}/{EXPECTED_PERIODS}"

    )

    print(

        f"Annual period completeness: "
        f"{period_completeness:.2f}%"

    )

    print(

        f"Verified inventory files: {checked}"

    )

    print(

        f"Archives inspected: "
        f"{archive_count}/{EXPECTED_ARCHIVES}"

    )

    print(

        f"Historical archives skipped: "
        f"{len(skipped_archives)}"

    )

    print(

        "Missing required archives: 0"

    )

    print(

        f"Diagnostic rows: "
        f"{len(rows)}/{EXPECTED_DIAGNOSTIC_ROWS}"

    )

    print(

        f"Direct metric-periods: {direct_count}"

    )

    print(

        f"Direct completeness: "
        f"{direct_completeness:.2f}%"

    )

    print(

        f"Alternative review periods: "
        f"{alternative_count}"

    )

    print(

        f"Candidate completeness: "
        f"{candidate_completeness:.2f}%"

    )

    print(

        f"Multiple direct values: {multiple_count}"

    )

    print(

        f"Missing metric-periods: {missing_count}"

    )

    print(

        f"Semantic review rows: {len(semantic_rows)}"

    )

    print(

        f"Unlinked candidates: {unlinked_count}"

    )

    print(

        f"Warnings: {len(warnings)}"

    )

    print(

        "Financial values selected: NO"

    )

    print(

        f"Status: {status}"

    )

    if warnings:

        print("\nWarnings:")

        for warning in warnings:

            print(f"  - {warning}")

    print("\nGenerated files:")

    for path in [

        OUTPUT,

        PERIOD_OUTPUT,

        REVIEW_OUTPUT,

        AUDIT,

    ]:

        print(path)

    print("=" * 75)

    return 0


if __name__ == "__main__":

    raise SystemExit(main())