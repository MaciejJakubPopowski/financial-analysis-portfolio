import csv
import json
import hashlib

from datetime import date, datetime, timezone
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/raw/financial_statements"

RESULTS = ROOT / "results"

GLOBAL_AUDIT = RESULTS / "global_data_audit.json"

INVENTORY = RESULTS / "global_data_inventory.csv"

OUTPUT = RESULTS / "financial_fact_readiness.csv"

AUDIT = RESULTS / "financial_readiness_audit.json"

CUTOFF = date(2026, 10, 31)

COMPANIES = {
    "AAPL": [320193],
    "JPM": [19617],
    "XOM": [34088, 2115436],
    "JNJ": [200406],
    "WMT": [104169],
    "AMZN": [1018724],
    "CAT": [18230],
    "GOOGL": [1652044],
    "NEE": [753308],
    "NEM": [1164727],
}


# ============================================================
# CANDIDATE US GAAP TAGS
# ============================================================

METRICS = {

    "revenue": (
        "USD", "duration",
        [
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
        ]
    ),

    "net_interest_income": (
        "USD", "duration",
        ["InterestIncomeExpenseNet"]
    ),

    "noninterest_income": (
        "USD", "duration",
        ["NoninterestIncome"]
    ),

    "operating_income": (
        "USD", "duration",
        ["OperatingIncomeLoss"]
    ),

    "net_income": (
        "USD", "duration",
        [
            "NetIncomeLoss",
            "ProfitLoss",
        ]
    ),

    "total_assets": (
        "USD", "instant",
        ["Assets"]
    ),

    "total_liabilities": (
        "USD", "instant",
        ["Liabilities"]
    ),

    "equity": (
        "USD", "instant",
        [
            "StockholdersEquity",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        ]
    ),

    "cash": (
        "USD", "instant",
        [
            "CashAndCashEquivalentsAtCarryingValue",
            "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        ]
    ),

    "operating_cash_flow": (
        "USD", "duration",
        [
            "NetCashProvidedByUsedInOperatingActivities"
        ]
    ),

    "capex": (
        "USD", "duration",
        [
            "PaymentsToAcquirePropertyPlantAndEquipment",
            "PaymentsToAcquireProductiveAssets",
        ]
    ),

    "eps_basic": (
        "USD/shares", "duration",
        ["EarningsPerShareBasic"]
    ),

    "eps_diluted": (
        "USD/shares", "duration",
        ["EarningsPerShareDiluted"]
    ),

}


# ============================================================
# HELPERS
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def parse_date(value):

    return date.fromisoformat(value)


# ============================================================
# VERIFY GLOBAL AUDIT AND FILE INVENTORY
# ============================================================

def verify_inventory():

    report = read_json(GLOBAL_AUDIT)

    require(
        report["status"] in (
            "PASS",
            "PASS_WITH_WARNINGS"
        ),
        "Global audit failed"
    )

    require(
        report["failed_modules"] == 0,
        "Global audit contains failed modules"
    )

    require(
        sha256(INVENTORY)
        == report["inventory_sha256"],
        "Inventory SHA-256 mismatch"
    )

    with INVENTORY.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    require(
        len(rows) == report["registered_files"],
        "Inventory row count mismatch"
    )

    require(
        len({row["file"] for row in rows})
        == len(rows),
        "Duplicate inventory paths"
    )

    for row in rows:

        path = ROOT / row["file"]

        require(
            path.is_file(),
            f"Missing file: {row['file']}"
        )

        require(
            sha256(path) == row["sha256"],
            f"Modified file: {row['file']}"
        )

    return report, len(rows)


# ============================================================
# LOAD SEC COMPANYFACTS AND SUBMISSIONS
# ============================================================

def discover_sec_files():

    facts = {}
    submissions = {}

    expected_ciks = {
        cik
        for ciks in COMPANIES.values()
        for cik in ciks
    }

    manifest = read_json(
        SOURCE / "sec_manifest.json"
    )

    for item in manifest["files"]:

        path = ROOT / item.get(
            "path",
            item.get("file", "")
        )

        require(
            sha256(path) == item["sha256"],
            f"SEC SHA-256 mismatch: {path.name}"
        )

        payload = read_json(path)

        if "cik" not in payload:
            continue

        cik = int(payload["cik"])

        if cik not in expected_ciks:
            continue

        if "facts" in payload:

            require(
                cik not in facts,
                f"Duplicate CompanyFacts: {cik}"
            )

            facts[cik] = payload

        elif "filings" in payload:

            require(
                cik not in submissions,
                f"Duplicate Submissions: {cik}"
            )

            submissions[cik] = payload

    require(
        set(facts) == expected_ciks,
        "Incomplete CompanyFacts"
    )

    require(
        set(submissions) == expected_ciks,
        "Incomplete Submissions"
    )

    return facts, submissions


# ============================================================
# IDENTIFY ANNUAL REPORTING PERIODS
# ============================================================

def annual_periods(ciks, submissions):

    periods = set()

    for cik in ciks:

        recent = submissions[cik]["filings"]["recent"]

        forms = recent["form"]
        report_dates = recent["reportDate"]
        filing_dates = recent["filingDate"]

        require(
            len(forms)
            == len(report_dates)
            == len(filing_dates),
            f"Invalid SEC arrays: {cik}"
        )

        for form, end, filed in zip(
            forms,
            report_dates,
            filing_dates
        ):

            if form not in ("10-K", "10-K/A"):
                continue

            if not end or not filed:
                continue

            end_date = parse_date(end)
            filed_date = parse_date(filed)

            if (
                end_date.year >= 2020
                and end_date <= filed_date <= CUTOFF
            ):

                periods.add(end_date)

    return sorted(periods)


# ============================================================
# FIND FINANCIAL FACT CANDIDATES
# ============================================================

def find_candidates(
    facts,
    ciks,
    tags,
    unit,
    period_type,
    period_end
):

    candidates = []

    for cik in ciks:

        gaap = facts[cik]["facts"].get(
            "us-gaap", {}
        )

        for tag in tags:

            concept = gaap.get(tag, {})

            entries = concept.get(
                "units", {}
            ).get(unit, [])

            for entry in entries:

                if entry.get("form") not in (
                    "10-K",
                    "10-K/A"
                ):
                    continue

                if entry.get("end") != (
                    period_end.isoformat()
                ):
                    continue

                if not entry.get("filed"):
                    continue

                filed = parse_date(
                    entry["filed"]
                )

                if not period_end <= filed <= CUTOFF:
                    continue

                start = entry.get("start")

                if period_type == "duration":

                    if not start:
                        continue

                    duration = (
                        period_end - parse_date(start)
                    ).days + 1

                    if not 330 <= duration <= 385:
                        continue

                elif start:

                    continue

                if entry.get("val") is None:
                    continue

                candidates.append({
                    "cik": cik,
                    "tag": tag,
                    "value": entry["val"],
                    "start": start,
                    "end": entry["end"],
                    "filed": entry["filed"],
                    "accession": entry.get(
                        "accn", ""
                    ),
                    "label": concept.get(
                        "label", ""
                    ),
                })

    return candidates


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 75)
    print("FINANCIAL ANALYSIS PROJECT")
    print("FINANCIAL DATA READINESS AUDIT")
    print("=" * 75)

    global_report, checked = verify_inventory()

    print(
        f"Inventory verified: {checked}/{checked}"
    )

    facts, submissions = discover_sec_files()

    print(
        f"CompanyFacts: {len(facts)}/11"
    )

    print(
        f"Submissions: {len(submissions)}/11"
    )

    rows = []
    company_results = []
    warnings = []

    for ticker, ciks in COMPANIES.items():

        print(f"\n{ticker}")

        all_periods = annual_periods(
            ciks,
            submissions
        )

        selected_periods = all_periods[-5:]

        print(
            "Annual periods:",
            [p.isoformat() for p in selected_periods]
        )

        if len(selected_periods) < 5:

            warnings.append(
                f"{ticker}: fewer than five annual "
                "periods in recent submissions"
            )

        available = 0
        missing = 0

        applicable_metrics = {

            metric: configuration

            for metric, configuration in METRICS.items()

            if (
                ticker == "JPM"
                or metric not in (
                    "net_interest_income",
                    "noninterest_income"
                )
            )

        }

        for metric, configuration in (
            applicable_metrics.items()
        ):

            unit, period_type, tags = configuration

            for period in selected_periods:

                candidates = find_candidates(
                    facts,
                    ciks,
                    tags,
                    unit,
                    period_type,
                    period
                )

                distinct_tags = sorted({
                    item["tag"]
                    for item in candidates
                })

                distinct_values = {
                    item["value"]
                    for item in candidates
                }

                status = (
                    "CANDIDATES_FOUND"
                    if candidates
                    else "NO_CANDIDATES"
                )

                if candidates:
                    available += 1
                else:
                    missing += 1

                rows.append({
                    "ticker": ticker,
                    "fiscal_period_end": (
                        period.isoformat()
                    ),
                    "metric": metric,
                    "unit": unit,
                    "period_type": period_type,
                    "candidate_count": len(
                        candidates
                    ),
                    "distinct_value_count": len(
                        distinct_values
                    ),
                    "available_tags": "|".join(
                        distinct_tags
                    ),
                    "available_ciks": "|".join(
                        sorted({
                            str(item["cik"])
                            for item in candidates
                        })
                    ),
                    "status": status,
                    "candidates_json": json.dumps(
                        candidates,
                        ensure_ascii=False
                    ),
                })

        company_results.append({
            "ticker": ticker,
            "annual_periods": [
                p.isoformat()
                for p in selected_periods
            ],
            "periods_available": len(
                selected_periods
            ),
            "available_metric_periods": available,
            "missing_metric_periods": missing,
        })

        print(
            f"  Available metric-periods: {available}"
        )

        print(
            f"  Missing metric-periods: {missing}"
        )

    require(
        bool(rows),
        "No financial diagnostic rows"
    )

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)

    available_count = sum(
        row["status"] == "CANDIDATES_FOUND"
        for row in rows
    )

    missing_count = len(rows) - available_count

    complete_periods = sum(
        item["periods_available"] == 5
        for item in company_results
    )

    report = {

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "status": (
            "DIAGNOSTICS_COMPLETED"
        ),

        "analysis_cutoff": CUTOFF.isoformat(),

        "verified_inventory_files": checked,

        "global_warning_count": (
            global_report["warning_count"]
        ),

        "companyfacts_files": len(facts),

        "submission_files": len(submissions),

        "companies": len(company_results),

        "companies_with_five_periods": (
            complete_periods
        ),

        "diagnostic_rows": len(rows),

        "available_metric_periods": (
            available_count
        ),

        "missing_metric_periods": (
            missing_count
        ),

        "warnings": warnings,

        "company_results": company_results,

        "output_file": OUTPUT.relative_to(
            ROOT
        ).as_posix(),

        "output_sha256": sha256(OUTPUT),

        "financial_values_selected": False,

    }

    AUDIT.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 75)
    print("FINANCIAL DATA READINESS SUMMARY")
    print("=" * 75)

    print(
        f"Companies: {len(company_results)}/10"
    )

    print(
        f"Companies with five annual periods: "
        f"{complete_periods}/10"
    )

    print(
        f"Verified inventory files: {checked}"
    )

    print(
        f"Diagnostic rows: {len(rows)}"
    )

    print(
        f"Available metric-periods: {available_count}"
    )

    print(
        f"Missing metric-periods: {missing_count}"
    )

    print(
        f"Warnings: {len(warnings)}"
    )

    print(
        "Financial values selected: NO"
    )

    print(
        "Status: DIAGNOSTICS_COMPLETED"
    )

    print(f"\nDiagnostic CSV: {OUTPUT}")
    print(f"Audit report: {AUDIT}")

    print("=" * 75)


if __name__ == "__main__":

    main()