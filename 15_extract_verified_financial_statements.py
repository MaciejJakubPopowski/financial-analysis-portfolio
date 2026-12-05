import csv
import hashlib
import json
import re

from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"
PROCESSED = ROOT / "data/processed"

CUTOFF = "2026-10-31"

D = Decimal


# ============================================================
# VERIFIED PRIMARY FINANCIAL STATEMENT TABLES
#
# Tuple:
# Income Statement, Balance Sheet, Cash Flow Statement
#
# Fiscal periods are ordered chronologically.
# ============================================================

TABLES = {

    "AAPL": [(23, 25, 27)] * 5,

    "AMZN": [
        (37, 39, 36),
        (37, 39, 36),
        (38, 40, 37),
        (38, 40, 37),
        (36, 38, 35),
    ],

    "CAT": [
        (44, 48, 53),
        (40, 44, 49),
        (40, 44, 49),
        (42, 46, 51),
        (42, 46, 51),
    ],

    "GOOGL": [
        (82, 80, 88),
        (80, 78, 86),
        (84, 82, 90),
        (85, 83, 91),
        (80, 78, 86),
    ],

    "JNJ": [
        (72, 70, 79),
        (70, 68, 77),
        (76, 74, 82),
        (78, 76, 84),
        (76, 74, 82),
    ],

    "JPM": [
        (330, 334, 339),
        (331, 335, 340),
        (337, 341, 346),
        (337, 341, 346),
        (329, 333, 338),
    ],

    "NEE": [
        (40, 42, 43),
        (37, 39, 40),
        (37, 39, 40),
        (36, 38, 39),
        (35, 37, 38),
    ],

    "NEM": [
        (96, 100, 98),
        (101, 103, 104),
        (102, 104, 105),
        (103, 105, 106),
        (95, 97, 98),
    ],

    "WMT": [(50, 52, 54)] * 4 + [
        (47, 49, 51)
    ],

    "XOM": [
        (54, 56, 57),
        (109, 111, 112),
        (109, 111, 112),
        (111, 113, 114),
        (174, 178, 180),
    ],

}


# ============================================================
# FINANCIAL CONCEPTS
# ============================================================

REV = (
    "RevenueFromContractWithCustomer"
    "ExcludingAssessedTax"
)

TOTAL_EQUITY = (
    "StockholdersEquityIncluding"
    "PortionAttributableToNoncontrollingInterest"
)

REDEEMABLE = (
    "RedeemableNoncontrollingInterest"
    "EquityCarryingAmount"
)

OCF = (
    "NetCashProvidedByUsedInOperatingActivities"
)

CAPEX = (
    "PaymentsToAcquirePropertyPlantAndEquipment"
)

EPS = {
    "eps_basic": "EarningsPerShareBasic",
    "eps_diluted": "EarningsPerShareDiluted",
}

CORE = [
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
    "eps_diluted",
]


# ============================================================
# GENERAL HELPERS
# ============================================================

def check(ok, msg):

    if not ok:
        raise ValueError(msg)


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(
            csv.DictReader(file)
        )


def write_csv(path, rows):

    temporary = path.with_suffix(
        ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    temporary.replace(path)


def write_json(path, obj):

    temporary = path.with_suffix(
        ".tmp"
    )

    temporary.write_text(

        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            default=str
        ),

        encoding="utf-8"

    )

    temporary.replace(path)


def xmltext(text, key):

    match = re.search(

        r"<(?:[\w.-]+:)?"
        + key
        + r"\b[^>]*>([^<]+)</",

        text,

        re.I

    )

    return (
        match.group(1).strip()
        if match
        else ""
    )


def local(value):

    return value.split(":")[-1].lower()


# ============================================================
# EXTRACT AND VALIDATE INLINE XBRL FACTS
# ============================================================

def collect(evidence, table, end, cik):

    result = defaultdict(list)

    for number, row in enumerate(
        table["rows"],
        1
    ):

        label = " ".join(
            cell["text"]
            for cell in row
            if cell["text"]
        )

        for cell in row:

            for fact in cell["facts"]:

                context = evidence["contexts"].get(
                    fact["context_ref"],
                    ""
                )

                identifier = xmltext(
                    context,
                    "identifier"
                )

                if (
                    not identifier.isdigit()
                    or int(identifier) != int(cik)
                ):
                    continue

                start = xmltext(
                    context,
                    "startdate"
                )

                finish = xmltext(
                    context,
                    "enddate"
                )

                instant = xmltext(
                    context,
                    "instant"
                )

                if (finish or instant) != end:
                    continue

                if start:

                    duration = (
                        date.fromisoformat(end)
                        - date.fromisoformat(start)
                    ).days + 1

                    if not 330 <= duration <= 385:
                        continue

                # --------------------------------------------
                # DIMENSIONAL CONTEXT VALIDATION
                # --------------------------------------------

                members = re.findall(

                    r"<(?:[\w.-]+:)?"
                    r"explicitmember\b[^>]*>"
                    r"([^<]+)</",

                    context,

                    re.I

                )

                dimensional = bool(
                    re.search(

                        r"<(?:[\w.-]+:)?"
                        r"(?:segment|scenario|"
                        r"typedmember|explicitmember)\b",

                        context,

                        re.I

                    )
                )

                if dimensional:

                    # Two explicitly inspected exceptions
                    # from the consolidated income statements.

                    googl_exception = (

                        evidence["ticker"] == "GOOGL"

                        and members == [
                            "us-gaap:SalesMember"
                        ]

                        and local(fact["name"])
                        == REV.lower()

                        and label.lower().startswith(
                            "revenues"
                        )

                    )

                    xom_exception = (

                        evidence["ticker"] == "XOM"

                        and members == [
                            "xom:SalesAndOtherOperatingRevenueMember"
                        ]

                        and local(fact["name"])
                        == "revenues"

                        and label.lower().startswith(
                            "sales and other operating revenue"
                        )

                    )

                    if not (
                        googl_exception
                        or xom_exception
                    ):
                        continue

                # --------------------------------------------
                # UNIT VALIDATION
                # --------------------------------------------

                unit_xml = evidence["units"].get(

                    fact["unit_ref"],

                    ""

                ).lower()

                if "iso4217:usd" not in unit_xml:
                    continue

                unit = (

                    "USD/shares"

                    if "shares" in unit_xml

                    else "USD"

                )

                # --------------------------------------------
                # NUMERICAL TRANSFORMATION
                # --------------------------------------------

                text = re.sub(
                    r"[\s,]",
                    "",
                    fact["displayed_value"]
                )

                fmt = fact["format"].lower()

                if fmt.endswith("fixed-zero"):

                    value = D(0)

                elif (

                    fmt in (
                        "",
                        "ixt:num-dot-decimal"
                    )

                    and re.fullmatch(
                        r"\d+(?:\.\d+)?",
                        text
                    )

                ):

                    value = D(text)

                else:

                    continue

                check(

                    fact["sign"] in ("", "-"),

                    "Unexpected XBRL sign"

                )

                value *= D(10) ** int(
                    fact["scale"] or 0
                )

                if fact["sign"] == "-":
                    value = -value

                result[
                    local(fact["name"])
                ].append({

                    "value": value,
                    "unit": unit,
                    "start": start,
                    "end": end,
                    "tag": fact["name"],
                    "row": number,
                    "table": table["table_number"],
                    "label": label,
                    "fact_id": fact["fact_id"],
                    "context": fact["context_ref"],
                    "accession": evidence["accession"],
                    "filing_date": evidence["filing_date"],
                    "source_url": evidence["source_url"],

                })

    return result


# ============================================================
# SELECT UNAMBIGUOUS FINANCIAL FACT
# ============================================================

def pick(
    data,
    *tags,
    unit="USD",
    duration=True,
    label=None,
    optional=False
):

    for tag in tags:

        hits = [

            fact

            for fact in data.get(
                tag.lower(),
                []
            )

            if fact["unit"] == unit

            and bool(fact["start"]) == duration

            and (

                label is None

                or re.search(
                    label,
                    fact["label"],
                    re.I
                )

            )

        ]

        if hits:

            check(

                len({
                    fact["value"]
                    for fact in hits
                }) == 1,

                f"Conflicting values: {tag}"

            )

            return hits[0]

    if optional:
        return None

    raise ValueError(
        f"No eligible financial fact: {tags}"
    )


# ============================================================
# BUILD VERIFIED FINANCIAL VALUES
# ============================================================

def build_values(
    evidence,
    report,
    tables,
    comparisons
):

    ticker = evidence["ticker"]
    end = evidence["fiscal_period_end"]

    income, balance, cashflow = [

        collect(
            evidence,
            table,
            end,
            report["cik"]
        )

        for table in tables

    ]

    values = {}
    lineage = []

    # --------------------------------------------------------
    # DATA LINEAGE
    # --------------------------------------------------------

    def record(
        metric,
        value,
        method,
        definition,
        inputs=()
    ):

        check(

            metric not in values,

            f"Duplicate metric: {metric}"

        )

        values[metric] = value

        lineage.append({

            "ticker": ticker,

            "fiscal_period_end": end,

            "metric": metric,

            "value": (
                ""
                if value is None
                else str(value)
            ),

            "unit": (
                "USD/shares"
                if metric.startswith("eps_")
                else "USD"
            ),

            "method": method,

            "definition": definition,

            "evidence_json": json.dumps(

                list(inputs),

                ensure_ascii=False,

                default=str

            ),

        })

    def direct(
        metric,
        fact,
        definition=None,
        method="REPORTED"
    ):

        record(

            metric,

            fact["value"],

            method,

            definition or fact["tag"],

            [fact]

        )

        return fact["value"]

    def sum_values(
        metric,
        inputs,
        definition,
        method="DERIVED"
    ):

        value = sum(

            (
                fact["value"]
                for fact in inputs
            ),

            D(0)

        )

        record(

            metric,

            value,

            method,

            definition,

            inputs

        )

        return value

    def bal(*tags, **kwargs):

        return pick(

            balance,

            *tags,

            duration=False,

            **kwargs

        )

    # ========================================================
    # 1. REVENUE
    # ========================================================

    if ticker == "JPM":

        revenue_fact = pick(

            income,

            "RevenuesNetOfInterestExpense"

        )

    elif ticker == "NEE":

        revenue_fact = pick(

            income,

            "RegulatedAndUnregulatedOperatingRevenue"

        )

    elif ticker == "XOM":

        revenue_fact = pick(

            income,

            "Revenues",

            label=r"^Total revenues and other income"

        )

    elif ticker in ("WMT", "CAT"):

        revenue_fact = pick(
            income,
            "Revenues"
        )

    else:

        revenue_fact = pick(

            income,

            REV,

            "Revenues",

            "SalesRevenueNet"

        )

    revenue = direct(

        "revenue",

        revenue_fact

    )

    # ========================================================
    # 2. OPERATING INCOME
    # ========================================================

    if ticker == "JPM":

        net_interest = direct(

            "net_interest_income",

            pick(
                income,
                "InterestIncomeExpenseNet"
            )

        )

        noninterest = direct(

            "noninterest_income",

            pick(
                income,
                "NoninterestIncome"
            )

        )

        check(

            revenue == net_interest + noninterest,

            "JPM revenue reconciliation failed"

        )

        record(

            "operating_income",

            None,

            "NOT_APPLICABLE",

            "Industrial operating income "
            "is not reported by bank"

        )

        direct(

            "income_before_tax",

            pick(

                income,

                "IncomeLossFromContinuingOperations"
                "BeforeIncomeTaxesExtraordinaryItems"
                "NoncontrollingInterest"

            )

        )

        direct(

            "noninterest_expense",

            pick(
                income,
                "NoninterestExpense"
            )

        )

    elif ticker == "XOM":

        sales = pick(

            income,

            REV,

            "Revenues",

            label=(
                r"^Sales and other operating revenue"
            )

        )

        direct(
            "operating_revenue",
            sales
        )

        costs = pick(

            income,

            "CostsAndExpenses"

        )

        interest = pick(

            income,

            "InterestExpense"

        )

        pension = pick(

            income,

            "NetPeriodicDefinedBenefits"
            "ExpenseReversalOfExpense"
            "ExcludingServiceCostComponent"

        )

        operating_income = (

            sales["value"]

            - costs["value"]

            + interest["value"]

            + pension["value"]

        )

        record(

            "operating_income",

            operating_income,

            "DERIVED_PROXY",

            "Operating sales minus total costs "
            "plus interest expense "
            "plus non-service pension expense",

            [sales, costs, interest, pension]

        )

    elif ticker == "JNJ":

        gross = pick(
            income,
            "GrossProfit"
        )

        expenses = [

            pick(

                income,

                "SellingGeneralAndAdministrativeExpense"

            ),

            pick(

                income,

                "ResearchAndDevelopmentExpense"
                "ExcludingAcquiredInProcessCost"

            ),

            pick(

                income,

                "ResearchAndDevelopmentInProcess",

                "ResearchAndDevelopmentInProcess1"

            ),

            pick(

                income,

                "RestructuringCharges"

            ),

        ]

        operating_income = (

            gross["value"]

            - sum(
                fact["value"]
                for fact in expenses
            )

        )

        record(

            "operating_income",

            operating_income,

            "DERIVED_PROXY",

            "Gross profit minus SG&A, R&D, "
            "in-process R&D and restructuring",

            [gross, *expenses]

        )

    elif ticker == "NEM":

        costs = pick(
            income,
            "CostsAndExpenses"
        )

        record(

            "operating_income",

            revenue - costs["value"],

            "DERIVED_PROXY",

            "Sales minus reported subtotal "
            "of costs and expenses",

            [revenue_fact, costs]

        )

    else:

        direct(

            "operating_income",

            pick(
                income,
                "OperatingIncomeLoss"
            )

        )

    # ========================================================
    # 3. NET INCOME
    # ========================================================

    net_income = pick(

        income,

        "NetIncomeLoss",

        "NetIncomeLossAvailableToCommonStockholdersBasic"

    )

    direct(

        "net_income",

        net_income,

        "Net income attributable to parent "
        "(CAT: profit available to common)"

    )

    consolidated = pick(

        income,

        "ProfitLoss",

        optional=True

    )

    if consolidated:

        direct(

            "net_income_consolidated",

            consolidated

        )

    # ========================================================
    # 4. ASSETS AND EQUITY
    # ========================================================

    assets = bal("Assets")

    equity = bal(

        TOTAL_EQUITY,

        "StockholdersEquity"

    )

    assets_value = direct(

        "total_assets",

        assets

    )

    equity_value = direct(

        "equity",

        equity,

        "Total permanent equity including "
        "noncontrolling interests where reported"

    )

    parent_equity = bal(

        "StockholdersEquity",

        optional=True

    )

    if parent_equity:

        direct(

            "equity_parent",

            parent_equity

        )

    temporary_equity = bal(

        REDEEMABLE,

        optional=True

    )

    temporary_value = (

        temporary_equity["value"]

        if temporary_equity

        else D(0)

    )

    if temporary_equity:

        direct(

            "redeemable_noncontrolling_interest",

            temporary_equity

        )

    # ========================================================
    # 5. TOTAL LIABILITIES
    # ========================================================

    if ticker in ("AMZN", "WMT"):

        components = [

            "LiabilitiesCurrent",

            "LongTermDebtNoncurrent",

        ]

        if ticker == "AMZN":

            components += [

                "LeaseLiabilityNoncurrent",

                "OtherLiabilitiesNoncurrent",

            ]

        else:

            components += [

                "OperatingLeaseLiabilityNoncurrent",

                "FinanceLeaseLiabilityNoncurrent",

                "DeferredIncomeTaxesAndOther"
                "LiabilitiesNoncurrent",

            ]

        liabilities = sum_values(

            "total_liabilities",

            [
                bal(tag)
                for tag in components
            ],

            "Sum of current and all presented "
            "noncurrent liabilities"

        )

    else:

        liabilities = direct(

            "total_liabilities",

            bal("Liabilities")

        )

    # ========================================================
    # 6. BALANCE SHEET RECONCILIATION
    # ========================================================

    residual = (

        assets_value

        - liabilities

        - equity_value

        - temporary_value

    )

    check(

        residual == 0,

        f"{ticker} {end}: "
        f"balance residual {residual}"

    )

    check(

        bal(
            "LiabilitiesAndStockholdersEquity"
        )["value"] == assets_value,

        "Balance sheet total mismatch"

    )

    # ========================================================
    # 7. CASH
    # ========================================================

    if ticker == "JPM":

        cash_and_due = bal(

            "CashAndDueFromBanks"

        )

        deposits = bal(

            "InterestBearingDepositsInBanks"

        )

        cash_value = sum_values(

            "cash",

            [cash_and_due, deposits],

            "Cash and due from banks "
            "plus deposits with banks"

        )

        cashflow_total = pick(

            cashflow,

            "CashCashEquivalentsRestrictedCash"
            "AndRestrictedCashEquivalents",

            duration=False

        )

        check(

            cash_value == cashflow_total["value"],

            "JPM cash flow ending balance mismatch"

        )

    else:

        direct(

            "cash",

            bal(
                "CashAndCashEquivalentsAtCarryingValue"
            )

        )

    # ========================================================
    # 8. OPERATING CASH FLOW
    # ========================================================

    direct(

        "operating_cash_flow",

        pick(
            cashflow,
            OCF
        )

    )

    # ========================================================
    # 9. CAPITAL EXPENDITURES
    # ========================================================

    if ticker == "JPM":

        record(

            "capex",

            None,

            "UNRESOLVED",

            "No separate CAPEX in consolidated "
            "cash flow table"

        )

    elif ticker == "NEE":

        if end == "2021-12-31":

            tags = [

                "CapitalExpendituresOfFPLSegment",

                "CapitalExpendituresOfGulfPowerSegment",

            ]

        else:

            tags = [

                "CapitalExpendituresOfFPL"

            ]

        tags += [

            "IndependentPowerInvestments",

            "PaymentsForProceedsFromNuclearFuel",

            "OtherCapitalExpenditures",

        ]

        broad = sum_values(

            "capital_investments_broad",

            [
                pick(
                    cashflow,
                    tag
                )
                for tag in tags
            ],

            "Capital expenditures, acquisitions "
            "where included, independent power "
            "and other investments, nuclear fuel purchases",

            "REPORTED_COMPONENTS_BROAD"

        )

        totals = []

        for table in evidence["tables"]:

            fact = pick(

                collect(

                    evidence,

                    table,

                    end,

                    report["cik"]

                ),

                "CapitalExpendituresIndependentPower"
                "InvestmentsAndNuclearFuelPurchases",

                optional=True

            )

            if fact:

                totals.append(fact)

        check(

            totals

            and {
                fact["value"]
                for fact in totals
            } == {broad},

            "NEE broad investment total mismatch"

        )

        direct(

            "capital_investments_broad_reported",

            totals[0]

        )

        record(

            "capex",

            None,

            "UNRESOLVED",

            "Broad investment measure not "
            "equivalent to pure PP&E CAPEX"

        )

    else:

        direct(

            "capex",

            pick(

                cashflow,

                CAPEX,

                "PaymentsToAcquireProductiveAssets"

            ),

            "Gross cash purchases of "
            "property/productive assets"

        )

    # ========================================================
    # 10. BASIC AND DILUTED EPS
    # ========================================================

    split_report = {

        ("AMZN", "2021-12-31"): "2022-12-31",

        ("GOOGL", "2021-12-31"): "2022-12-31",

        ("WMT", "2022-01-31"): "2024-01-31",

        ("WMT", "2023-01-31"): "2024-01-31",

    }.get(
        (ticker, end)
    )

    for metric, tag in EPS.items():

        original = pick(

            income,

            tag,

            unit="USD/shares"

        )

        direct(

            metric + "_original",

            original

        )

        if split_report:

            later_evidence, later_report, later_tables = (
                comparisons[
                    ticker,
                    split_report
                ]
            )

            restated = pick(

                collect(

                    later_evidence,

                    later_tables[0],

                    end,

                    later_report["cik"]

                ),

                tag,

                unit="USD/shares"

            )

            factor = D(

                3 if ticker == "WMT" else 20

            )

            check(

                abs(

                    original["value"] / factor

                    - restated["value"]

                ) <= D("0.01"),

                "Split-adjusted EPS mismatch"

            )

            direct(

                metric,

                restated,

                "Post-split comparative EPS",

                "RESTATED_COMPARATIVE"

            )

        else:

            direct(
                metric,
                original
            )

    # ========================================================
    # 11. JNJ CONTINUING OPERATIONS
    # ========================================================

    if ticker == "JNJ":

        if end < "2023-12-31":

            later_evidence, later_report, later_tables = (
                comparisons[
                    ticker,
                    "2023-12-31"
                ]
            )

            restated_income = collect(

                later_evidence,

                later_tables[0],

                end,

                later_report["cik"]

            )

            direct(

                "revenue_continuing",

                pick(
                    restated_income,
                    REV
                ),

                "Continuing operations comparative revenue",

                "RESTATED_COMPARATIVE"

            )

        else:

            direct(

                "revenue_continuing",

                revenue_fact,

                "Continuing operations revenue"

            )

    # ========================================================
    # FINAL METRIC COVERAGE CONTROL
    # ========================================================

    expected = CORE + (

        [

            "net_interest_income",

            "noninterest_income",

        ]

        if ticker == "JPM"

        else []

    )

    check(

        set(expected) <= set(values),

        f"{ticker}: incomplete core metrics"

    )

    return values, lineage, residual


# ============================================================
# MAIN PROGRAM
# ============================================================

def main(root=ROOT, verify_html=True):

    global RESULTS, PROCESSED

    RESULTS = root / "results"

    PROCESSED = root / "data/processed"

    PROCESSED.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75)
    print("FINANCIAL ANALYSIS PROJECT")
    print("VERIFIED FINANCIAL STATEMENT EXTRACTION")
    print("=" * 75)

    # ========================================================
    # VERIFY SOURCE AUDITS
    # ========================================================

    annual_audit = read_json(

        RESULTS / "annual_reports_audit.json"

    )

    manifest_path = root / (

        "data/raw/financial_statements/"
        "annual_reports/annual_reports_manifest.json"

    )

    check(

        annual_audit == read_json(manifest_path),

        "Manifest differs from annual audit"

    )

    check(

        annual_audit["status"] in (
            "PASS",
            "PASS_WITH_WARNINGS"
        )

        and annual_audit["accepted_reports"] == 50

        and annual_audit["analysis_cutoff"] == CUTOFF,

        "Annual audit not accepted"

    )

    diagnostic_audit = read_json(

        RESULTS / "financial_readiness_audit_v2.json"

    )

    for path, digest in (
        diagnostic_audit["output_sha256"].items()
    ):

        check(

            sha(root / path) == digest,

            f"Diagnostic hash mismatch: {path}"

        )

    periods_path = (

        RESULTS / "annual_reporting_periods.csv"

    )

    check(

        sha(periods_path)

        == annual_audit["annual_periods_sha256"],

        "Period hash mismatch"

    )

    periods = read_csv(periods_path)

    period_map = {

        (
            row["ticker"],
            row["fiscal_period_end"]
        ): row

        for row in periods

    }

    check(

        len(periods) == len(period_map) == 50,

        "Annual period count mismatch"

    )

    reports = sorted(

        annual_audit["reports"],

        key=lambda row: (

            row["ticker"],

            row["fiscal_period_end"]

        )

    )

    counts = Counter(

        row["ticker"]

        for row in reports

    )

    check(

        counts == Counter({

            ticker: 5

            for ticker in TABLES

        }),

        "Report counts mismatch"

    )

    comparisons = {}

    total_tables = 0

    # ========================================================
    # VERIFY ORIGINAL REPORTS AND EVIDENCE
    # ========================================================

    for report in reports:

        ticker = report["ticker"]

        end = report["fiscal_period_end"]

        period = period_map[
            ticker,
            end
        ]

        check(

            report["accession"]
            == period["original_accession"]

            and report["filing_date"]
            == period["original_filing_date"]

            and report["source_url"]
            == period["filing_url"]

            and str(report["cik"])
            == str(period["original_cik"]),

            "Report identity mismatch"

        )

        check(

            end <= report["filing_date"] <= CUTOFF,

            "Cutoff violation"

        )

        if verify_html:

            path = root / report["file"]

            check(

                path.stat().st_size == report["bytes"]

                and sha(path) == report["sha256"],

                f"Original HTML mismatch: {path}"

            )

        path = root / report["evidence_file"]

        check(

            sha(path) == report["evidence_sha256"],

            f"Evidence SHA mismatch: {path}"

        )

        evidence = read_json(path)

        check(

            evidence["source_sha256"]
            == report["sha256"]

            and evidence["accession"]
            == report["accession"]

            and evidence["ticker"] == ticker

            and evidence["fiscal_period_end"] == end

            and evidence["filing_date"]
            == report["filing_date"]

            and evidence["source_url"]
            == report["source_url"],

            "Evidence metadata mismatch"

        )

        total_tables += len(
            evidence["tables"]
        )

        tables_by_number = {

            table["table_number"]: table

            for table in evidence["tables"]

        }

        position = sorted(

            key[1]

            for key in period_map

            if key[0] == ticker

        ).index(end)

        selected = [

            tables_by_number[number]

            for number in TABLES[ticker][position]

        ]

        comparisons[ticker, end] = (

            evidence,

            report,

            selected

        )

    check(

        len(comparisons) == 50

        and total_tables == 722,

        "Evidence coverage mismatch"

    )

    print("Evidence files verified: 50/50")

    print(
        f"Original HTML verified: "
        f"{50 if verify_html else 0}/50"
    )

    print("Primary statements selected: 150")

    # ========================================================
    # EXTRACT ALL ANNUAL STATEMENTS
    # ========================================================

    wide = []

    lineage = []

    balance_checks = []

    for (
        ticker,
        end
    ), (
        evidence,
        report,
        tables
    ) in comparisons.items():

        values, rows, residual = build_values(

            evidence,

            report,

            tables,

            comparisons

        )

        wide.append({

            "ticker": ticker,

            "fiscal_period_end": end,

            "original_filing_date": report["filing_date"],

            "original_accession": report["accession"],

            **values,

        })

        lineage.extend(rows)

        balance_checks.append({

            "ticker": ticker,

            "fiscal_period_end": end,

            "residual": str(residual),

        })

        print(

            ticker,

            end,

            "BALANCE PASS"

        )

    # ========================================================
    # STANDARDIZE OUTPUT STRUCTURE
    # ========================================================

    fields = list(

        dict.fromkeys(

            key

            for row in wide

            for key in row

        )

    )

    wide = [

        {

            key: row.get(key, "")

            for key in fields

        }

        for row in wide

    ]

    diagnostic_rows = read_csv(

        RESULTS / "financial_fact_readiness_v2.csv"

    )

    expected_keys = {

        (

            row["ticker"],

            row["fiscal_period_end"],

            row["metric"]

        )

        for row in diagnostic_rows

    }

    core = [

        row

        for row in lineage

        if (

            row["ticker"],

            row["fiscal_period_end"],

            row["metric"]

        ) in expected_keys

    ]

    check(

        len(expected_keys) == len(core) == 560

        and len({

            (

                row["ticker"],

                row["fiscal_period_end"],

                row["metric"]

            )

            for row in core

        }) == 560,

        "Core coverage mismatch"

    )

    methods = Counter(

        row["method"]

        for row in core

    )

    # ========================================================
    # INDEPENDENT COMPANYFACTS CROSS-CHECK
    # ========================================================

    lookup = {

        (

            row["ticker"],

            row["fiscal_period_end"],

            row["metric"]

        ): row

        for row in diagnostic_rows

    }

    matches = 0

    mapping_exceptions = []

    permitted_exceptions = {

        (

            "CAT",

            "net_income",

            "netincomelossavailabletocommonstockholdersbasic"

        ),

        (

            "JPM",

            "revenue",

            "revenuesnetofinterestexpense"

        ),

        (

            "NEE",

            "revenue",

            "regulatedandunregulatedoperatingrevenue"

        ),

    }

    for row in core:

        if row["method"] not in (

            "REPORTED",

            "RESTATED_COMPARATIVE"

        ):

            continue

        key = (

            row["ticker"],

            row["fiscal_period_end"],

            row["metric"]

        )

        fact = json.loads(

            row["evidence_json"]

        )[0]

        candidates = json.loads(

            lookup[key]["direct_candidates_json"]

        )

        exact_match = any(

            D(str(candidate["value"]))
            == D(row["value"])

            and candidate["tag"].lower()
            == local(fact["tag"])

            and candidate["accession"]
            == fact["accession"]

            for candidate in candidates

        )

        if exact_match:

            matches += 1

        else:

            exception = (

                row["ticker"],

                row["metric"],

                local(fact["tag"])

            )

            check(

                exception in permitted_exceptions,

                "Unexpected CompanyFacts "
                f"mapping difference: {key}"

            )

            mapping_exceptions.append({

                "ticker": row["ticker"],

                "period": row["fiscal_period_end"],

                "metric": row["metric"],

                "tag": fact["tag"],

            })

    check(

        matches + len(mapping_exceptions)

        == methods["REPORTED"]

        + methods["RESTATED_COMPARATIVE"],

        "Cross-check count mismatch"

    )

    # ========================================================
    # SAVE FINAL DATASETS
    # ========================================================

    paths = [

        PROCESSED / "financial_statements_annual.csv",

        PROCESSED / "financial_statement_lineage.csv",

        RESULTS / "financial_balance_checks.csv",

    ]

    for path, rows in zip(

        paths,

        [

            wide,

            lineage,

            balance_checks,

        ]

    ):

        write_csv(
            path,
            rows
        )

    # ========================================================
    # FINAL EXTRACTION AUDIT
    # ========================================================

    report = {

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "status": "PASS_WITH_LIMITATIONS",

        "analysis_cutoff": CUTOFF,

        "annual_periods": len(wide),

        "evidence_verified": 50,

        "original_html_verified": (
            50 if verify_html else 0
        ),

        "primary_tables": 150,

        "core_rows": len(core),

        "core_methods": dict(methods),

        "companyfacts_exact_matches": matches,

        "companyfacts_mapping_exceptions": (
            mapping_exceptions
        ),

        "nonempty_core": sum(

            row["value"] != ""

            for row in core

        ),

        "balance_checks_passed": len(
            balance_checks
        ),

        "max_balance_residual_usd": "0",

        "unresolved_core": [

            {

                key: row[key]

                for key in (

                    "ticker",

                    "fiscal_period_end",

                    "metric",

                    "definition"

                )

            }

            for row in core

            if row["method"] == "UNRESOLVED"

        ],

        "not_applicable_core": sum(

            row["method"] == "NOT_APPLICABLE"

            for row in core

        ),

        "output_sha256": {

            path.relative_to(root).as_posix():

                sha(path)

            for path in paths

        },

        "notes": [

            "Annual values as originally reported "
            "except identified split-adjusted EPS "
            "and separate JNJ continuing revenue.",

            "Derived operating income proxies "
            "are not reported GAAP subtotals.",

            "JPM cash includes deposits with banks.",

            "NEE broad capital investments "
            "not comparable to pure PP&E CAPEX.",

            "Do not use missing CAPEX "
            "to calculate FCF.",

        ],

    }

    write_json(

        RESULTS / "financial_statement_extraction_audit.json",

        report

    )

    # ========================================================
    # TERMINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 75)

    print(
        "FINANCIAL STATEMENT EXTRACTION SUMMARY"
    )

    print("=" * 75)

    print(
        f"Annual periods: "
        f"{report['annual_periods']}/50"
    )

    print(
        f"Evidence files verified: "
        f"{report['evidence_verified']}/50"
    )

    print(
        f"Original HTML verified: "
        f"{report['original_html_verified']}/50"
    )

    print(
        f"Primary financial tables: "
        f"{report['primary_tables']}/150"
    )

    print(
        f"Core metric-periods: "
        f"{report['core_rows']}/560"
    )

    print(
        f"Financial values available: "
        f"{report['nonempty_core']}/560"
    )

    print("-" * 75)

    for method, count in methods.items():

        print(
            f"{method}: {count}"
        )

    print("-" * 75)

    print(
        f"CompanyFacts exact matches: "
        f"{matches}"
    )

    print(
        f"Verified mapping exceptions: "
        f"{len(mapping_exceptions)}"
    )

    print(
        f"Balance sheet checks: "
        f"{len(balance_checks)}/50"
    )

    print(
        "Maximum balance residual: 0 USD"
    )

    print(
        f"Unresolved core metrics: "
        f"{len(report['unresolved_core'])}"
    )

    print(
        f"Not applicable core metrics: "
        f"{report['not_applicable_core']}"
    )

    print(
        f"Audit status: {report['status']}"
    )

    print("\nGenerated files:")

    for path in paths:

        print(path)

    print(

        RESULTS / "financial_statement_extraction_audit.json"

    )

    print("=" * 75)

    return report


if __name__ == "__main__":

    main()