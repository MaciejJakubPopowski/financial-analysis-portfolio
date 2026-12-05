import csv
import hashlib
import json
import os
import re
import time

from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse

from lxml import html, etree


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"

SOURCE = RESULTS / "annual_reporting_periods.csv"

PREVIOUS_AUDIT = (
    RESULTS / "financial_readiness_audit_v2.json"
)

OUTPUT = (
    ROOT / "data/raw/financial_statements/annual_reports"
)

EVIDENCE = (
    RESULTS / "annual_statement_evidence"
)

MANIFEST = (
    OUTPUT / "annual_reports_manifest.json"
)

AUDIT = (
    RESULTS / "annual_reports_audit.json"
)

CUTOFF = "2026-10-31"

EXPECTED_REPORTS = 50

EXPECTED_TICKERS = set(
    "AAPL JPM XOM JNJ WMT AMZN CAT GOOGL NEE NEM".split()
)

REQUEST_DELAY = 1.0

MAX_BYTES = 60 * 1024 * 1024

OUTPUT.mkdir(parents=True, exist_ok=True)
EVIDENCE.mkdir(parents=True, exist_ok=True)


# ============================================================
# FINANCIAL STATEMENT DETECTION
# ============================================================

CORE_TAGS = {
    "assets",
    "liabilities",
    "liabilitiescurrent",
    "liabilitiesnoncurrent",
    "stockholdersequity",
    "stockholdersequityincludingportionattributabletononcontrollinginterest",
    "liabilitiesandstockholdersequity",
    "revenues",
    "salesrevenuenet",
    "revenuefromcontractwithcustomerexcludingassessedtax",
    "revenuefromcontractwithcustomerincludingassessedtax",
    "operatingincomeloss",
    "netincomeloss",
    "profitloss",
    "earningspersharebasic",
    "earningspersharediluted",
    "netcashprovidedbyusedinoperatingactivities",
    "netcashprovidedbyusedininvestingactivities",
    "netcashprovidedbyusedinfinancingactivities",
    "payments to acquire property plant and equipment".replace(
        " ", ""
    ),
    "paymentstoacquireproductiveassets",
    "cashandcashequivalentsatcarryingvalue",
    "interestincomeexpensenet",
    "noninterestincome",
    "noninterestexpense",
}

REVIEW_PATTERN = re.compile(
    r"capital expenditures|"
    r"capital spending|"
    r"capital additions|"
    r"capital investments|"
    r"purchases of property|"
    r"additions to property|"
    r"premises and equipment|"
    r"cash and due from banks|"
    r"independent power|"
    r"nuclear fuel purchases|"
    r"redeemable noncontrolling|"
    r"redeemable non-controlling|"
    r"total liabilities|"
    r"total operating expenses|"
    r"total costs and expenses|"
    r"operating income|"
    r"operating profit|"
    r"income from operations|"
    r"before income taxes|"
    r"discontinued operations|"
    r"stock split",
    re.IGNORECASE
)


# ============================================================
# HELPERS
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256(raw):

    return hashlib.sha256(raw).hexdigest()


def file_hash(path):

    return sha256(path.read_bytes())


def relative(path):

    return path.relative_to(ROOT).as_posix()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, payload):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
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


def normalize_text(value):

    return re.sub(
        r"\s+",
        " ",
        value
    ).strip()


def local_name(value):

    return str(value).split("}")[-1].split(":")[-1].lower()


def valid_sec_url(url):

    parsed = urlparse(url)

    return (
        parsed.scheme == "https"
        and parsed.netloc == "www.sec.gov"
        and parsed.path.startswith(
            "/Archives/edgar/data/"
        )
        and not parsed.query
        and not parsed.fragment
    )


# ============================================================
# VERIFY PREVIOUS DIAGNOSTICS
# ============================================================

def load_reporting_periods():

    previous = read_json(
        PREVIOUS_AUDIT
    )

    require(
        previous["companies_with_five_periods"] == 10,
        "Incomplete annual reporting periods"
    )

    require(
        previous["annual_periods"] == 50,
        "Expected 50 annual periods"
    )

    require(
        previous["unlinked_candidates"] == 0,
        "Previous audit contains unlinked candidates"
    )

    require(
        previous["analysis_cutoff"] == CUTOFF,
        "Analysis cutoff mismatch"
    )

    expected_hash = previous[
        "output_sha256"
    ][relative(SOURCE)]

    require(
        file_hash(SOURCE) == expected_hash,
        "Annual reporting periods SHA-256 mismatch"
    )

    with SOURCE.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(
            csv.DictReader(file)
        )

    require(
        len(rows) == EXPECTED_REPORTS,
        "Invalid annual report count"
    )

    require(
        set(row["ticker"] for row in rows)
        == EXPECTED_TICKERS,
        "Invalid company set"
    )

    keys = {
        (
            row["ticker"],
            row["fiscal_period_end"]
        )
        for row in rows
    }

    require(
        len(keys) == EXPECTED_REPORTS,
        "Duplicate annual reporting periods"
    )

    for ticker in EXPECTED_TICKERS:

        require(
            sum(
                row["ticker"] == ticker
                for row in rows
            ) == 5,
            f"{ticker}: expected five annual periods"
        )

    for row in rows:

        url = row["filing_url"]

        require(
            valid_sec_url(url),
            f"Invalid SEC URL: {url}"
        )

        accession = row[
            "original_accession"
        ]

        require(
            bool(
                re.fullmatch(
                    r"\d{10}-\d{2}-\d{6}",
                    accession
                )
            ),
            "Invalid accession number"
        )

        expected_prefix = (
            "https://www.sec.gov/Archives/edgar/data/"
            f"{int(row['original_cik'])}/"
            f"{accession.replace('-', '')}/"
        )

        require(
            url.startswith(expected_prefix),
            "Filing URL does not match accession"
        )

        require(
            row["fiscal_period_end"]
            <= row["original_filing_date"]
            <= CUTOFF,
            "Report outside analysis cutoff"
        )

    return rows, file_hash(SOURCE)


# ============================================================
# SEC ACCESS
# ============================================================

class AccessBlocked(RuntimeError):
    pass


def get_headers():

    email = os.environ.get(
        "SEC_EMAIL", ""
    ).strip()

    if not email:

        email = input(
            "Enter email address for SEC User-Agent: "
        ).strip()

    require(
        bool(
            re.fullmatch(
                r"[^@\s]+@[^@\s]+\.[^@\s]+",
                email
            )
        ),
        "Invalid email address"
    )

    return {
        "User-Agent": (
            f"FinancialAnalysisProject/1.0 {email}"
        ),
        "Accept": "text/html,*/*",
        "Accept-Encoding": "identity",
    }


# ============================================================
# DOWNLOAD ORIGINAL REPORT
# ============================================================

def download_report(url, headers):

    require(
        valid_sec_url(url),
        "Invalid download URL"
    )

    for attempt in range(3):

        time.sleep(REQUEST_DELAY)

        try:

            request = Request(
                url,
                headers=headers
            )

            with urlopen(
                request,
                timeout=120
            ) as response:

                final_url = response.geturl()

                require(
                    valid_sec_url(final_url),
                    "Unexpected redirect"
                )

                require(
                    final_url == url,
                    "Unexpected change of filing URL"
                )

                raw = response.read(
                    MAX_BYTES + 1
                )

            break

        except HTTPError as error:

            if error.code in (403, 429):

                raise AccessBlocked(
                    f"SEC access restricted: HTTP {error.code}"
                ) from error

            if (
                error.code in (500, 502, 503, 504)
                and attempt < 2
            ):

                time.sleep(
                    5 * (attempt + 1)
                )

                continue

            raise

        except (URLError, TimeoutError):

            if attempt == 2:
                raise

            time.sleep(
                5 * (attempt + 1)
            )

    require(
        0 < len(raw) <= MAX_BYTES,
        "Invalid document size"
    )

    preview = raw[:10000].lower()

    require(
        b"<html" in preview
        or b"<!doctype html" in preview,
        "Response is not HTML"
    )

    if any(
        item in preview
        for item in (
            b"your request originates from",
            b"request rate threshold exceeded",
            b"<title>access denied",
        )
    ):

        raise AccessBlocked(
            "SEC returned an access restriction page"
        )

    return raw


# ============================================================
# PRESERVE ORIGINAL SOURCE DOCUMENT
# ============================================================

def save_original(path, raw):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if path.exists():

        require(
            file_hash(path) == sha256(raw),
            f"Existing report has different contents: {path.name}"
        )

        return

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_bytes(raw)

    temporary.replace(path)


# ============================================================
# INLINE XBRL EXTRACTION
# ============================================================

def parse_document(raw):

    parser = html.HTMLParser(
        recover=True,
        no_network=True,
        huge_tree=True
    )

    document = html.fromstring(
        raw,
        parser=parser
    )

    return document


def extract_fact(element):

    return {

        "name": element.get(
            "name", ""
        ),

        "context_ref": element.get(
            "contextref", ""
        ),

        "unit_ref": element.get(
            "unitref", ""
        ),

        "scale": element.get(
            "scale", ""
        ),

        "sign": element.get(
            "sign", ""
        ),

        "decimals": element.get(
            "decimals", ""
        ),

        "format": element.get(
            "format", ""
        ),

        "fact_id": element.get(
            "id", ""
        ),

        "displayed_value": normalize_text(
            element.text_content()
        ),

    }


def extract_contexts(document):

    contexts = {}
    units = {}

    for element in document.iter():

        name = local_name(
            element.tag
        )

        identifier = element.get("id")

        if not identifier:
            continue

        if name == "context":

            contexts[identifier] = (
                etree.tostring(
                    element,
                    encoding="unicode",
                    method="html"
                )
            )

        elif name == "unit":

            units[identifier] = (
                etree.tostring(
                    element,
                    encoding="unicode",
                    method="html"
                )
            )

    return contexts, units


# ============================================================
# EXTRACT FINANCIAL TABLES
# ============================================================

def preceding_text(table):

    fragments = []

    for sibling in table.itersiblings(
        preceding=True
    ):

        text = normalize_text(
            sibling.text_content()
        )

        if text:

            fragments.append(
                text[-500:]
            )

        if len(fragments) >= 3:
            break

    return list(
        reversed(fragments)
    )


def extract_tables(document):

    all_tables = document.xpath(
        "//table"
    )

    selected = []

    used_contexts = set()
    used_units = set()

    for number, table in enumerate(
        all_tables,
        start=1
    ):

        facts = []

        core_matches = set()

        for element in table.iter():

            if local_name(element.tag) != "nonfraction":
                continue

            fact = extract_fact(
                element
            )

            if not fact["name"]:
                continue

            facts.append(fact)

            concept = local_name(
                fact["name"]
            )

            if concept in CORE_TAGS:

                core_matches.add(
                    concept
                )

        table_text = normalize_text(
            table.text_content()
        )

        keyword_match = bool(
            REVIEW_PATTERN.search(
                table_text
            )
        )

        numeric_present = bool(
            re.search(
                r"\d[\d,.]*",
                table_text
            )
        )

        relevant = (

            len(core_matches) >= 2

            or (
                keyword_match
                and numeric_present
            )

        )

        if not relevant:
            continue

        rows = []

        for tr in table.xpath(
            ".//tr"
        ):

            nearest = tr.xpath(
                "ancestor::table[1]"
            )

            if (
                nearest
                and nearest[0] is not table
            ):

                continue

            cells = []

            for cell in tr.xpath(
                "./th | ./td"
            ):

                value = normalize_text(
                    cell.text_content()
                )

                cell_facts = [

                    extract_fact(element)

                    for element in cell.iter()

                    if local_name(element.tag)
                    == "nonfraction"

                ]

                cells.append({

                    "text": value,

                    "facts": cell_facts,

                })

            if cells:

                rows.append(cells)

        for fact in facts:

            if fact["context_ref"]:

                used_contexts.add(
                    fact["context_ref"]
                )

            if fact["unit_ref"]:

                used_units.add(
                    fact["unit_ref"]
                )

        selected.append({

            "table_number": number,

            "preceding_text": preceding_text(
                table
            ),

            "core_tags": sorted(
                core_matches
            ),

            "review_keyword_match": keyword_match,

            "inline_xbrl_facts": len(facts),

            "rows": rows,

        })

    return (

        selected,

        used_contexts,

        used_units,

        len(all_tables)

    )


# ============================================================
# CREATE SEMANTIC EVIDENCE
# ============================================================

def build_evidence(raw, row):

    document = parse_document(
        raw
    )

    contexts, units = extract_contexts(
        document
    )

    (
        tables,
        used_contexts,
        used_units,
        total_tables
    ) = extract_tables(
        document
    )

    require(
        bool(tables),
        "No candidate financial tables detected"
    )

    selected_contexts = {

        key: contexts[key]

        for key in sorted(used_contexts)

        if key in contexts

    }

    selected_units = {

        key: units[key]

        for key in sorted(used_units)

        if key in units

    }

    missing_contexts = sorted(
        used_contexts - set(contexts)
    )

    missing_units = sorted(
        used_units - set(units)
    )

    warnings = []

    if missing_contexts:

        warnings.append(
            f"{len(missing_contexts)} missing XBRL contexts"
        )

    if missing_units:

        warnings.append(
            f"{len(missing_units)} missing XBRL units"
        )

    if not used_contexts:

        warnings.append(
            "No Inline XBRL contexts found in selected tables"
        )

    return {

        "ticker": row["ticker"],

        "fiscal_period_end": row[
            "fiscal_period_end"
        ],

        "accession": row[
            "original_accession"
        ],

        "filing_date": row[
            "original_filing_date"
        ],

        "source_url": row[
            "filing_url"
        ],

        "source_sha256": sha256(raw),

        "total_html_tables": total_tables,

        "selected_tables": len(tables),

        "contexts": selected_contexts,

        "units": selected_units,

        "missing_contexts": missing_contexts,

        "missing_units": missing_units,

        "warnings": warnings,

        "tables": tables,

        "financial_values_selected": False,

    }


# ============================================================
# DOWNLOAD CACHE
# ============================================================

def load_existing_manifest(source_hash):

    if not MANIFEST.exists():
        return {}

    previous = read_json(
        MANIFEST
    )

    require(
        previous["annual_periods_sha256"]
        == source_hash,
        "Existing manifest refers to different reporting periods"
    )

    cached = {}

    for item in previous["reports"]:

        if item["status"] not in (
            "PASS",
            "PASS_WITH_WARNINGS"
        ):

            continue

        key = (
            item["ticker"],
            item["fiscal_period_end"]
        )

        require(
            key not in cached,
            "Duplicate reports in existing manifest"
        )

        cached[key] = item

    return cached


# ============================================================
# PROCESS SINGLE REPORT
# ============================================================

def process_report(
    row,
    headers,
    cached
):

    ticker = row["ticker"]

    fiscal_end = row[
        "fiscal_period_end"
    ]

    accession = row[
        "original_accession"
    ]

    filename = Path(
        urlparse(
            row["filing_url"]
        ).path
    ).name

    require(
        bool(
            re.fullmatch(
                r"[A-Za-z0-9_.-]+",
                filename
            )
        ),
        "Invalid report filename"
    )

    require(
        Path(filename).suffix.lower()
        in (".htm", ".html"),
        "Expected HTML annual report"
    )

    folder = (
        OUTPUT / ticker / accession
    )

    original = folder / filename

    evidence_path = (
        EVIDENCE
        / f"{ticker}_{fiscal_end}_evidence.json"
    )

    key = (
        ticker,
        fiscal_end
    )

    existing = cached.get(key)

    if existing is not None:

        require(
            existing["source_url"]
            == row["filing_url"],
            "Cached report URL mismatch"
        )

        require(
            existing["file"]
            == relative(original),
            "Cached report path mismatch"
        )

        require(
            original.is_file(),
            "Previously downloaded report is missing"
        )

        require(
            file_hash(original)
            == existing["sha256"],
            "Cached report SHA-256 mismatch"
        )

        raw = original.read_bytes()

        download_status = "CACHE_VERIFIED"

    else:

        raw = download_report(
            row["filing_url"],
            headers
        )

        save_original(
            original,
            raw
        )

        download_status = "DOWNLOADED"

    evidence = build_evidence(
        raw,
        row
    )

    write_json(
        evidence_path,
        evidence
    )

    warnings = evidence[
        "warnings"
    ]

    status = (

        "PASS_WITH_WARNINGS"

        if warnings

        else "PASS"

    )

    return {

        "ticker": ticker,

        "fiscal_period_end": fiscal_end,

        "accession": accession,

        "filing_date": row[
            "original_filing_date"
        ],

        "cik": int(
            row["original_cik"]
        ),

        "source_url": row[
            "filing_url"
        ],

        "file": relative(original),

        "bytes": len(raw),

        "sha256": sha256(raw),

        "evidence_file": relative(
            evidence_path
        ),

        "evidence_sha256": file_hash(
            evidence_path
        ),

        "selected_tables": evidence[
            "selected_tables"
        ],

        "total_html_tables": evidence[
            "total_html_tables"
        ],

        "contexts": len(
            evidence["contexts"]
        ),

        "units": len(
            evidence["units"]
        ),

        "download_status": download_status,

        "warnings": warnings,

        "status": status,

    }


# ============================================================
# BUILD AUDIT REPORT
# ============================================================

def build_report(
    results,
    source_hash,
    finished
):

    accepted = [

        item for item in results

        if item["status"] in (
            "PASS",
            "PASS_WITH_WARNINGS"
        )

    ]

    errors = [

        item for item in results

        if item["status"] == "FAIL"

    ]

    warning_count = sum(

        len(item.get("warnings", []))

        for item in results

    )

    complete = (

        finished

        and len(accepted)
        == EXPECTED_REPORTS

        and not errors

    )

    if not finished:

        status = "IN_PROGRESS"

    elif not complete:

        status = "FAIL"

    elif warning_count:

        status = "PASS_WITH_WARNINGS"

    else:

        status = "PASS"

    return {

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "status": status,

        "provider": "SEC EDGAR",

        "analysis_cutoff": CUTOFF,

        "annual_periods_sha256": source_hash,

        "expected_reports": EXPECTED_REPORTS,

        "accepted_reports": len(
            accepted
        ),

        "companies": sorted({

            item["ticker"]

            for item in accepted

        }),

        "downloaded_reports": sum(

            item["download_status"]
            == "DOWNLOADED"

            for item in accepted

        ),

        "cached_reports": sum(

            item["download_status"]
            == "CACHE_VERIFIED"

            for item in accepted

        ),

        "original_document_bytes": sum(

            item["bytes"]

            for item in accepted

        ),

        "candidate_tables": sum(

            item["selected_tables"]

            for item in accepted

        ),

        "error_count": len(errors),

        "warning_count": warning_count,

        "financial_values_selected": False,

        "semantic_validation_completed": False,

        "methodological_notes": [

            "Original annual reports are preserved.",

            "Selected tables are review candidates, "
            "not automatically validated statements.",

            "Displayed Inline XBRL values, scales, signs, "
            "units and context references are preserved.",

            "No missing financial values were imputed.",

        ],

        "reports": results,

    }


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    print("=" * 75)

    print("FINANCIAL ANALYSIS PROJECT")

    print("ANNUAL REPORTS AND SEMANTIC EVIDENCE")

    print("=" * 75)

    rows, source_hash = (
        load_reporting_periods()
    )

    cached = load_existing_manifest(
        source_hash
    )

    headers = get_headers()

    results = []

    access_blocked = False

    for number, row in enumerate(
        rows,
        start=1
    ):

        ticker = row["ticker"]

        fiscal_end = row[
            "fiscal_period_end"
        ]

        print(
            f"\n[{number}/50] "
            f"{ticker} | {fiscal_end}",
            flush=True
        )

        if access_blocked:

            result = {

                "ticker": ticker,

                "fiscal_period_end": fiscal_end,

                "status": "SKIPPED",

                "error": (
                    "SEC access restricted"
                ),

            }

        else:

            try:

                result = process_report(

                    row,

                    headers,

                    cached

                )

                print(
                    f"  Size: "
                    f"{result['bytes'] / 1024**2:.2f} MB"
                )

                print(
                    f"  Candidate tables: "
                    f"{result['selected_tables']}"
                )

                print(
                    f"  XBRL contexts: "
                    f"{result['contexts']}"
                )

                print(
                    f"  {result['download_status']}"
                )

                print(
                    f"  {result['status']}"
                )

            except AccessBlocked as error:

                access_blocked = True

                result = {

                    "ticker": ticker,

                    "fiscal_period_end": fiscal_end,

                    "status": "FAIL",

                    "error": str(error),

                }

                print(f"  FAIL: {error}")

            except Exception as error:

                result = {

                    "ticker": ticker,

                    "fiscal_period_end": fiscal_end,

                    "status": "FAIL",

                    "error": str(error),

                }

                print(f"  FAIL: {error}")

        results.append(result)

        # Preserve successful earlier downloads
        # if a later request fails.

        checkpoint = {

            (
                item["ticker"],
                item["fiscal_period_end"]
            ): item

            for item in cached.values()

        }

        for item in results:

            checkpoint[(
                item["ticker"],
                item["fiscal_period_end"]
            )] = item

        write_json(

            MANIFEST,

            build_report(

                list(checkpoint.values()),

                source_hash,

                finished=False

            )

        )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    report = build_report(

        results,

        source_hash,

        finished=True

    )

    write_json(
        MANIFEST,
        report
    )

    write_json(
        AUDIT,
        report
    )

    print("\n" + "=" * 75)

    print(
        "ANNUAL REPORTS SEMANTIC EVIDENCE SUMMARY"
    )

    print("=" * 75)

    print(
        f"Accepted reports: "
        f"{report['accepted_reports']}/50"
    )

    print(
        f"Companies: "
        f"{len(report['companies'])}/10"
    )

    print(
        f"New downloads: "
        f"{report['downloaded_reports']}"
    )

    print(
        f"Verified cached reports: "
        f"{report['cached_reports']}"
    )

    print(
        f"Original report size: "
        f"{report['original_document_bytes'] / 1024**2:.2f} MB"
    )

    print(
        f"Candidate financial tables: "
        f"{report['candidate_tables']}"
    )

    print(
        f"Errors: "
        f"{report['error_count']}"
    )

    print(
        f"Warnings: "
        f"{report['warning_count']}"
    )

    print(
        "Financial values selected: NO"
    )

    print(
        f"Audit status: {report['status']}"
    )

    print(f"\nOriginal reports: {OUTPUT}")

    print(f"Semantic evidence: {EVIDENCE}")

    print(f"Manifest: {MANIFEST}")

    print(f"Audit: {AUDIT}")

    print("=" * 75)

    return (
        0
        if report["status"] in (
            "PASS",
            "PASS_WITH_WARNINGS"
        )
        else 1
    )


if __name__ == "__main__":

    raise SystemExit(main())