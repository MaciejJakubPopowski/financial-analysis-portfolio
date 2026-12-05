import csv
import hashlib
import json
import re

from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import quote


# ============================================================
# KONFIGURACJA PROJEKTU
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data/raw"

OUTPUT = (
    ROOT / "data/processed/event_candidates.csv"
)

AUDIT = (
    ROOT / "results/event_candidates_audit.json"
)

START_DATE = date(2026, 7, 1)
END_DATE = date(2026, 9, 30)
CUTOFF = date(2026, 10, 31)

COMPANIES = {

    "AAPL": {
        "name": "Apple Inc.",
        "ciks": ["0000320193"],
    },

    "JPM": {
        "name": "JPMorgan Chase & Co.",
        "ciks": ["0000019617"],
    },

    "XOM": {
        "name": "ExxonMobil",
        "ciks": [
            "0000034088",
            "0002115436",
        ],
    },

    "JNJ": {
        "name": "Johnson & Johnson",
        "ciks": ["0000200406"],
    },

    "WMT": {
        "name": "Walmart Inc.",
        "ciks": ["0000104169"],
    },

    "AMZN": {
        "name": "Amazon.com Inc.",
        "ciks": ["0001018724"],
    },

    "CAT": {
        "name": "Caterpillar Inc.",
        "ciks": ["0000018230"],
    },

    "GOOGL": {
        "name": "Alphabet Inc.",
        "ciks": ["0001652044"],
    },

    "NEE": {
        "name": "NextEra Energy Inc.",
        "ciks": ["0000753308"],
    },

    "NEM": {
        "name": "Newmont Corporation",
        "ciks": ["0001164727"],
    },

}

CIK_TO_TICKER = {

    cik: ticker

    for ticker, info in COMPANIES.items()

    for cik in info["ciks"]

}

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

AUDIT.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# STRUKTURA ZBIORU WYNIKOWEGO
# ============================================================

COLUMNS = [

    "ticker",
    "company",
    "sec_entity_name",
    "cik",
    "form",
    "items",
    "filing_date",
    "report_date",
    "acceptance_datetime",
    "accession_number",
    "primary_document",
    "primary_doc_description",
    "filing_index_url",
    "primary_document_url",
    "source_file",
    "source_sha256",
    "event_type",
    "verification_status",
    "announcement_datetime",
    "event_trading_date",

]

ITEM_PATTERN = re.compile(
    r"(?<![\d.])2\.02(?![\d.])"
)

ACCESSION_PATTERN = re.compile(
    r"^\d{10}-\d{2}-\d{6}$"
)


# ============================================================
# WYSZUKIWANIE LOKALNYCH PLIKOW SEC SUBMISSIONS
# ============================================================

def discover_submissions():

    discovered = {}
    warnings = []
    errors = []

    for path in sorted(RAW.rglob("*.json")):

        try:

            raw = path.read_bytes()

            payload = json.loads(raw)

        except (OSError, ValueError) as error:

            warnings.append(
                f"Nie odczytano JSON: {path.name}: {error}"
            )

            continue

        if not isinstance(payload, dict):

            continue

        filings = payload.get("filings")

        if not isinstance(filings, dict):

            continue

        recent = filings.get("recent")

        if not isinstance(recent, dict):

            continue

        cik = str(
            payload.get("cik", "")
        ).zfill(10)

        if cik not in CIK_TO_TICKER:

            continue

        sha256 = hashlib.sha256(
            raw
        ).hexdigest()

        if cik in discovered:

            if discovered[cik]["sha256"] != sha256:

                errors.append(
                    f"Rozne pliki submissions "
                    f"dla tego samego CIK: {cik}"
                )

            else:

                warnings.append(
                    f"Identyczny duplikat submissions: {cik}"
                )

            continue

        discovered[cik] = {

            "path": path,

            "sha256": sha256,

            "entity_name": payload.get(
                "name", ""
            ),

            "recent": recent,

        }

    return discovered, warnings, errors


# ============================================================
# KONTROLA STRUKTURY SEC
# ============================================================

def validate_recent(recent):

    required = [

        "form",
        "filingDate",
        "items",
        "accessionNumber",
        "primaryDocument",

    ]

    for field in required:

        if not isinstance(
            recent.get(field), list
        ):

            raise ValueError(
                f"Brak tablicy SEC: {field}"
            )

    count = len(recent["form"])

    for field in required:

        if len(recent[field]) != count:

            raise ValueError(
                f"Niezgodna dlugosc tablicy: {field}"
            )

    for field in [

        "reportDate",
        "acceptanceDateTime",
        "primaryDocDescription",

    ]:

        if field in recent:

            if (
                not isinstance(recent[field], list)
                or len(recent[field]) != count
            ):

                raise ValueError(
                    f"Niezgodna tablica: {field}"
                )

    return count


# ============================================================
# BEZPIECZNY ODCZYT POLA
# ============================================================

def get_field(recent, field, index):

    values = recent.get(field, [])

    if index >= len(values):

        return ""

    value = values[index]

    return "" if value is None else str(value)


# ============================================================
# EKSTRAKCJA KANDYDATOW EVENT STUDY
# ============================================================

def extract_candidates(cik, source):

    ticker = CIK_TO_TICKER[cik]

    recent = source["recent"]

    count = validate_recent(recent)

    rows = []
    warnings = []

    for index in range(count):

        form = get_field(
            recent, "form", index
        )

        if form != "8-K":

            continue

        filing_date = get_field(
            recent, "filingDate", index
        )

        filed = date.fromisoformat(
            filing_date
        )

        if not START_DATE <= filed <= END_DATE:

            continue

        if filed > CUTOFF:

            continue

        items = get_field(
            recent, "items", index
        )

        if not items:

            warnings.append(
                f"{ticker}: raport 8-K bez oznaczenia "
                f"Item z dnia {filing_date}"
            )

            continue

        if not ITEM_PATTERN.search(items):

            continue

        accession = get_field(
            recent, "accessionNumber", index
        )

        if not ACCESSION_PATTERN.fullmatch(
            accession
        ):

            raise ValueError(
                f"Nieprawidlowy accession: {accession}"
            )

        primary_document = get_field(
            recent, "primaryDocument", index
        )

        if not primary_document:

            raise ValueError(
                f"Brak dokumentu glownego: {accession}"
            )

        report_date = get_field(
            recent, "reportDate", index
        )

        acceptance = get_field(
            recent, "acceptanceDateTime", index
        )

        description = get_field(
            recent, "primaryDocDescription", index
        )

        accession_clean = accession.replace(
            "-", ""
        )

        base_url = (

            "https://www.sec.gov/Archives/edgar/data/"

            f"{int(cik)}/{accession_clean}/"

        )

        filing_index_url = (

            base_url

            + f"{accession}-index.html"

        )

        primary_document_url = (

            base_url

            + quote(primary_document, safe="/")

        )

        if not acceptance:

            warnings.append(
                f"{ticker}: brak acceptanceDateTime "
                f"dla {accession}"
            )

        row = {

            "ticker": ticker,

            "company": COMPANIES[ticker]["name"],

            "sec_entity_name": source["entity_name"],

            "cik": cik,

            "form": form,

            "items": items,

            "filing_date": filing_date,

            "report_date": report_date,

            "acceptance_datetime": acceptance,

            "accession_number": accession,

            "primary_document": primary_document,

            "primary_doc_description": description,

            "filing_index_url": filing_index_url,

            "primary_document_url": primary_document_url,

            "source_file": source["path"].relative_to(
                ROOT
            ).as_posix(),

            "source_sha256": source["sha256"],

            "event_type": "EARNINGS_ANNOUNCEMENT_CANDIDATE",

            "verification_status": "UNVERIFIED",

            "announcement_datetime": "",

            "event_trading_date": "",

        }

        rows.append(row)

    return rows, warnings


# ============================================================
# PROGRAM GLOWNY
# ============================================================

def main():

    print("=" * 75)
    print("FINANCIAL ANALYSIS PROJECT")
    print("EVENT STUDY - SEC EVENT IDENTIFICATION")
    print("=" * 75)

    print(
        f"Okres wyszukiwania: "
        f"{START_DATE} - {END_DATE}"
    )

    sources, warnings, errors = (
        discover_submissions()
    )

    missing_ciks = sorted(

        set(CIK_TO_TICKER) - set(sources)

    )

    if missing_ciks:

        errors.append(
            f"Brak plikow submissions: {missing_ciks}"
        )

    print(
        f"\nOdnalezione pliki SEC: "
        f"{len(sources)}/{len(CIK_TO_TICKER)}"
    )

    candidates = []
    seen = set()
    duplicates = 0

    for cik, source in sources.items():

        ticker = CIK_TO_TICKER[cik]

        print(
            f"\n{ticker} | CIK: {cik}"
        )

        print(
            f"  Podmiot SEC: {source['entity_name']}"
        )

        try:

            rows, row_warnings = extract_candidates(
                cik,
                source
            )

            warnings.extend(row_warnings)

            for row in rows:

                key = (

                    row["cik"],

                    row["accession_number"],

                )

                if key in seen:

                    duplicates += 1

                    errors.append(
                        f"Powtorzony raport: {key}"
                    )

                    continue

                seen.add(key)

                candidates.append(row)

                print(
                    f"  {row['filing_date']} | "
                    f"Item: {row['items']} | "
                    f"{row['accession_number']}"
                )

            print(
                f"  Znalezione raporty: {len(rows)}"
            )

        except Exception as error:

            errors.append(
                f"{ticker} ({cik}): {error}"
            )

            print(
                f"  FAIL: {error}"
            )

    candidates.sort(

        key=lambda row: (

            row["ticker"],

            row["filing_date"],

            row["accession_number"],

        )

    )


    # ========================================================
    # KONTROLA KOMPLETNOSCI
    # ========================================================

    company_results = []

    print("\n" + "=" * 75)
    print("KANDYDACI WEDLUG SPOLEK")
    print("=" * 75)

    for ticker in COMPANIES:

        rows = [

            row for row in candidates

            if row["ticker"] == ticker

        ]

        unique_accessions = {

            row["accession_number"]

            for row in rows

        }

        count = len(unique_accessions)

        status = (

            "CANDIDATES_FOUND"

            if count > 0

            else "NO_CANDIDATES"

        )

        if count == 0:

            errors.append(
                f"{ticker}: brak kandydatow Event Study"
            )

        elif count > 1:

            warnings.append(
                f"{ticker}: {count} kandydatow "
                "wymaga dalszej selekcji"
            )

        company_results.append({

            "ticker": ticker,

            "candidate_count": count,

            "status": status,

        })

        print(
            f"{ticker:6} | "
            f"{count:3} | "
            f"{status}"
        )

    covered = sum(

        item["candidate_count"] > 0

        for item in company_results

    )


    # ========================================================
    # ZAPIS KANDYDATOW
    # ========================================================

    temporary = OUTPUT.with_suffix(".csv.tmp")

    with temporary.open(

        "w",

        encoding="utf-8-sig",

        newline=""

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=COLUMNS

        )

        writer.writeheader()

        writer.writerows(candidates)

    temporary.replace(OUTPUT)

    output_sha256 = hashlib.sha256(

        OUTPUT.read_bytes()

    ).hexdigest()


    # ========================================================
    # RAPORT AUDYTU
    # ========================================================

    status = (

        "FAIL"

        if errors

        else "PASS_WITH_WARNINGS"

        if warnings

        else "PASS"

    )

    report = {

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "provider": "SEC EDGAR",

        "selection_rule": "Form 8-K Item 2.02",

        "search_start": START_DATE.isoformat(),

        "search_end": END_DATE.isoformat(),

        "cutoff": CUTOFF.isoformat(),

        "status": status,

        "expected_companies": len(COMPANIES),

        "covered_companies": covered,

        "expected_ciks": len(CIK_TO_TICKER),

        "available_ciks": len(sources),

        "candidate_rows": len(candidates),

        "verified_events": 0,

        "duplicate_filings": duplicates,

        "error_count": len(errors),

        "warning_count": len(warnings),

        "errors": errors,

        "warnings": warnings,

        "company_results": company_results,

        "output_file": OUTPUT.relative_to(
            ROOT
        ).as_posix(),

        "output_sha256": output_sha256,

    }

    AUDIT.write_text(

        json.dumps(

            report,

            indent=2,

            ensure_ascii=False

        ),

        encoding="utf-8"

    )


    # ========================================================
    # PODSUMOWANIE AUDYTU
    # ========================================================

    print("\n" + "=" * 75)
    print("PODSUMOWANIE IDENTYFIKACJI ZDARZEN")
    print("=" * 75)

    print(
        f"Spolki z kandydatami: "
        f"{covered}/{len(COMPANIES)}"
    )

    print(
        f"Pliki SEC: "
        f"{len(sources)}/{len(CIK_TO_TICKER)}"
    )

    print(
        f"Znalezione raporty 8-K: {len(candidates)}"
    )

    print("Zweryfikowane zdarzenia: 0")

    print(f"Duplikaty: {duplicates}")

    print(f"Bledy: {len(errors)}")

    print(f"Ostrzezenia: {len(warnings)}")

    print(f"Wynik audytu: {status}")

    for error in errors:

        print(f"BLAD: {error}")

    for warning in warnings:

        print(f"OSTRZEZENIE: {warning}")

    print(f"Plik CSV: {OUTPUT}")

    print(f"Raport audytu: {AUDIT}")

    print("=" * 75)

    return 1 if errors else 0


if __name__ == "__main__":

    raise SystemExit(main())