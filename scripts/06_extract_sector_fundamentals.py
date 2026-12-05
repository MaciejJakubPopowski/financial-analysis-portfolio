import csv
import hashlib
import json
import re
import unicodedata

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from pypdf import PdfReader


# ============================================================
# KONFIGURACJA PROJEKTU
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/raw/sector_data/fundamentals"

MANIFEST = SOURCE / "sector_fundamentals_manifest.json"

OUTPUT = ROOT / "data/processed/sector_fundamentals.csv"

AUDIT = ROOT / "results/sector_extraction_audit.json"

TEXT_OUTPUT = ROOT / "results/sector_extracted_text"

EXPECTED_DATE = "2026-09-30"

EXPECTED = {
    "XLK": ("Technology", "AAPL"),
    "XLF": ("Financials", "JPM"),
    "XLE": ("Energy", "XOM"),
    "XLV": ("Health Care", "JNJ"),
    "XLP": ("Consumer Staples", "WMT"),
    "XLY": ("Consumer Discretionary", "AMZN"),
    "XLI": ("Industrials", "CAT"),
    "XLC": ("Communication Services", "GOOGL"),
    "XLU": ("Utilities", "NEE"),
    "XLB": ("Materials", "NEM"),
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
AUDIT.parent.mkdir(parents=True, exist_ok=True)
TEXT_OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# WZORCE EKSTRAKCJI DANYCH
# ============================================================

NUMBER = (
    r"[+\-]?"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?"
)

PATTERNS = {

    "forward_pe":
        r"Price\s*/\s*Earnings\s+Ratio\s+FY\s*1",

    "price_to_book":
        r"Price\s*/\s*Book\s+Ratio",

    "dividend_yield_pct":
        r"Index\s+Dividend\s+Yield",

    "eps_growth_3_5y_pct":
        r"Est\.?\s*3\s*-\s*5\s+Year\s+EPS\s+Growth",

    "average_market_cap_usd_m":
        r"Average\s+Market\s+Cap\s*\(\s*M\s*\)",

    "number_of_holdings":
        r"Number\s+of\s+Holdings",

    "expense_ratio_pct":
        r"Gross\s+Expense\s+Ratio\s*\(\s*%\s*\)",

    "sec_yield_pct":
        r"30\s*Day\s+SEC\s+Yield\s*\(\s*%\s*\)",

}


# ============================================================
# NORMALIZACJA TEKSTU
# ============================================================

def normalize(text):

    text = unicodedata.normalize("NFKC", text)

    for char in ["\u2212", "\u2013", "\u2014", "\ue088"]:

        text = text.replace(char, "-")

    return text


# ============================================================
# EKSTRAKCJA POJEDYNCZEGO WSKAZNIKA
# ============================================================

def extract_metric(text, key, label):

    suffix = ""

    if key in (
        "dividend_yield_pct",
        "eps_growth_3_5y_pct"
    ):

        suffix = r"\s*%"

    currency = (
        r"\$?\s*"
        if key == "average_market_cap_usd_m"
        else ""
    )

    pattern = (
        label
        + r"\s*"
        + currency
        + "(" + NUMBER + ")"
        + r"(?![\d.,])"
        + suffix
    )

    matches = list(
        re.finditer(
            pattern,
            text,
            re.IGNORECASE
        )
    )

    if len(matches) != 1:

        raise ValueError(
            f"{key}: oczekiwano jednej wartosci, "
            f"znaleziono {len(matches)}"
        )

    match = matches[0]

    raw = match.group(1).replace(",", "")

    value = Decimal(raw)

    if not value.is_finite():

        raise ValueError(
            f"{key}: nieprawidlowa liczba"
        )

    return value, match.group(0)


# ============================================================
# WALIDACJA WARTOSCI FINANSOWYCH
# ============================================================

def validate_metrics(values):

    positive = [
        "average_market_cap_usd_m",
        "number_of_holdings",
    ]

    for key in positive:

        if values[key] <= 0:

            raise ValueError(
                f"{key}: wartosc musi byc dodatnia"
            )

    holdings = values["number_of_holdings"]

    if holdings != holdings.to_integral_value():

        raise ValueError(
            "Liczba skladnikow nie jest calkowita"
        )

    for key in [
        "dividend_yield_pct",
        "expense_ratio_pct",
    ]:

        if not Decimal("0") <= values[key] <= Decimal("100"):

            raise ValueError(
                f"{key}: nieprawidlowy zakres"
            )

    warnings = []

    for key in [
        "forward_pe",
        "price_to_book"
    ]:

        if values[key] <= 0:

            warnings.append(
                f"{key}: niedodatnia wartosc "
                "wymaga interpretacji"
            )

    if abs(values["sec_yield_pct"]) > 100:

        warnings.append(
            "Nietypowa wartosc SEC Yield"
        )

    if abs(values["eps_growth_3_5y_pct"]) > 100:

        warnings.append(
            "Nietypowa prognoza wzrostu EPS"
        )

    return warnings


# ============================================================
# WCZYTANIE MANIFESTU
# ============================================================

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8-sig")
)

files = manifest["files"]

if manifest.get("status") != "PASS":

    raise ValueError(
        "Manifest pobierania nie ma statusu PASS"
    )

if manifest.get("expected_report_date") != EXPECTED_DATE:

    raise ValueError(
        "Niezgodna data manifestu"
    )

if len(files) != len(EXPECTED):

    raise ValueError(
        "Nieprawidlowa liczba raportow"
    )

tickers = [item["ticker"] for item in files]

if (
    set(tickers) != set(EXPECTED)
    or len(set(tickers)) != len(tickers)
):

    raise ValueError(
        "Niezgodny zestaw tickerow"
    )


# ============================================================
# PROGRAM GLOWNY
# ============================================================

rows = []
audit_results = []

print("=" * 75)
print("FINANCIAL ANALYSIS PROJECT")
print("SECTOR FUNDAMENTALS - PDF EXTRACTION")
print("=" * 75)

for index, item in enumerate(files, start=1):

    ticker = item["ticker"]

    sector, company = EXPECTED[ticker]

    path = SOURCE / (
        f"{ticker}_factsheet_{EXPECTED_DATE}.pdf"
    )

    result = {
        "ticker": ticker,
        "file": path.relative_to(ROOT).as_posix(),
        "status": "FAIL",
        "warnings": [],
    }

    print(
        f"\n[{index}/10] {ticker} | {sector}"
    )

    try:

        # ----------------------------------------------------
        # KONTROLA METADANYCH
        # ----------------------------------------------------

        if item.get("status") != "PASS":

            raise ValueError(
                "Raport nie przeszedl audytu pobierania"
            )

        if item["sector"] != sector:

            raise ValueError(
                "Niezgodny sektor"
            )

        if item["company"] != company:

            raise ValueError(
                "Niezgodna spolka"
            )

        if item["report_date"] != EXPECTED_DATE:

            raise ValueError(
                "Niezgodna data w manifeście"
            )

        if item["file"] != path.relative_to(ROOT).as_posix():

            raise ValueError(
                "Niezgodna sciezka pliku"
            )

        # ----------------------------------------------------
        # KONTROLA INTEGRALNOSCI PDF
        # ----------------------------------------------------

        raw = path.read_bytes()

        if not raw.startswith(b"%PDF-"):

            raise ValueError(
                "Nieprawidlowy format PDF"
            )

        sha256 = hashlib.sha256(raw).hexdigest()

        if sha256 != item["sha256"]:

            raise ValueError(
                "Niezgodna suma kontrolna SHA-256"
            )

        if len(raw) != item["bytes"]:

            raise ValueError(
                "Niezgodny rozmiar pliku"
            )

        reader = PdfReader(path)

        if len(reader.pages) != item["pages"]:

            raise ValueError(
                "Niezgodna liczba stron"
            )

        # ----------------------------------------------------
        # EKSTRAKCJA PIERWSZEJ STRONY
        # ----------------------------------------------------

        text = normalize(
            reader.pages[0].extract_text() or ""
        )

        text_path = TEXT_OUTPUT / f"{ticker}_page1.txt"

        text_path.write_text(
            text,
            encoding="utf-8"
        )

        if not text.strip():

            raise ValueError(
                "Brak tekstu na pierwszej stronie"
            )

        if not re.search(
            rf"\b{re.escape(ticker)}\b",
            text
        ):

            raise ValueError(
                "Nie znaleziono tickera w PDF"
            )

        # ----------------------------------------------------
        # KONTROLA DATY RAPORTU
        # ----------------------------------------------------

        date_matches = re.findall(

            r"As\s+of\s*:?\s*"
            r"(\d{1,2}/\d{1,2}/\d{4})",

            text,
            re.IGNORECASE

        )

        dates = {

            datetime.strptime(
                value,
                "%m/%d/%Y"
            ).date().isoformat()

            for value in date_matches
        }

        if dates != {EXPECTED_DATE}:

            raise ValueError(
                f"Niezgodne daty raportu: {sorted(dates)}"
            )

        # ----------------------------------------------------
        # EKSTRAKCJA 8 WSKAZNIKOW
        # ----------------------------------------------------

        values = {}
        evidence = {}

        for key, label in PATTERNS.items():

            value, matched_text = extract_metric(
                text,
                key,
                label
            )

            values[key] = value

            evidence[key] = {

                "value": str(value),

                "page": 1,

                "matched_text": matched_text,

            }

            print(f"  {key}: {value}")

        warnings = validate_metrics(values)

        # ----------------------------------------------------
        # BUDOWANIE WIERSZA CSV
        # ----------------------------------------------------

        row = {

            "ticker": ticker,

            "company": company,

            "sector": sector,

            "report_date": EXPECTED_DATE,

            **{
                key: (
                    int(value)
                    if key == "number_of_holdings"
                    else str(value)
                )
                for key, value in values.items()
            },

            "provider": "State Street",

            "source_url": item["source_url"],

            "source_file": path.relative_to(
                ROOT
            ).as_posix(),

            "source_sha256": sha256,

        }

        rows.append(row)

        result.update({

            "status": (
                "PASS_WITH_WARNINGS"
                if warnings
                else "PASS"
            ),

            "report_date": EXPECTED_DATE,

            "sha256": sha256,

            "metrics_extracted": len(values),

            "metrics": evidence,

            "warnings": warnings,

        })

        print(f"  {result['status']}")

        for warning in warnings:

            print(f"  OSTRZEZENIE: {warning}")

    except Exception as error:

        result["error"] = str(error)

        print(f"  FAIL: {error}")

    audit_results.append(result)


# ============================================================
# KONTROLA KOMPLETNOSCI ZBIORU
# ============================================================

expected_metrics = len(EXPECTED) * len(PATTERNS)

extracted_metrics = sum(

    result.get("metrics_extracted", 0)

    for result in audit_results

)

failed = sum(

    result["status"] == "FAIL"

    for result in audit_results

)

warning_count = sum(

    len(result["warnings"])

    for result in audit_results

)

complete = (

    len(rows) == len(EXPECTED)

    and extracted_metrics == expected_metrics

    and failed == 0

)

status = (

    "FAIL" if not complete

    else "PASS_WITH_WARNINGS" if warning_count

    else "PASS"

)


# ============================================================
# ZAPIS CSV
# ============================================================

csv_sha256 = None

if complete:

    temporary = OUTPUT.with_suffix(".csv.tmp")

    with temporary.open(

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

    temporary.replace(OUTPUT)

    csv_sha256 = hashlib.sha256(

        OUTPUT.read_bytes()

    ).hexdigest()

else:

    print(
        "\nUWAGA: Nie zapisano nowego CSV. "
        "Nie uzywaj ewentualnego starszego pliku."
    )


# ============================================================
# ZAPIS RAPORTU AUDYTU
# ============================================================

report = {

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "provider": "State Street",

    "report_date": EXPECTED_DATE,

    "status": status,

    "expected_etfs": len(EXPECTED),

    "accepted_etfs": len(rows),

    "failed_etfs": failed,

    "expected_metrics": expected_metrics,

    "extracted_metrics": extracted_metrics,

    "warning_count": warning_count,

    "csv_written": complete,

    "csv_sha256": csv_sha256,

    "output_file": (
        OUTPUT.relative_to(ROOT).as_posix()
        if complete
        else None
    ),

    "results": audit_results,

}

AUDIT.write_text(

    json.dumps(

        report,

        indent=2,

        ensure_ascii=False

    ),

    encoding="utf-8"

)


# ============================================================
# PODSUMOWANIE
# ============================================================

print("\n" + "=" * 75)
print("PODSUMOWANIE EKSTRAKCJI FUNDAMENTOW")
print("=" * 75)

print(
    f"Zaakceptowane ETF: "
    f"{len(rows)}/{len(EXPECTED)}"
)

print(
    f"Pozyskane wskazniki: "
    f"{extracted_metrics}/{expected_metrics}"
)

print(f"Bledy: {failed}")

print(f"Ostrzezenia: {warning_count}")

print(f"Data raportow: {EXPECTED_DATE}")

print(f"Wynik audytu: {status}")

if complete:

    print(f"Plik CSV: {OUTPUT}")

print(f"Raport audytu: {AUDIT}")

print("=" * 75)

raise SystemExit(
    0 if complete else 1
)