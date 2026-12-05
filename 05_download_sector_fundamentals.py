import hashlib
import json
import re
import time

from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

from pypdf import PdfReader


# ============================================================
# KONFIGURACJA
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "data/raw/sector_data/fundamentals"
RESULTS = ROOT / "results"

OUTPUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

EXPECTED_DATE = "2026-09-30"

BASE_URL = (
    "https://www.ssga.com/library-content/"
    "products/factsheets/etfs/us/"
)

SECTORS = {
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

HEADERS = {
    "User-Agent": "FinancialAnalysisProject/1.0",
    "Accept": "application/pdf",
}

DATE_PATTERN = re.compile(
    r"As\s+of\s*:?\s*"
    r"(\d{1,2}/\d{1,2}/\d{4})",
    re.IGNORECASE
)


# ============================================================
# WALIDACJA RAPORTU PDF
# ============================================================

def validate_pdf(path, ticker):

    reader = PdfReader(path)

    if not reader.pages:
        raise ValueError("Pusty dokument PDF")

    text = reader.pages[0].extract_text() or ""

    if not text.strip():
        raise ValueError(
            "Brak tekstu na pierwszej stronie PDF"
        )

    if not re.search(
        rf"\b{re.escape(ticker)}\b",
        text,
        re.IGNORECASE
    ):
        raise ValueError(
            f"Nie potwierdzono tickera {ticker}"
        )

    date_match = DATE_PATTERN.search(text)

    if date_match is None:
        raise ValueError(
            "Nie rozpoznano daty raportu"
        )

    actual_date = datetime.strptime(
        date_match.group(1),
        "%m/%d/%Y"
    ).date().isoformat()

    if actual_date != EXPECTED_DATE:
        raise ValueError(
            f"Data raportu: {actual_date}; "
            f"oczekiwana: {EXPECTED_DATE}"
        )

    return {
        "report_date": actual_date,
        "pages": len(reader.pages),
    }


# ============================================================
# POBIERANIE RAPORTOW
# ============================================================

manifest = []
passed = 0

print("=" * 70)
print("FINANCIAL ANALYSIS PROJECT")
print("SECTOR FUNDAMENTALS - DATA COLLECTION")
print("=" * 70)

for index, (ticker, info) in enumerate(
    SECTORS.items(),
    start=1
):

    sector, company = info

    url = (
        BASE_URL
        + f"factsheet-us-en-{ticker.lower()}.pdf"
    )

    path = OUTPUT / (
        f"{ticker}_factsheet_{EXPECTED_DATE}.pdf"
    )

    temporary = path.with_suffix(".pdf.tmp")

    entry = {
        "ticker": ticker,
        "sector": sector,
        "company": company,
        "provider": "State Street",
        "source_url": url,
        "file": path.relative_to(ROOT).as_posix(),
    }

    print(
        f"\n[{index}/10] {ticker} | {sector}",
        flush=True
    )

    try:

        if path.exists():

            print("  Weryfikacja istniejacego pliku")

            metadata = validate_pdf(path, ticker)

            download_status = "existing"

        else:

            time.sleep(2)

            request = Request(
                url,
                headers=HEADERS
            )

            with urlopen(
                request,
                timeout=60
            ) as response:

                raw = response.read()

            if not raw.startswith(b"%PDF-"):
                raise ValueError(
                    "Odpowiedz nie jest dokumentem PDF"
                )

            temporary.write_bytes(raw)

            metadata = validate_pdf(
                temporary,
                ticker
            )

            temporary.replace(path)

            download_status = "downloaded"

        raw = path.read_bytes()

        entry.update(metadata)

        entry.update({
            "status": "PASS",
            "download_status": download_status,
            "bytes": len(raw),
            "sha256": hashlib.sha256(
                raw
            ).hexdigest(),
        })

        passed += 1

        print(
            f"  PASS: {ticker}"
        )

        print(
            f"  Data raportu: "
            f"{metadata['report_date']}"
        )

        print(
            f"  Liczba stron: "
            f"{metadata['pages']}"
        )

    except Exception as error:

        entry["status"] = "FAIL"
        entry["error"] = str(error)

        print(
            f"  BLAD: {error}",
            flush=True
        )

    finally:

        if temporary.exists():
            temporary.unlink()

    manifest.append(entry)


# ============================================================
# RAPORT KONTROLI JAKOSCI
# ============================================================

report = {

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "provider": "State Street",

    "expected_report_date": EXPECTED_DATE,

    "expected_etfs": len(SECTORS),

    "passed": passed,

    "failed": len(SECTORS) - passed,

    "status": (
        "PASS"
        if passed == len(SECTORS)
        else "FAIL"
    ),

    "files": manifest,

}

manifest_path = (
    OUTPUT / "sector_fundamentals_manifest.json"
)

audit_path = (
    RESULTS / "sector_fundamentals_audit.json"
)

for destination in [manifest_path, audit_path]:

    destination.write_text(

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

print("\n" + "=" * 70)
print("PODSUMOWANIE POBIERANIA RAPORTOW SEKTOROWYCH")
print("=" * 70)

print(f"Raporty poprawne: {passed}/10")
print(f"Testy FAIL: {10 - passed}")

print(
    f"Wymagana data raportow: {EXPECTED_DATE}"
)

print(
    f"Wynik audytu: {report['status']}"
)

print(
    f"Dane zapisano: {OUTPUT}"
)

print(
    f"Raport audytu: {audit_path}"
)

print("=" * 70)

raise SystemExit(
    0 if passed == len(SECTORS) else 1
)