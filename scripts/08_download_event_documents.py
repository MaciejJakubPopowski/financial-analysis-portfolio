import csv
import hashlib
import json
import os
import re
import time

from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from urllib.parse import quote, urlparse
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup


# ============================================================
# KONFIGURACJA PROJEKTU
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/processed/event_candidates.csv"

SOURCE_AUDIT = ROOT / "results/event_candidates_audit.json"

OUTPUT = ROOT / "data/raw/corporate_events/event_documents"

AUDIT = ROOT / "results/event_documents_audit.json"

MANIFEST = OUTPUT / "event_documents_manifest.json"

EXPECTED_TICKERS = set(
    "AAPL JPM XOM JNJ WMT AMZN CAT GOOGL NEE NEM".split()
)

NEW_YORK = ZoneInfo("America/New_York")

OUTPUT.mkdir(parents=True, exist_ok=True)
AUDIT.parent.mkdir(parents=True, exist_ok=True)

REQUEST_DELAY = 1.0

MAX_BYTES = 50 * 1024 * 1024


# ============================================================
# IDENTYFIKACJA UZYTKOWNIKA SEC
# ============================================================

EMAIL = os.environ.get(
    "SEC_EMAIL", ""
).strip()

if not EMAIL:

    EMAIL = input(
        "Podaj adres e-mail do identyfikacji SEC: "
    ).strip()

if not re.fullmatch(
    r"[^@\s]+@[^@\s]+\.[^@\s]+",
    EMAIL
):

    raise ValueError(
        "Nieprawidlowy adres e-mail"
    )

HEADERS = {

    "User-Agent": (
        f"FinancialAnalysisProject/1.0 {EMAIL}"
    ),

    "Accept": (
        "text/html,application/pdf,"
        "text/plain,*/*"
    ),

    "Accept-Encoding": "identity",

}


# ============================================================
# FUNKCJE POMOCNICZE
# ============================================================

class AccessBlocked(RuntimeError):
    pass


def sha256(raw):

    return hashlib.sha256(raw).hexdigest()


def relative(path):

    return path.relative_to(ROOT).as_posix()


def write_json(path, payload):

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


def save_original(path, raw):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if path.exists():

        if path.read_bytes() != raw:

            raise ValueError(
                f"Istniejacy dokument ma inna "
                f"zawartosc: {path.name}"
            )

        return

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_bytes(raw)

    temporary.replace(path)


def valid_sec_url(url):

    parsed = urlparse(url)

    return (

        parsed.scheme == "https"

        and parsed.netloc == "www.sec.gov"

        and parsed.path.startswith(
            "/Archives/edgar/data/"
        )

    )


# ============================================================
# POBIERANIE DANYCH SEC
# ============================================================

def download(url):

    if not valid_sec_url(url):

        raise ValueError(
            f"Niedozwolony adres: {url}"
        )

    time.sleep(REQUEST_DELAY)

    request = Request(

        url,

        headers=HEADERS

    )

    try:

        with urlopen(
            request,
            timeout=60
        ) as response:

            final_url = response.geturl()

            if not valid_sec_url(final_url):

                raise ValueError(
                    "Przekierowanie poza SEC Archives"
                )

            raw = response.read(
                MAX_BYTES + 1
            )

            content_type = response.headers.get(
                "Content-Type", ""
            )

    except HTTPError as error:

        if error.code in (403, 429):

            raise AccessBlocked(
                f"SEC ograniczyl dostep: HTTP {error.code}. "
                "Przerwano pobieranie."
            ) from error

        raise

    if not raw:

        raise ValueError(
            "Pusta odpowiedz SEC"
        )

    if len(raw) > MAX_BYTES:

        raise ValueError(
            "Dokument przekracza limit rozmiaru"
        )

    preview = raw[:10000].lower()

    blocked_patterns = [

        b"your request originates from",

        b"request rate threshold exceeded",

        b"<title>access denied",

    ]

    if any(
        item in preview
        for item in blocked_patterns
    ):

        raise AccessBlocked(
            "SEC zwrocil strone blokady dostepu"
        )

    return raw, content_type, final_url


# ============================================================
# EKSTRAKCJA TEKSTU HTML
# ============================================================

def extract_html(raw):

    soup = BeautifulSoup(
        raw,
        "html.parser"
    )

    for tag in soup.find_all(
        ["script", "style", "noscript"]
    ):

        tag.decompose()

    text = soup.get_text(
        separator="\n",
        strip=True
    )

    text = "\n".join(

        line.strip()

        for line in text.splitlines()

        if line.strip()

    )

    return soup, text


def normalize_space(text):

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


# ============================================================
# WCZYTANIE I AUDYT KANDYDATOW
# ============================================================

def load_candidates():

    raw = SOURCE.read_bytes()

    audit = json.loads(

        SOURCE_AUDIT.read_text(
            encoding="utf-8-sig"
        )

    )

    if audit["status"] not in (
        "PASS",
        "PASS_WITH_WARNINGS"
    ):

        raise ValueError(
            "Poprzedni audyt nie zostal zaliczony"
        )

    if sha256(raw) != audit["output_sha256"]:

        raise ValueError(
            "Niezgodna suma SHA-256 kandydatow"
        )

    with SOURCE.open(

        encoding="utf-8-sig",

        newline=""

    ) as file:

        rows = list(
            csv.DictReader(file)
        )

    tickers = [

        row["ticker"]

        for row in rows

    ]

    if (

        len(rows) != 10

        or set(tickers) != EXPECTED_TICKERS

        or len(set(tickers)) != 10

    ):

        raise ValueError(
            "Nieprawidlowy zestaw spolek"
        )

    accessions = set()

    for row in rows:

        if row["form"] != "8-K":

            raise ValueError(
                "Nieprawidlowy rodzaj formularza"
            )

        if not re.search(
            r"(?<![\d.])2\.02(?![\d.])",
            row["items"]
        ):

            raise ValueError(
                "Brak Item 2.02"
            )

        accession = row["accession_number"]

        if not re.fullmatch(
            r"\d{10}-\d{2}-\d{6}",
            accession
        ):

            raise ValueError(
                "Nieprawidlowy accession number"
            )

        if accession in accessions:

            raise ValueError(
                "Powtorzony accession number"
            )

        accessions.add(accession)

    return rows, sha256(raw)


# ============================================================
# POBIERANIE INDEKSU RAPORTU
# ============================================================

def get_filing_index(row, base_url):

    accession = row["accession_number"]

    urls = [

        base_url + f"{accession}-index.htm",

        base_url + f"{accession}-index.html",

    ]

    for url in urls:

        try:

            raw, content_type, final_url = (
                download(url)
            )

            soup, text = extract_html(raw)

            flat = normalize_space(text)

            if accession not in flat:

                raise ValueError(
                    "Niezgodny numer raportu w indeksie"
                )

            if not re.search(
                r"Item\s+2\.02",
                flat,
                re.IGNORECASE
            ):

                raise ValueError(
                    "Brak Item 2.02 w indeksie SEC"
                )

            filing_match = re.search(

                r"Filing Date\s+"
                r"(\d{4}-\d{2}-\d{2})",

                flat,

                re.IGNORECASE

            )

            if (

                filing_match is None

                or filing_match.group(1)
                != row["filing_date"]

            ):

                raise ValueError(
                    "Niezgodna data zlozenia raportu"
                )

            report_match = re.search(

                r"Period of Report\s+"
                r"(\d{4}-\d{2}-\d{2})",

                flat,

                re.IGNORECASE

            )

            if (

                report_match is None

                or report_match.group(1)
                != row["report_date"]

            ):

                raise ValueError(
                    "Niezgodna data zdarzenia SEC"
                )

            accepted_match = re.search(

                r"Accepted\s+"
                r"(\d{4}-\d{2}-\d{2}"
                r"\s+\d{2}:\d{2}:\d{2})",

                flat,

                re.IGNORECASE

            )

            if accepted_match is None:

                raise ValueError(
                    "Brak czasu przyjecia raportu"
                )

            accepted_utc = datetime.fromisoformat(

                row["acceptance_datetime"].replace(
                    "Z", "+00:00"
                )

            )

            if accepted_utc.tzinfo is None:

                raise ValueError(
                    "Brak strefy czasowej SEC"
                )

            accepted_et = accepted_utc.astimezone(
                NEW_YORK
            )

            expected_time = accepted_et.strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            if accepted_match.group(1) != expected_time:

                raise ValueError(
                    "Niezgodny czas przyjecia raportu SEC"
                )

            return {

                "raw": raw,

                "soup": soup,

                "text": text,

                "url": final_url,

                "content_type": content_type,

                "accepted_et": (
                    accepted_et.isoformat()
                ),

            }

        except HTTPError as error:

            if error.code != 404:

                raise

    raise ValueError(
        "Nie znaleziono indeksu raportu"
    )


# ============================================================
# IDENTYFIKACJA DOKUMENTOW I ZALACZNIKOW
# ============================================================

def identify_documents(soup, base_url):

    documents = {}

    for tr in soup.find_all("tr"):

        cells = tr.find_all("td")

        if len(cells) < 5:

            continue

        doc_type = cells[3].get_text(
            strip=True
        ).upper()

        is_primary = doc_type == "8-K"

        is_exhibit = bool(

            re.fullmatch(
                r"EX-99(?:\.\d+)?",
                doc_type
            )

        )

        if not (is_primary or is_exhibit):

            continue

        link = cells[2].find("a")

        if link is None:

            continue

        filename = link.get_text(
            strip=True
        )

        if not re.fullmatch(
            r"[A-Za-z0-9_.-]+",
            filename
        ):

            raise ValueError(
                f"Nieprawidlowa nazwa: {filename}"
            )

        if filename in (".", ".."):

            raise ValueError(
                "Nieprawidlowa nazwa dokumentu"
            )

        extension = Path(
            filename
        ).suffix.lower()

        if extension not in (

            ".htm",
            ".html",
            ".pdf",
            ".txt"

        ):

            raise ValueError(
                f"Nieobslugiwany format: {filename}"
            )

        documents[filename] = {

            "filename": filename,

            "document_type": doc_type,

            "description": cells[1].get_text(
                " ", strip=True
            ),

            "url": base_url + quote(filename),

        }

    return list(
        documents.values()
    )


# ============================================================
# POBIERANIE POJEDYNCZEGO DOKUMENTU
# ============================================================

def download_document(document, folder):

    raw, content_type, final_url = download(
        document["url"]
    )

    filename = document["filename"]

    path = folder / filename

    extension = path.suffix.lower()

    text = ""

    text_path = None

    text_sha256 = None

    if extension in (".html", ".htm"):

        preview = raw[:10000].lower()

        if (

            b"<html" not in preview

            and b"<!doctype html" not in preview

        ):

            raise ValueError(
                f"Nieprawidlowy HTML: {filename}"
            )

        _, text = extract_html(raw)

        if len(text) < 100:

            raise ValueError(
                f"Zbyt malo tekstu: {filename}"
            )

    elif extension == ".pdf":

        if not raw.startswith(b"%PDF-"):

            raise ValueError(
                f"Nieprawidlowy PDF: {filename}"
            )

    elif extension == ".txt":

        text = raw.decode(
            "utf-8",
            errors="replace"
        )

    save_original(path, raw)

    if text:

        text_path = folder / (
            filename + ".extracted.txt"
        )

        text_path.write_text(
            text,
            encoding="utf-8"
        )

        text_sha256 = sha256(
            text_path.read_bytes()
        )

    return {

        **document,

        "final_url": final_url,

        "content_type": content_type,

        "file": relative(path),

        "bytes": len(raw),

        "sha256": sha256(raw),

        "text_file": (
            relative(text_path)
            if text_path is not None
            else None
        ),

        "text_sha256": text_sha256,

        "text_characters": len(text),

        "status": "PASS",

    }


# ============================================================
# OBSLUGA POJEDYNCZEGO ZDARZENIA
# ============================================================

def process_company(row):

    ticker = row["ticker"]

    cik = row["cik"]

    accession = row["accession_number"]

    accession_clean = accession.replace(
        "-", ""
    )

    base_url = (

        "https://www.sec.gov/Archives/edgar/data/"

        f"{int(cik)}/{accession_clean}/"

    )

    expected_primary = (

        base_url

        + quote(row["primary_document"])

    )

    if row["primary_document_url"] != expected_primary:

        raise ValueError(
            "Niezgodny adres glownego dokumentu"
        )

    folder = OUTPUT / ticker / accession

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    index = get_filing_index(
        row,
        base_url
    )

    index_path = folder / "filing_index.html"

    save_original(
        index_path,
        index["raw"]
    )

    index_text_path = folder / "filing_index.txt"

    index_text_path.write_text(
        index["text"],
        encoding="utf-8"
    )

    documents = identify_documents(
        index["soup"],
        base_url
    )

    primary = [

        item for item in documents

        if item["document_type"] == "8-K"

    ]

    exhibits = [

        item for item in documents

        if item["document_type"].startswith(
            "EX-99"
        )

    ]

    if len(primary) != 1:

        raise ValueError(
            "Brak jednoznacznego formularza 8-K"
        )

    if primary[0]["filename"] != row["primary_document"]:

        raise ValueError(
            "Niezgodna nazwa formularza 8-K"
        )

    if not exhibits:

        raise ValueError(
            "Nie znaleziono zalacznikow EX-99; "
            "wymagana reczna weryfikacja"
        )

    downloaded = []

    for document in primary + exhibits:

        result = download_document(

            document,

            folder

        )

        downloaded.append(result)

        print(

            f"  {result['document_type']} | "

            f"{result['filename']} | "

            f"{result['bytes']:,} bytes",

            flush=True

        )

    warnings = []

    if not any(

        item["document_type"] == "EX-99.1"

        for item in downloaded

    ):

        warnings.append(
            "Brak zalacznika EX-99.1"
        )

    if any(

        item["text_file"] is None

        for item in downloaded

    ):

        warnings.append(
            "Dokument wymaga dodatkowej "
            "ekstrakcji tekstu"
        )

    return {

        "ticker": ticker,

        "company": row["company"],

        "cik": cik,

        "accession_number": accession,

        "filing_date": row["filing_date"],

        "report_date": row["report_date"],

        "acceptance_datetime_utc": (
            row["acceptance_datetime"]
        ),

        "acceptance_datetime_et": (
            index["accepted_et"]
        ),

        "announcement_datetime": None,

        "event_trading_date": None,

        "index": {

            "url": index["url"],

            "file": relative(index_path),

            "bytes": len(index["raw"]),

            "sha256": sha256(index["raw"]),

            "text_file": relative(index_text_path),

            "text_sha256": sha256(
                index_text_path.read_bytes()
            ),

        },

        "primary_documents": len(primary),

        "exhibits": len(exhibits),

        "documents": downloaded,

        "warnings": warnings,

        "verification_status": (
            "DOCUMENTS_DOWNLOADED"
        ),

        "status": (

            "PASS_WITH_WARNINGS"

            if warnings

            else "PASS"

        ),

    }


# ============================================================
# PROGRAM GLOWNY
# ============================================================

def main():

    candidates, candidates_hash = (
        load_candidates()
    )

    results = []

    access_blocked = False

    print("=" * 75)

    print("FINANCIAL ANALYSIS PROJECT")

    print("EVENT STUDY - DOCUMENT COLLECTION")

    print("=" * 75)

    for index, row in enumerate(
        candidates,
        start=1
    ):

        ticker = row["ticker"]

        print(

            f"\n[{index}/10] {ticker} | "

            f"{row['accession_number']}",

            flush=True

        )

        if access_blocked:

            result = {

                "ticker": ticker,

                "status": "SKIPPED",

                "error": (
                    "Pominieto po ograniczeniu "
                    "dostepu przez SEC"
                ),

            }

        else:

            try:

                result = process_company(
                    row
                )

                print(
                    f"  {result['status']}"
                )

            except AccessBlocked as error:

                access_blocked = True

                result = {

                    "ticker": ticker,

                    "status": "FAIL",

                    "error": str(error),

                }

                print(f"  FAIL: {error}")

            except Exception as error:

                result = {

                    "ticker": ticker,

                    "status": "FAIL",

                    "error": str(error),

                }

                print(f"  FAIL: {error}")

        results.append(result)


    # ========================================================
    # PODSUMOWANIE WYNIKOW
    # ========================================================

    accepted = [

        result for result in results

        if result["status"] in (

            "PASS",
            "PASS_WITH_WARNINGS"

        )

    ]

    primary_count = sum(

        result["primary_documents"]

        for result in accepted

    )

    exhibit_count = sum(

        result["exhibits"]

        for result in accepted

    )

    warning_count = sum(

        len(result.get("warnings", []))

        for result in results

    )

    failed = sum(

        result["status"] == "FAIL"

        for result in results

    )

    skipped = sum(

        result["status"] == "SKIPPED"

        for result in results

    )

    original_files = (

        len(accepted)

        + primary_count

        + exhibit_count

    )

    complete = (

        len(accepted) == 10

        and primary_count == 10

        and exhibit_count >= 10

        and failed == 0

        and skipped == 0

    )

    status = (

        "FAIL"

        if not complete

        else "PASS_WITH_WARNINGS"

        if warning_count

        else "PASS"

    )


    # ========================================================
    # ZAPIS MANIFESTU I RAPORTU
    # ========================================================

    report = {

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "provider": "SEC EDGAR",

        "candidate_csv_sha256": candidates_hash,

        "expected_companies": 10,

        "accepted_companies": len(accepted),

        "filing_indexes": len(accepted),

        "primary_documents": primary_count,

        "exhibits": exhibit_count,

        "original_files": original_files,

        "failed_companies": failed,

        "skipped_companies": skipped,

        "warning_count": warning_count,

        "verified_announcement_times": 0,

        "verified_event_trading_dates": 0,

        "access_blocked": access_blocked,

        "status": status,

        "results": results,

    }

    write_json(
        MANIFEST,
        report
    )

    write_json(
        AUDIT,
        report
    )


    # ========================================================
    # WYNIK KONCOWY
    # ========================================================

    print("\n" + "=" * 75)

    print("PODSUMOWANIE POBIERANIA EVENT STUDY")

    print("=" * 75)

    print(
        f"Zaakceptowane spolki: "
        f"{len(accepted)}/10"
    )

    print(
        f"Indeksy SEC: {len(accepted)}/10"
    )

    print(
        f"Formularze 8-K: {primary_count}/10"
    )

    print(
        f"Zalaczniki EX-99: {exhibit_count}"
    )

    print(
        f"Oryginalne dokumenty "
        f"zaakceptowanych spolek: {original_files}"
    )

    print(
        "Zweryfikowane godziny publikacji: 0/10"
    )

    print(
        f"Bledy: {failed}"
    )

    print(
        f"Pominiete spolki: {skipped}"
    )

    print(
        f"Ostrzezenia: {warning_count}"
    )

    print(
        f"Wynik audytu: {status}"
    )

    print(
        f"Folder dokumentow: {OUTPUT}"
    )

    print(
        f"Manifest: {MANIFEST}"
    )

    print(
        f"Raport audytu: {AUDIT}"
    )

    print("=" * 75)

    return 0 if complete else 1


if __name__ == "__main__":

    raise SystemExit(main())