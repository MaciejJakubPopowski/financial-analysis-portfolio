
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


# ============================================================
# KONFIGURACJA PROJEKTU
# ============================================================

COMPANIES = {
    "AAPL": [
        ("AAPL", "0000320193", False),
    ],
    "JPM": [
        ("JPM", "0000019617", False),
    ],
    "XOM": [
        ("XOM_legacy", "0000034088", True),
        ("XOM", "0002115436", False),
    ],
    "JNJ": [
        ("JNJ", "0000200406", False),
    ],
    "WMT": [
        ("WMT", "0000104169", False),
    ],
    "AMZN": [
        ("AMZN", "0001018724", False),
    ],
    "CAT": [
        ("CAT", "0000018230", False),
    ],
    "GOOGL": [
        ("GOOGL", "0001652044", False),
    ],
    "NEE": [
        ("NEE", "0000753308", False),
    ],
    "NEM": [
        ("NEM", "0001164727", False),
    ],
}

BASE = "https://data.sec.gov"

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

FACTS = RAW / "financial_statements"
EVENTS = RAW / "corporate_events"

HISTORY_START = "2021-01-01"
CUTOFF = "2026-10-31"

REQUEST_DELAY = 1.0
TIMEOUT = 90


# ============================================================
# WALIDACJA HISTORII RAPORTOW
# ============================================================

def validate_history(data):

    keys = (
        "accessionNumber",
        "filingDate",
        "form",
        "primaryDocument",
    )

    lengths = [len(data[key]) for key in keys]

    if len(set(lengths)) != 1 or not lengths[0]:
        raise ValueError(
            "Nieprawidlowa struktura historii raportow"
        )


# ============================================================
# WALIDACJA TOZSAMOSCI SPOLKI
# ============================================================

def validate_company(
    data,
    cik,
    ticker,
    kind,
    legacy=False
):

    if int(data["cik"]) != int(cik):
        raise ValueError(
            f"{ticker}: niezgodny numer CIK"
        )

    if kind == "facts":

        if not data.get("facts", {}).get("us-gaap"):
            raise ValueError(
                f"{ticker}: brak danych US GAAP"
            )

    if kind == "submissions":

        name = data.get("name", "").upper()
        tickers = data.get("tickers", [])

        if legacy:

            if (
                ticker != "XOM"
                or int(cik) != 34088
                or "EXXONMOBIL"
                not in name.replace(" ", "")
            ):
                raise ValueError(
                    "Nieprawidlowy historyczny podmiot"
                )

            print(
                "  XOM: potwierdzono historyczny CIK",
                flush=True
            )

        else:

            if ticker not in tickers:
                raise ValueError(
                    f"{ticker}: ticker niezgodny z SEC. "
                    f"Otrzymane tickery: {tickers}"
                )

        validate_history(
            data["filings"]["recent"]
        )


# ============================================================
# POBIERANIE DANYCH
# ============================================================

def fetch(url, path, headers, validate, manifest):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cached = path.exists()

    if cached:

        raw = path.read_bytes()

        print(
            f"  ISTNIEJE: {path.name}",
            flush=True
        )

    else:

        time.sleep(REQUEST_DELAY)

        request = Request(
            url,
            headers=headers
        )

        with urlopen(
            request,
            timeout=TIMEOUT
        ) as response:

            raw = response.read()

    data = json.loads(raw)

    validate(data)

    if not cached:

        temporary = path.with_suffix(
            ".json.tmp"
        )

        temporary.write_bytes(raw)

        temporary.replace(path)

        print(
            f"  POBRANO: {path.name}",
            flush=True
        )

    manifest.append({

        "path": path.relative_to(
            ROOT
        ).as_posix(),

        "url": url,

        "sha256": hashlib.sha256(
            raw
        ).hexdigest(),

        "bytes": len(raw),

        "status": (
            "existing"
            if cached
            else "downloaded"
        ),

        "file_modified_utc":
            datetime.fromtimestamp(
                path.stat().st_mtime,
                timezone.utc
            ).isoformat(),

    })

    return data


# ============================================================
# POBIERANIE DANYCH JEDNEGO PODMIOTU SEC
# ============================================================

def download_company(
    ticker,
    file_prefix,
    cik,
    legacy,
    headers,
    manifest
):

    print(
        f"\n  Podmiot SEC: {file_prefix}"
        f" | CIK: {cik}",
        flush=True
    )

    submissions = fetch(

        f"{BASE}/submissions/CIK{cik}.json",

        EVENTS /
        f"{file_prefix}_submissions.json",

        headers,

        lambda data: validate_company(
            data,
            cik,
            ticker,
            "submissions",
            legacy
        ),

        manifest,

    )

    fetch(

        f"{BASE}/api/xbrl/"
        f"companyfacts/CIK{cik}.json",

        FACTS /
        f"{file_prefix}_companyfacts.json",

        headers,

        lambda data: validate_company(
            data,
            cik,
            ticker,
            "facts",
            legacy
        ),

        manifest,

    )

    archives = submissions["filings"].get(
        "files", []
    )

    for archive in archives:

        if archive["filingTo"] < HISTORY_START:
            continue

        if archive["filingFrom"] > CUTOFF:
            continue

        name = archive["name"]

        if (
            Path(name).name != name
            or not name.endswith(".json")
        ):
            raise ValueError(
                "Nieprawidlowa nazwa archiwum SEC"
            )

        fetch(

            f"{BASE}/submissions/{name}",

            EVENTS /
            f"{file_prefix}_{name}",

            headers,

            validate_history,

            manifest,

        )


# ============================================================
# PROGRAM GLOWNY
# ============================================================

def main():

    if not RAW.is_dir():

        raise SystemExit(
            "Umiesc skrypt w folderze scripts projektu."
        )

    FACTS.mkdir(
        parents=True,
        exist_ok=True
    )

    EVENTS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("FINANCIAL ANALYSIS PROJECT")
    print("SEC EDGAR - DATA COLLECTION V2")
    print("=" * 65)

    email = input(
        "Podaj swoj adres e-mail do naglowka SEC: "
    ).strip()

    if (
        "@" not in email
        or any(c.isspace() for c in email)
    ):

        raise SystemExit(
            "Podaj poprawny adres e-mail."
        )

    headers = {
        "User-Agent":
            f"FinancialAnalysisProject {email}",
        "Accept":
            "application/json",
    }

    manifest = []
    completed = []
    errors = []

    for index, (ticker, entities) in enumerate(
        COMPANIES.items(),
        start=1
    ):

        print("\n" + "-" * 65)

        print(
            f"[{index}/{len(COMPANIES)}] {ticker}",
            flush=True
        )

        try:

            for file_prefix, cik, legacy in entities:

                download_company(

                    ticker,
                    file_prefix,
                    cik,
                    legacy,
                    headers,
                    manifest,

                )

            completed.append(ticker)

            print(
                f"\nOK: {ticker}",
                flush=True
            )

        except HTTPError as error:

            message = (
                f"{ticker}: HTTP {error.code} "
                f"- {error.reason}"
            )

            errors.append(message)

            print(
                f"\nBLAD: {message}",
                flush=True
            )

            if error.code in (403, 429):

                print(
                    "SEC ograniczyl dostep. "
                    "Pobieranie zostaje przerwane."
                )

                break

        except (

            URLError,
            TimeoutError,
            OSError,
            ValueError,
            KeyError,
            TypeError,

        ) as error:

            message = f"{ticker}: {error}"

            errors.append(message)

            print(
                f"\nBLAD: {message}",
                flush=True
            )

            print(
                "Przechodze do kolejnej spolki."
            )


    # ========================================================
    # REJESTR ZRODEL I KONTROLA JAKOSCI
    # ========================================================

    manifest_data = {

        "version": "2.0",

        "run_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "analysis_cutoff": CUTOFF,

        "companies_expected":
            len(COMPANIES),

        "companies_completed":
            len(completed),

        "completed_tickers":
            completed,

        "errors":
            errors,

        "corporate_reorganizations": {

            "XOM": {

                "effective_date":
                    "2026-07-01",

                "historical_cik":
                    "0000034088",

                "current_cik":
                    "0002115436",

                "historical_prefix":
                    "XOM_legacy",

                "current_prefix":
                    "XOM",

                "source":
                    "https://www.sec.gov/Archives/"
                    "edgar/data/2115436/"
                    "000119312526291990/"
                    "d71068d8k12b.htm",

            }

        },

        "files": manifest,

    }

    manifest_path = FACTS / "sec_manifest.json"

    manifest_path.write_text(

        json.dumps(
            manifest_data,
            indent=2,
            ensure_ascii=False
        ),

        encoding="utf-8"

    )


    # ========================================================
    # PODSUMOWANIE
    # ========================================================

    print("\n" + "=" * 65)
    print("PODSUMOWANIE POBIERANIA")
    print("=" * 65)

    print(
        f"Spolki zakonczone: "
        f"{len(completed)}/{len(COMPANIES)}"
    )

    print(
        f"Pliki danych sprawdzone: "
        f"{len(manifest)}"
    )

    print(
        f"Liczba bledow: {len(errors)}"
    )

    if completed:

        print(
            "\nPoprawnie pobrane spolki:"
        )

        for ticker in completed:
            print(f"  OK: {ticker}")

    if errors:

        print("\nWYKRYTE BLEDY:")

        for error in errors:
            print(f"  {error}")

    print(
        f"\nDane finansowe: {FACTS}"
    )

    print(
        f"Dane korporacyjne: {EVENTS}"
    )

    print(
        f"Rejestr zrodel: {manifest_path}"
    )

    print("=" * 65)

    if (
        len(completed) == len(COMPANIES)
        and not errors
    ):

        print(
            "SUKCES: Pobrano dane wszystkich 10 spolek."
        )

        return 0

    print(
        "UWAGA: Nie wszystkie dane zostaly pobrane."
    )

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
