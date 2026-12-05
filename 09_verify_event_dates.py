import csv
import hashlib
import json

from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import date, datetime, timedelta, time, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo


# ============================================================
# KONFIGURACJA PROJEKTU
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data/raw"

STOOQ = RAW / "stooq"

FRED = RAW / "fred/SP500.csv"

CANDIDATES = ROOT / "data/processed/event_candidates.csv"

DOCUMENTS = (
    RAW / "corporate_events/event_documents"
)

MANIFEST = (
    DOCUMENTS / "event_documents_manifest.json"
)

PREVIOUS_AUDIT = (
    ROOT / "results/event_documents_audit.json"
)

OUTPUT = (
    ROOT / "data/processed/event_dates_verified.csv"
)

WINDOW_OUTPUT = (
    ROOT / "data/processed/event_window_sessions.csv"
)

AUDIT = (
    ROOT / "results/event_dates_audit.json"
)

START_DATE = date(2025, 11, 1)
CUTOFF = date(2026, 10, 31)

NY = ZoneInfo("America/New_York")

ESTIMATION_OFFSETS = list(range(-150, -30))
EVENT_OFFSETS = list(range(-10, 11))

ALL_OFFSETS = ESTIMATION_OFFSETS + EVENT_OFFSETS

CALENDAR_SOURCE = (
    "https://www.nyse.com/trade/hours-calendars"
)


# ============================================================
# OFICJALNE DNI WOLNE OD HANDLU
# ============================================================

HOLIDAYS = {
    date.fromisoformat(value)
    for value in [
        "2025-11-27",
        "2025-12-25",
        "2026-01-01",
        "2026-01-19",
        "2026-02-16",
        "2026-04-03",
        "2026-05-25",
        "2026-06-19",
        "2026-07-03",
        "2026-09-07",
    ]
}

EARLY_CLOSES = {
    date(2025, 11, 28),
    date(2025, 12, 24),
}


# ============================================================
# ZWERYFIKOWANE INFORMACJE O PUBLIKACJACH
# ============================================================

EVENTS = {

    "AAPL": (
        "2026-07-30",
        "16:30",
        "AMC",
        "PUBLICATION_TIMESTAMP",
        "https://www.stockwatch.com/News/Item/U-b20260730284687-U%21AAPL-20260730/U/AAPL",
    ),

    "JPM": (
        "2026-07-14",
        "06:38",
        "BMO",
        "PUBLICATION_TIMESTAMP",
        "https://www.nasdaq.com/press-release/jpmorganchase-reports-second-quarter-2026-financial-results-2026-07-14",
    ),

    "XOM": (
        "2026-07-31",
        "06:30",
        "BMO",
        "PUBLICATION_TIMESTAMP",
        "https://www.nasdaq.com/press-release/exxonmobil-announces-second-quarter-2026-results-2026-07-31",
    ),

    "JNJ": (
        "2026-07-15",
        "06:20",
        "BMO",
        "PUBLICATION_TIMESTAMP",
        "https://www.nasdaq.com/press-release/johnson-johnson-reports-q2-2026-results-raises-2026-outlook-2026-07-15",
    ),

    "WMT": (
        "2026-08-20",
        "07:01",
        "BMO",
        "PUBLICATION_TIMESTAMP",
        "https://www.nasdaq.com/press-release/walmart-reports-revenue-growth-59-51-constant-currency-cc-2026-08-20",
    ),

    "AMZN": (
        "2026-07-30",
        "16:01",
        "AMC",
        "PUBLICATION_TIMESTAMP",
        "https://www.nasdaq.com/press-release/amazoncom-announces-second-quarter-results-2026-07-30",
    ),

    "CAT": (
        "2026-08-04",
        "06:30",
        "BMO",
        "PUBLICATION_TIMESTAMP",
        "https://www.prnewswire.com/news-releases/caterpillar-reports-second-quarter-2026-results-302841940.html",
    ),

    "GOOGL": (
        "2026-07-22",
        "",
        "AMC",
        "SESSION_CLASSIFICATION_ONLY",
        "https://www.thestreet.com/latest-news/alphabet-inc-googl-q2-2026-earnings-call-updates",
    ),

    "NEE": (
        "2026-07-24",
        "07:30",
        "BMO",
        "AVAILABILITY_NOTIFICATION",
        "https://www.prnewswire.com/news-releases/nextera-energy-second-quarter-2026-financial-results-available-on-companys-website-302833719.html",
    ),

    "NEM": (
        "2026-07-23",
        "16:05",
        "AMC",
        "PUBLICATION_TIMESTAMP",
        "https://www.nasdaq.com/press-release/newmont-reports-robust-second-quarter-2026-results-remains-track-achieve-full-year",
    ),

}


# ============================================================
# FUNKCJE POMOCNICZE
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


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


def write_csv(path, rows):

    require(
        bool(rows),
        "Proba zapisania pustego zbioru CSV"
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = path.with_suffix(".csv.tmp")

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

    temporary.replace(path)


# ============================================================
# KONTROLA PLIKOW Z KROKU 10B
# ============================================================

def verify_documents():

    manifest = read_json(MANIFEST)
    audit = read_json(PREVIOUS_AUDIT)

    require(
        manifest == audit,
        "Manifest i raport audytu sa rozne"
    )

    require(
        manifest["status"] in (
            "PASS",
            "PASS_WITH_WARNINGS"
        ),
        "Krok 10B nie zostal zaliczony"
    )

    require(
        manifest["candidate_csv_sha256"]
        == sha256(CANDIDATES),
        "Niezgodna suma SHA-256 kandydatow"
    )

    results = manifest["results"]

    tickers = [
        item["ticker"]
        for item in results
    ]

    require(
        len(tickers) == 10
        and set(tickers) == set(EVENTS),
        "Niezgodny zestaw spolek"
    )

    checked = 0

    for item in results:

        require(
            item["status"] in (
                "PASS",
                "PASS_WITH_WARNINGS"
            ),
            f"Niezaakceptowana spolka: {item['ticker']}"
        )

        for document in [
            item["index"],
            *item["documents"]
        ]:

            path = ROOT / document["file"]

            require(
                path.is_file(),
                f"Brak dokumentu: {path}"
            )

            require(
                sha256(path) == document["sha256"],
                f"Niezgodny SHA-256: {path.name}"
            )

            checked += 1

            text_file = document.get("text_file")

            if text_file:

                text_path = ROOT / text_file

                require(
                    sha256(text_path)
                    == document["text_sha256"],
                    f"Niezgodny SHA-256: {text_path.name}"
                )

                checked += 1

    require(
        checked == 72,
        f"Oczekiwano 72 plikow, sprawdzono {checked}"
    )

    return {
        item["ticker"]: item
        for item in results
    }, checked


# ============================================================
# ODNAJDYWANIE PLIKOW STOOQ
# ============================================================

def find_stooq(ticker):

    exact = STOOQ / f"{ticker.lower()}_us_d.csv"

    if exact.is_file():
        return exact

    alternatives = list(
        STOOQ.glob(
            f"{ticker.lower()}_us_d*.csv"
        )
    )

    require(
        len(alternatives) == 1,
        f"{ticker}: brak jednoznacznego pliku Stooq"
    )

    return alternatives[0]


# ============================================================
# WCZYTYWANIE NOTOWAN
# ============================================================

def load_prices(
    path,
    date_column,
    price_column,
    allow_missing=False
):

    prices = {}
    seen = set()

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        require(
            date_column in reader.fieldnames
            and price_column in reader.fieldnames,
            f"Niezgodne kolumny: {path.name}"
        )

        for row in reader:

            day = date.fromisoformat(
                row[date_column]
            )

            if not START_DATE <= day <= CUTOFF:
                continue

            require(
                day not in seen,
                f"Powtorzona data: {path.name}: {day}"
            )

            seen.add(day)

            value = row[price_column].strip()

            if value in ("", ".", "NaN", "nan"):

                require(
                    allow_missing,
                    f"Brak ceny: {path.name}: {day}"
                )

                continue

            price = Decimal(value)

            require(
                price.is_finite() and price > 0,
                f"Nieprawidlowa cena: {path.name}: {day}"
            )

            prices[day] = price

    require(
        bool(prices),
        f"Brak notowan: {path.name}"
    )

    return prices


# ============================================================
# NIEZALEZNA KONTROLA KALENDARZA
# ============================================================

def official_calendar():

    days = (
        CUTOFF - START_DATE
    ).days + 1

    sessions = []

    for offset in range(days):

        day = START_DATE + timedelta(
            days=offset
        )

        if day.weekday() < 5 and day not in HOLIDAYS:

            sessions.append(day)

    return sessions


def verify_calendar():

    spy_path = find_stooq("SPY")

    spy = load_prices(
        spy_path,
        "Data",
        "Zamkniecie"
    )

    sp500 = load_prices(
        FRED,
        "observation_date",
        "SP500",
        allow_missing=True
    )

    expected = set(
        official_calendar()
    )

    for name, actual in [
        ("SPY", set(spy)),
        ("SP500", set(sp500))
    ]:

        missing = sorted(expected - actual)
        extra = sorted(actual - expected)

        require(
            not missing and not extra,
            f"{name}: brak {missing}; nadmiar {extra}"
        )

    require(
        set(spy) == set(sp500),
        "Niezgodnosc kalendarzy SPY i SP500"
    )

    sessions = sorted(expected)

    return sessions, spy, sp500, spy_path


# ============================================================
# KLASYFIKACJA CZASU PUBLIKACJI
# ============================================================

def classify_time(day, hour):

    publication = time.fromisoformat(hour)

    opening = time(9, 30)

    closing = (
        time(13, 0)
        if day in EARLY_CLOSES
        else time(16, 0)
    )

    if publication < opening:
        return "BMO"

    if publication >= closing:
        return "AMC"

    return "DURING_MARKET"


# ============================================================
# PRZYPISANIE DNIA ZDARZENIA
# ============================================================

def assign_event_day(day, phase, sessions):

    if day not in sessions:

        index = bisect_right(
            sessions, day
        )

    elif phase == "AMC":

        index = bisect_right(
            sessions, day
        )

    elif phase in (
        "BMO",
        "DURING_MARKET"
    ):

        index = bisect_left(
            sessions, day
        )

    else:

        raise ValueError(
            f"Nieznana klasyfikacja: {phase}"
        )

    require(
        index < len(sessions),
        "Dzien zdarzenia poza zakresem"
    )

    return index


# ============================================================
# WERYFIKACJA POJEDYNCZEJ SPOLKI
# ============================================================

def process_event(
    ticker,
    sec,
    sessions,
    spy,
    sp500
):

    (
        publication_date,
        publication_time,
        phase,
        time_evidence,
        source_url
    ) = EVENTS[ticker]

    day = date.fromisoformat(
        publication_date
    )

    require(
        date(2026, 7, 1)
        <= day
        <= date(2026, 9, 30),
        f"{ticker}: data poza okresem zdarzen"
    )

    require(
        sec["report_date"] == publication_date,
        f"{ticker}: niezgodna data SEC"
    )

    publication_datetime = ""

    warnings = []

    if publication_time:

        require(
            classify_time(
                day,
                publication_time
            ) == phase,
            f"{ticker}: niezgodna klasyfikacja czasu"
        )

        publication_datetime = datetime.combine(
            day,
            time.fromisoformat(
                publication_time
            ),
            tzinfo=NY
        ).isoformat(timespec="minutes")

    else:

        require(
            time_evidence
            == "SESSION_CLASSIFICATION_ONLY",
            f"{ticker}: brak dowodu klasyfikacji"
        )

        warnings.append(
            "Brak dokladnej godziny publikacji"
        )

    if time_evidence == "AVAILABILITY_NOTIFICATION":

        warnings.append(
            "Godzina komunikatu o dostepnosci wynikow"
        )

    t0 = assign_event_day(
        day,
        phase,
        sessions
    )

    require(
        t0 - 151 >= 0
        and t0 + 10 < len(sessions),
        f"{ticker}: niewystarczajaca historia"
    )

    price_path = find_stooq(ticker)

    stock = load_prices(
        price_path,
        "Data",
        "Zamkniecie"
    )

    windows = []

    for offset in ALL_OFFSETS:

        index = t0 + offset

        session = sessions[index]

        previous = sessions[index - 1]

        for price_name, prices in [

            (ticker, stock),
            ("SP500", sp500),
            ("SPY", spy),

        ]:

            require(
                session in prices
                and previous in prices,
                f"{ticker}: brak notowania "
                f"{price_name}: {session}/{previous}"
            )

        window_type = (

            "ESTIMATION"

            if offset <= -31

            else "EVENT"

        )

        windows.append({

            "ticker": ticker,

            "event_trading_date": (
                sessions[t0].isoformat()
            ),

            "relative_day": offset,

            "session_date": session.isoformat(),

            "previous_session_date": (
                previous.isoformat()
            ),

            "window_type": window_type,

            "main_window": int(
                -1 <= offset <= 1
            ),

            "window_3": int(
                -3 <= offset <= 3
            ),

            "window_5": int(
                -5 <= offset <= 5
            ),

            "window_10": int(
                -10 <= offset <= 10
            ),

        })

    require(
        len(windows) == 141,
        f"{ticker}: niezgodna liczba obserwacji"
    )

    release_type = (
        "EX-99"
        if ticker == "NEE"
        else "EX-99.1"
    )

    releases = [

        item for item in sec["documents"]

        if item["document_type"] == release_type

    ]

    require(
        len(releases) == 1,
        f"{ticker}: brak jednoznacznego komunikatu"
    )

    release = releases[0]

    row = {

        "ticker": ticker,

        "company": sec["company"],

        "event_type": "EARNINGS_ANNOUNCEMENT",

        "publication_date": publication_date,

        "observed_publication_time_et": (
            publication_time
        ),

        "observed_publication_datetime_et": (
            publication_datetime
        ),

        "time_evidence_type": time_evidence,

        "market_phase": phase,

        "event_trading_date": (
            sessions[t0].isoformat()
        ),

        "estimation_start": (
            sessions[t0 - 150].isoformat()
        ),

        "estimation_end": (
            sessions[t0 - 31].isoformat()
        ),

        "estimation_previous_session": (
            sessions[t0 - 151].isoformat()
        ),

        "event_window_start": (
            sessions[t0 - 10].isoformat()
        ),

        "event_window_end": (
            sessions[t0 + 10].isoformat()
        ),

        "event_previous_session": (
            sessions[t0 - 11].isoformat()
        ),

        "estimation_observations": 120,

        "event_observations": 21,

        "benchmark": "SP500",

        "robustness_benchmark": "SPY",

        "timezone": "America/New_York",

        "sec_accession_number": (
            sec["accession_number"]
        ),

        "sec_acceptance_datetime_et": (
            sec["acceptance_datetime_et"]
        ),

        "sec_release_url": release["url"],

        "sec_release_sha256": release["sha256"],

        "publication_source_url": source_url,

        "calendar_source_url": CALENDAR_SOURCE,

        "stock_price_file": relative(price_path),

        "stock_price_sha256": sha256(price_path),

        "verification_status": (
            "VERIFIED_TRADING_DATE"
        ),

    }

    return row, windows, warnings


# ============================================================
# PROGRAM GLOWNY
# ============================================================

def main():

    print("=" * 75)
    print("FINANCIAL ANALYSIS PROJECT")
    print("EVENT STUDY - TRADING DATE VERIFICATION")
    print("=" * 75)

    errors = []
    warnings = []

    results = []
    event_rows = []
    window_rows = []

    checked = 0
    sessions = []

    input_hashes = {}

    try:

        sec, checked = verify_documents()

        print(
            f"\nIntegralnosc dokumentow: {checked}/72"
        )

        (
            sessions,
            spy,
            sp500,
            spy_path
        ) = verify_calendar()

        input_hashes = {

            "event_manifest": sha256(MANIFEST),

            "event_candidates": sha256(CANDIDATES),

            "sp500": sha256(FRED),

            "spy": sha256(spy_path),

        }

        print(
            f"Sesje kalendarza: {len(sessions)}"
        )

        print(
            "Zgodnosc NYSE / SPY / SP500: PASS"
        )

        for index, ticker in enumerate(
            EVENTS,
            start=1
        ):

            print(
                f"\n[{index}/10] {ticker}"
            )

            try:

                row, windows, messages = process_event(
                    ticker,
                    sec[ticker],
                    sessions,
                    spy,
                    sp500
                )

                event_rows.append(row)

                window_rows.extend(windows)

                warnings.extend([

                    f"{ticker}: {message}"

                    for message in messages

                ])

                result = {

                    "ticker": ticker,

                    "event_trading_date": (
                        row["event_trading_date"]
                    ),

                    "estimation_observations": 120,

                    "event_observations": 21,

                    "warnings": messages,

                    "status": (

                        "PASS_WITH_WARNINGS"

                        if messages

                        else "PASS"

                    ),

                }

                print(
                    f"  Publikacja: "
                    f"{row['publication_date']}"
                )

                print(
                    f"  Klasyfikacja: "
                    f"{row['market_phase']}"
                )

                print(
                    f"  Dzien t=0: "
                    f"{row['event_trading_date']}"
                )

                print(
                    f"  Estymacja: "
                    f"{row['estimation_start']} - "
                    f"{row['estimation_end']}"
                )

                print(
                    "  Obserwacje: 120 + 21"
                )

                print(
                    f"  {result['status']}"
                )

            except Exception as error:

                errors.append(
                    f"{ticker}: {error}"
                )

                result = {

                    "ticker": ticker,

                    "status": "FAIL",

                    "error": str(error),

                }

                print(
                    f"  FAIL: {error}"
                )

            results.append(result)

    except Exception as error:

        errors.append(str(error))

        print(f"BLAD: {error}")


    # ========================================================
    # KONTROLA KOMPLETNOSCI
    # ========================================================

    estimation_count = sum(

        row["window_type"] == "ESTIMATION"

        for row in window_rows

    )

    event_count = sum(

        row["window_type"] == "EVENT"

        for row in window_rows

    )

    main_count = sum(

        row["main_window"]

        for row in window_rows

    )

    complete = (

        not errors

        and len(event_rows) == 10

        and estimation_count == 1200

        and event_count == 210

        and main_count == 30

        and len(window_rows) == 1410

    )

    status = (

        "FAIL"

        if not complete

        else "PASS_WITH_WARNINGS"

        if warnings

        else "PASS"

    )


    # ========================================================
    # KONTROLA WSPOLNYCH DAT ZDARZEN
    # ========================================================

    date_counts = Counter(

        row["event_trading_date"]

        for row in event_rows

    )

    overlapping_dates = {

        day: count

        for day, count in date_counts.items()

        if count > 1

    }


    # ========================================================
    # ZAPIS WYNIKOW
    # ========================================================

    output_hashes = {}

    if complete:

        write_csv(
            OUTPUT,
            event_rows
        )

        write_csv(
            WINDOW_OUTPUT,
            window_rows
        )

        output_hashes = {

            relative(OUTPUT): sha256(OUTPUT),

            relative(WINDOW_OUTPUT): (
                sha256(WINDOW_OUTPUT)
            ),

        }

    else:

        print(
            "\nUWAGA: Nie zapisano nowych CSV. "
            "Nie uzywaj starszych wynikow."
        )


    # ========================================================
    # RAPORT AUDYTU
    # ========================================================

    report = {

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "status": status,

        "expected_companies": 10,

        "accepted_companies": len(event_rows),

        "verified_documents": checked,

        "calendar_sessions": len(sessions),

        "calendar_source": CALENDAR_SOURCE,

        "calendar_start": START_DATE.isoformat(),

        "cutoff": CUTOFF.isoformat(),

        "estimation_window": [-150, -31],

        "main_event_window": [-1, 1],

        "extended_event_window": [-10, 10],

        "estimation_observations": estimation_count,

        "event_observations": event_count,

        "main_event_observations": main_count,

        "total_observations": len(window_rows),

        "unique_event_dates": len(date_counts),

        "overlapping_event_dates": overlapping_dates,

        "benchmark": "SP500",

        "robustness_benchmark": "SPY",

        "csv_written": complete,

        "input_sha256": input_hashes,

        "output_sha256": output_hashes,

        "error_count": len(errors),

        "warning_count": len(warnings),

        "errors": errors,

        "warnings": warnings,

        "methodological_notes": [

            "Publication timestamps may not represent "
            "the first public dissemination.",

            "GOOGL: exact publication minute unavailable.",

            "NEE: availability notification timestamp.",

            "Overlapping event dates may cause "
            "cross-sectional dependence.",

            "SP500 is a price index; dividend treatment "
            "may differ from adjusted stock prices.",

        ],

        "results": results,

    }

    write_json(
        AUDIT,
        report
    )


    # ========================================================
    # PODSUMOWANIE AUDYTU
    # ========================================================

    print("\n" + "=" * 75)

    print("PODSUMOWANIE WERYFIKACJI EVENT STUDY")

    print("=" * 75)

    print(
        f"Zweryfikowane spolki: {len(event_rows)}/10"
    )

    print(
        f"Integralnosc dokumentow: {checked}/72"
    )

    print(
        f"Sesje kalendarza: {len(sessions)}"
    )

    print(
        f"Obserwacje estymacyjne: "
        f"{estimation_count}/1200"
    )

    print(
        f"Obserwacje zdarzen: {event_count}/210"
    )

    print(
        f"Glowne okno [-1,+1]: {main_count}/30"
    )

    print(
        f"Laczne obserwacje: {len(window_rows)}/1410"
    )

    print(
        f"Unikalne daty zdarzen: {len(date_counts)}"
    )

    print(
        f"Bledy: {len(errors)}"
    )

    print(
        f"Ostrzezenia: {len(warnings)}"
    )

    print(
        f"Wynik audytu: {status}"
    )

    for message in errors:

        print(f"BLAD: {message}")

    for message in warnings:

        print(f"OSTRZEZENIE: {message}")

    if complete:

        print(f"Plik zdarzen: {OUTPUT}")

        print(f"Plik okien: {WINDOW_OUTPUT}")

    print(f"Raport audytu: {AUDIT}")

    print("=" * 75)

    return 0 if complete else 1


if __name__ == "__main__":

    raise SystemExit(main())