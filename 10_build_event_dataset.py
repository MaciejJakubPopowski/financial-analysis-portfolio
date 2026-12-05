import csv
import hashlib
import json
import math

from collections import Counter
from datetime import date, datetime, timezone
from decimal import Decimal, localcontext
from pathlib import Path


# ============================================================
# KONFIGURACJA PROJEKTU
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

EVENTS = PROCESSED / "event_dates_verified.csv"

WINDOWS = PROCESSED / "event_window_sessions.csv"

PREVIOUS_AUDIT = RESULTS / "event_dates_audit.json"

OUTPUT = PROCESSED / "event_study_dataset.csv"

AUDIT = RESULTS / "event_dataset_audit.json"

FRED = RAW / "fred/SP500.csv"

STOOQ = RAW / "stooq"

START_DATE = date(2025, 11, 1)
CUTOFF = date(2026, 10, 31)

TICKERS = set(
    "AAPL JPM XOM JNJ WMT AMZN CAT GOOGL NEE NEM".split()
)

ESTIMATION_OFFSETS = list(range(-150, -30))

EVENT_OFFSETS = list(range(-10, 11))

EXPECTED_OFFSETS = (
    ESTIMATION_OFFSETS + EVENT_OFFSETS
)

EXPECTED_ROWS = 1410

PRECISION = 40

DECIMAL_TOLERANCE = Decimal("1e-30")

FLOAT_TOLERANCE = 1e-12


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
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def read_csv(path):

    with path.open(

        encoding="utf-8-sig",

        newline=""

    ) as file:

        reader = csv.DictReader(file)

        require(
            reader.fieldnames is not None,
            f"Brak naglowka: {path.name}"
        )

        require(
            len(reader.fieldnames)
            == len(set(reader.fieldnames)),
            f"Powtorzone kolumny: {path.name}"
        )

        rows = list(reader)

    for row in rows:

        require(
            None not in row
            and all(
                value is not None
                for value in row.values()
            ),
            f"Niezgodna struktura: {path.name}"
        )

    return rows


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
        "Proba zapisania pustego zbioru"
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
# KONTROLA POPRZEDNIEGO ETAPU
# ============================================================

def verify_previous_stage():

    audit = read_json(
        PREVIOUS_AUDIT
    )

    require(

        audit["status"] in (
            "PASS",
            "PASS_WITH_WARNINGS"
        ),

        "Poprzedni audyt nie zostal zaliczony"

    )

    require(

        audit["error_count"] == 0,

        "Poprzedni audyt zawiera bledy"

    )

    require(

        audit["csv_written"] is True,

        "Brak zaakceptowanych zbiorow CSV"

    )

    require(

        audit["accepted_companies"] == 10,

        "Niekompletny zestaw spolek"

    )

    require(

        audit["total_observations"]
        == EXPECTED_ROWS,

        "Niezgodna liczba obserwacji"

    )

    for path in [EVENTS, WINDOWS]:

        expected_hash = audit[
            "output_sha256"
        ][relative(path)]

        require(

            sha256(path) == expected_hash,

            f"Niezgodny SHA-256: {path.name}"

        )

    return audit


# ============================================================
# WCZYTANIE NOTOWAN
# ============================================================

def load_prices(
    path,
    date_column,
    price_column,
    allow_missing=False
):

    prices = {}
    seen = set()

    for row in read_csv(path):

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

        raw_value = row[price_column].strip()

        if raw_value in (
            "", ".", "NaN", "nan"
        ):

            require(

                allow_missing,

                f"Brak ceny: {path.name}: {day}"

            )

            continue

        value = Decimal(raw_value)

        require(

            value.is_finite()
            and value > 0,

            f"Nieprawidlowa cena: {path.name}: {day}"

        )

        prices[day] = value

    require(

        bool(prices),

        f"Brak notowan: {path.name}"

    )

    return prices


# ============================================================
# ODNAJDYWANIE PLIKU STOOQ
# ============================================================

def find_stooq(ticker):

    exact = STOOQ / (
        f"{ticker.lower()}_us_d.csv"
    )

    if exact.is_file():
        return exact

    alternatives = list(

        STOOQ.glob(
            f"{ticker.lower()}_us_d*.csv"
        )

    )

    require(

        len(alternatives) == 1,

        f"{ticker}: brak jednoznacznego pliku"

    )

    return alternatives[0]


# ============================================================
# WCZYTANIE BENCHMARKOW
# ============================================================

def load_benchmarks(audit):

    spy_path = find_stooq("SPY")

    require(

        sha256(FRED)
        == audit["input_sha256"]["sp500"],

        "Zmieniony plik SP500"

    )

    require(

        sha256(spy_path)
        == audit["input_sha256"]["spy"],

        "Zmieniony plik SPY"

    )

    sp500 = load_prices(

        FRED,

        "observation_date",

        "SP500",

        allow_missing=True

    )

    spy = load_prices(

        spy_path,

        "Data",

        "Zamkniecie"

    )

    require(

        set(sp500) == set(spy),

        "Niezgodne kalendarze benchmarkow"

    )

    sessions = sorted(sp500)

    require(

        len(sessions)
        == audit["calendar_sessions"],

        "Zmieniona liczba sesji"

    )

    return sp500, spy, sessions, spy_path


# ============================================================
# OBLICZANIE STOP ZWROTU
# ============================================================

def calculate_returns(current, previous):

    with localcontext() as context:

        context.prec = PRECISION

        # Glowna metoda
        simple_return = (
            current / previous
        ) - Decimal("1")

        log_return = (
            current / previous
        ).ln()

        # Alternatywna formula kontrolna
        reference_return = (
            current - previous
        ) / previous

        difference = abs(

            simple_return
            - reference_return

        )

        require(

            difference <= DECIMAL_TOLERANCE,

            "Niezgodnosc obliczen Decimal"

        )

        # Kontrola numeryczna logarytmu
        reference_log = math.log1p(
            float(simple_return)
        )

        require(

            math.isclose(

                float(log_return),

                reference_log,

                rel_tol=FLOAT_TOLERANCE,

                abs_tol=FLOAT_TOLERANCE

            ),

            "Niezgodnosc logarytmicznej stopy zwrotu"

        )

        require(

            simple_return > Decimal("-1"),

            "Stopa zwrotu nie moze wynosic <= -100%"

        )

        require(

            simple_return.is_finite()
            and log_return.is_finite(),

            "Nieprawidlowa stopa zwrotu"

        )

        return {

            "simple": simple_return,

            "log": log_return,

            "difference": difference,

        }


# ============================================================
# BUDOWANIE POJEDYNCZEJ OBSERWACJI
# ============================================================

def build_observation(
    event,
    window,
    stock,
    sp500,
    spy
):

    day = date.fromisoformat(
        window["session_date"]
    )

    previous = date.fromisoformat(
        window["previous_session_date"]
    )

    row = {

        "ticker": event["ticker"],

        "company": event["company"],

        "event_type": event["event_type"],

        "publication_date": (
            event["publication_date"]
        ),

        "market_phase": event["market_phase"],

        "event_trading_date": (
            event["event_trading_date"]
        ),

        "relative_day": int(
            window["relative_day"]
        ),

        "session_date": day.isoformat(),

        "previous_session_date": (
            previous.isoformat()
        ),

        "window_type": window["window_type"],

        "main_window": int(
            window["main_window"]
        ),

        "window_3": int(
            window["window_3"]
        ),

        "window_5": int(
            window["window_5"]
        ),

        "window_10": int(
            window["window_10"]
        ),

    }

    differences = []

    for prefix, prices in [

        ("stock", stock),

        ("sp500", sp500),

        ("spy", spy),

    ]:

        require(

            day in prices
            and previous in prices,

            f"Brak ceny: {prefix}: {day}/{previous}"

        )

        current_price = prices[day]

        previous_price = prices[previous]

        calculated = calculate_returns(

            current_price,

            previous_price

        )

        row.update({

            f"{prefix}_close": str(
                current_price
            ),

            f"{prefix}_previous_close": str(
                previous_price
            ),

            f"{prefix}_return": str(
                calculated["simple"]
            ),

            f"{prefix}_log_return": str(
                calculated["log"]
            ),

        })

        differences.append(
            calculated["difference"]
        )

    row.update({

        "sec_accession_number": (
            event["sec_accession_number"]
        ),

        "sec_release_url": (
            event["sec_release_url"]
        ),

        "publication_source_url": (
            event["publication_source_url"]
        ),

        "stock_price_file": (
            event["stock_price_file"]
        ),

        "stock_price_sha256": (
            event["stock_price_sha256"]
        ),

    })

    return row, max(differences)


# ============================================================
# AUDYT OKIEN I BUDOWA DANYCH SPOLKI
# ============================================================

def process_company(
    event,
    windows,
    sp500,
    spy,
    sessions
):

    ticker = event["ticker"]

    require(

        event["verification_status"]
        == "VERIFIED_TRADING_DATE",

        f"{ticker}: brak zatwierdzenia daty"

    )

    stock_path = ROOT / event[
        "stock_price_file"
    ]

    require(

        stock_path.resolve()
        == find_stooq(ticker).resolve(),

        f"{ticker}: niezgodny plik cen"

    )

    require(

        sha256(stock_path)
        == event["stock_price_sha256"],

        f"{ticker}: zmieniony plik cen"

    )

    stock = load_prices(

        stock_path,

        "Data",

        "Zamkniecie"

    )

    t0 = date.fromisoformat(
        event["event_trading_date"]
    )

    require(

        t0 in sessions,

        f"{ticker}: dzien zdarzenia poza kalendarzem"

    )

    t0_index = sessions.index(t0)

    require(

        t0_index - 151 >= 0
        and t0_index + 10 < len(sessions),

        f"{ticker}: niewystarczajaca historia"

    )

    windows = sorted(

        windows,

        key=lambda row: int(
            row["relative_day"]
        )

    )

    offsets = [

        int(row["relative_day"])

        for row in windows

    ]

    require(

        offsets == EXPECTED_OFFSETS,

        f"{ticker}: niezgodne offsety okien"

    )

    rows = []

    max_difference = Decimal("0")

    for window in windows:

        offset = int(
            window["relative_day"]
        )

        position = t0_index + offset

        expected_day = sessions[position]

        expected_previous = sessions[
            position - 1
        ]

        require(

            window["event_trading_date"]
            == t0.isoformat(),

            f"{ticker}: niezgodna data t=0"

        )

        require(

            window["session_date"]
            == expected_day.isoformat(),

            f"{ticker}: niezgodna sesja t={offset}"

        )

        require(

            window["previous_session_date"]
            == expected_previous.isoformat(),

            f"{ticker}: niezgodna poprzednia sesja"

        )

        expected_type = (

            "ESTIMATION"

            if offset <= -31

            else "EVENT"

        )

        require(

            window["window_type"]
            == expected_type,

            f"{ticker}: niezgodny typ okna"

        )

        expected_flags = {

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

        }

        for key, value in expected_flags.items():

            require(

                int(window[key]) == value,

                f"{ticker}: niezgodna flaga {key}"

            )

        row, difference = build_observation(

            event,

            window,

            stock,

            sp500,

            spy

        )

        rows.append(row)

        max_difference = max(

            max_difference,

            difference

        )

    require(

        len(rows) == 141,

        f"{ticker}: niezgodna liczba wierszy"

    )

    return rows, max_difference


# ============================================================
# PROGRAM GLOWNY
# ============================================================

def main():

    print("=" * 75)

    print("FINANCIAL ANALYSIS PROJECT")

    print("EVENT STUDY - FINAL DATASET")

    print("=" * 75)

    errors = []

    results = []

    dataset = []

    input_hashes = {}

    output_hash = None

    max_difference = Decimal("0")

    inherited_warnings = []

    try:

        previous_audit = (
            verify_previous_stage()
        )

        inherited_warnings = (
            previous_audit.get(
                "warnings", []
            )
        )

        print(
            "\nIntegralnosc poprzedniego etapu: PASS"
        )

        events = read_csv(EVENTS)

        windows = read_csv(WINDOWS)

        event_tickers = [

            row["ticker"]

            for row in events

        ]

        require(

            len(events) == 10

            and set(event_tickers) == TICKERS

            and len(set(event_tickers)) == 10,

            "Niezgodny zestaw spolek"

        )

        require(

            len(windows) == EXPECTED_ROWS,

            "Niezgodna liczba okien"

        )

        require(

            set(
                row["ticker"]
                for row in windows
            ) == TICKERS,

            "Niezgodne tickery okien"

        )

        (
            sp500,
            spy,
            sessions,
            spy_path
        ) = load_benchmarks(

            previous_audit

        )

        input_hashes = {

            relative(EVENTS): sha256(EVENTS),

            relative(WINDOWS): sha256(WINDOWS),

            relative(PREVIOUS_AUDIT): (
                sha256(PREVIOUS_AUDIT)
            ),

            relative(FRED): sha256(FRED),

            relative(spy_path): sha256(spy_path),

        }

        for index, event in enumerate(

            events,

            start=1

        ):

            ticker = event["ticker"]

            print(
                f"\n[{index}/10] {ticker}"
            )

            try:

                company_windows = [

                    row for row in windows

                    if row["ticker"] == ticker

                ]

                rows, difference = (
                    process_company(

                        event,

                        company_windows,

                        sp500,

                        spy,

                        sessions

                    )
                )

                dataset.extend(rows)

                stock_path = ROOT / event[
                    "stock_price_file"
                ]

                input_hashes[
                    relative(stock_path)
                ] = sha256(stock_path)

                max_difference = max(

                    max_difference,

                    difference

                )

                zero = next(

                    row for row in rows

                    if row["relative_day"] == 0

                )

                result = {

                    "ticker": ticker,

                    "rows": len(rows),

                    "estimation_rows": 120,

                    "event_rows": 21,

                    "simple_returns": 423,

                    "log_returns": 423,

                    "event_trading_date": (
                        event["event_trading_date"]
                    ),

                    "event_day_stock_return": (
                        zero["stock_return"]
                    ),

                    "max_decimal_difference": (
                        str(difference)
                    ),

                    "status": "PASS",

                }

                print(
                    "  Obserwacje: 141/141"
                )

                print(
                    "  Proste stopy zwrotu: 423"
                )

                print(
                    "  Logarytmiczne stopy zwrotu: 423"
                )

                print(

                    "  Stopa zwrotu w dniu t=0: "

                    f"{float(zero['stock_return']):.6%}"

                )

                print(
                    "  PASS"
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

                print(f"  FAIL: {error}")

            results.append(result)

    except Exception as error:

        errors.append(str(error))

        print(f"BLAD: {error}")


    # ========================================================
    # KONTROLA KONCOWEGO ZBIORU
    # ========================================================

    keys = [

        (
            row["ticker"],
            row["relative_day"]
        )

        for row in dataset

    ]

    duplicates = (
        len(keys) - len(set(keys))
    )

    counts = Counter(

        row["window_type"]

        for row in dataset

    )

    window_counts = {

        key: sum(
            row[key] for row in dataset
        )

        for key in [

            "main_window",

            "window_3",

            "window_5",

            "window_10",

        ]

    }

    missing_cells = sum(

        value is None or value == ""

        for row in dataset

        for value in row.values()

    )

    accepted = sum(

        row["status"] == "PASS"

        for row in results

    )

    checks = {

        "companies": accepted == 10,

        "total_rows": (
            len(dataset) == EXPECTED_ROWS
        ),

        "estimation_rows": (
            counts["ESTIMATION"] == 1200
        ),

        "event_rows": (
            counts["EVENT"] == 210
        ),

        "main_window": (
            window_counts["main_window"] == 30
        ),

        "window_3": (
            window_counts["window_3"] == 70
        ),

        "window_5": (
            window_counts["window_5"] == 110
        ),

        "window_10": (
            window_counts["window_10"] == 210
        ),

        "duplicates": duplicates == 0,

        "missing_cells": missing_cells == 0,

        "decimal_accuracy": (
            max_difference <= DECIMAL_TOLERANCE
        ),

    }

    for key, passed in checks.items():

        if not passed:

            errors.append(
                f"Niezaliczony test: {key}"
            )

    complete = (

        not errors

        and all(checks.values())

    )

    if complete:

        dataset.sort(

            key=lambda row: (

                row["ticker"],

                row["relative_day"],

            )

        )

        write_csv(

            OUTPUT,

            dataset

        )

        output_hash = sha256(
            OUTPUT
        )

    else:

        print(

            "\nNie zapisano nowego zbioru CSV. "

            "Nie uzywaj ewentualnego starszego pliku."

        )

    status = (

        "FAIL"

        if not complete

        else "PASS_WITH_WARNINGS"

        if inherited_warnings

        else "PASS"

    )


    # ========================================================
    # ZAPIS RAPORTU AUDYTU
    # ========================================================

    report = {

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "status": status,

        "accepted_companies": accepted,

        "expected_companies": 10,

        "total_rows": len(dataset),

        "expected_rows": EXPECTED_ROWS,

        "estimation_rows": counts["ESTIMATION"],

        "event_rows": counts["EVENT"],

        "window_counts": window_counts,

        "simple_returns": len(dataset) * 3,

        "log_returns": len(dataset) * 3,

        "total_returns": len(dataset) * 6,

        "duplicates": duplicates,

        "missing_cells": missing_cells,

        "decimal_precision": PRECISION,

        "decimal_tolerance": str(
            DECIMAL_TOLERANCE
        ),

        "max_decimal_difference": str(
            max_difference
        ),

        "checks": checks,

        "input_sha256": input_hashes,

        "output_sha256": output_hash,

        "csv_written": complete,

        "output_file": (

            relative(OUTPUT)

            if complete

            else None

        ),

        "error_count": len(errors),

        "errors": errors,

        "warning_count": len(
            inherited_warnings
        ),

        "warnings": inherited_warnings,

        "methodological_notes": [

            "Simple returns are the primary "
            "Event Study measure.",

            "Log returns are retained "
            "for supplementary analysis.",

            "Returns are stored as decimal "
            "fractions, not percentages.",

            "SP500 is a price index. "
            "Adjusted stock and SPY prices "
            "may differ in dividend treatment.",

            "Benchmark observations repeat "
            "across overlapping event windows.",

            "No missing prices were interpolated.",

            "No expected returns or abnormal "
            "returns have been estimated yet.",

        ],

        "company_results": results,

    }

    write_json(

        AUDIT,

        report

    )


    # ========================================================
    # PODSUMOWANIE
    # ========================================================

    print("\n" + "=" * 75)

    print("PODSUMOWANIE BUDOWY EVENT DATASET")

    print("=" * 75)

    print(
        f"Zaakceptowane spolki: {accepted}/10"
    )

    print(
        f"Obserwacje: {len(dataset)}/1410"
    )

    print(
        f"Estymacja: {counts['ESTIMATION']}/1200"
    )

    print(
        f"Okna zdarzen: {counts['EVENT']}/210"
    )

    print(
        f"Proste stopy zwrotu: {len(dataset)*3}/4230"
    )

    print(
        f"Logarytmiczne stopy zwrotu: "
        f"{len(dataset)*3}/4230"
    )

    print(
        f"Laczne stopy zwrotu: {len(dataset)*6}/8460"
    )

    print(
        f"Duplikaty: {duplicates}"
    )

    print(
        f"Brakujace komorki: {missing_cells}"
    )

    print(
        f"Maksymalna roznica Decimal: {max_difference}"
    )

    print(
        f"Bledy: {len(errors)}"
    )

    print(
        f"Ostrzezenia odziedziczone: "
        f"{len(inherited_warnings)}"
    )

    print(
        f"Wynik audytu: {status}"
    )

    for error in errors:

        print(f"BLAD: {error}")

    for warning in inherited_warnings:

        print(f"OSTRZEZENIE: {warning}")

    if complete:

        print(f"Zbior danych: {OUTPUT}")

    print(f"Raport audytu: {AUDIT}")

    print("=" * 75)

    return 0 if complete else 1


if __name__ == "__main__":

    raise SystemExit(main())