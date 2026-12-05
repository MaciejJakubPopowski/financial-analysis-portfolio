import csv
import hashlib
import json
import re

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# KONFIGURACJA PROJEKTU
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

AUDIT = RESULTS / "global_data_audit.json"
INVENTORY = RESULTS / "global_data_inventory.csv"

CUTOFF = "2026-10-31"
LAST_SESSION = "2026-10-30"
DAILY_START = "2025-11-01"
MONTHLY_START = "2021-11-01"
MONTHLY_BASE = "2021-10-01"

TICKERS = [
    "AAPL", "JPM", "XOM", "JNJ", "WMT",
    "AMZN", "CAT", "GOOGL", "NEE", "NEM"
]

ETF_MAP = {
    "XLK": "AAPL",
    "XLF": "JPM",
    "XLE": "XOM",
    "XLV": "JNJ",
    "XLP": "WMT",
    "XLY": "AMZN",
    "XLI": "CAT",
    "XLC": "GOOGL",
    "XLU": "NEE",
    "XLB": "NEM",
}

EXPECTED_CIKS = {
    320193, 19617, 34088, 2115436,
    200406, 104169, 1018724, 18230,
    1652044, 753308, 1164727
}

FRED_MONTHLY = [
    "AAA", "BAA", "CPIAUCSL", "FEDFUNDS",
    "GS10", "INDPRO", "TB3MS", "UNRATE"
]

FRED_DAILY = [
    "SP500", "VIXCLS", "DCOILWTICO", "DTWEXBGS"
]

FUNDAMENTAL_COLUMNS = [
    "forward_pe",
    "price_to_book",
    "dividend_yield_pct",
    "eps_growth_3_5y_pct",
    "average_market_cap_usd_m",
    "number_of_holdings",
    "expense_ratio_pct",
    "sec_yield_pct",
]

RESULTS.mkdir(parents=True, exist_ok=True)

FILE_REGISTRY = {}
TEST_RESULTS = []
WARNINGS = []


# ============================================================
# FUNKCJE KONTROLI JAKOSCI
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def warn(message):

    WARNINGS.append(message)
    print(f"  OSTRZEZENIE: {message}")


def relative(path):

    return path.relative_to(ROOT).as_posix()


def register_file(path, expected_hash=None):

    require(
        path.is_file(),
        f"Brak pliku: {path}"
    )

    raw = path.read_bytes()

    digest = hashlib.sha256(raw).hexdigest()

    key = relative(path)

    if expected_hash is not None:

        require(
            digest == expected_hash,
            f"Niezgodny SHA-256: {key}"
        )

    previous = FILE_REGISTRY.get(key)

    if previous is not None:

        require(
            previous["sha256"] == digest,
            f"Plik zmienil sie podczas audytu: {key}"
        )

    previously_verified = (
        previous is not None
        and previous["integrity_status"] == "VERIFIED"
    )

    FILE_REGISTRY[key] = {
        "file": key,
        "bytes": len(raw),
        "sha256": digest,
        "integrity_status": (
            "VERIFIED"
            if expected_hash is not None
            or previously_verified
            else "BASELINE_CREATED"
        ),
    }

    return raw


def read_json(path):

    return json.loads(
        register_file(path)
    )


def read_csv(path):

    register_file(path)

    frame = pd.read_csv(
        path,
        encoding="utf-8-sig",
        low_memory=False
    )

    require(
        not frame.empty,
        f"Pusty plik CSV: {path.name}"
    )

    require(
        frame.columns.is_unique,
        f"Powtorzone kolumny: {path.name}"
    )

    return frame


def accepted_audit(path):

    report = read_json(path)

    require(
        report.get("status") in (
            "PASS",
            "PASS_WITH_WARNINGS"
        ),
        f"Niezaakceptowany audyt: {path.name}"
    )

    return report


def find_csv(folder, stem):

    exact = folder / f"{stem}.csv"

    if exact.is_file():
        return exact

    alternatives = list(
        folder.glob(f"{stem}*.csv")
    )

    require(
        len(alternatives) == 1,
        f"Brak jednoznacznego pliku: {stem}"
    )

    return alternatives[0]


def verify_manifest_file(item):

    path = ROOT / item.get(
        "file",
        item.get("path", "")
    )

    raw = register_file(
        path,
        item["sha256"]
    )

    require(
        len(raw) == item["bytes"],
        f"Niezgodny rozmiar: {path.name}"
    )

    return path, raw


def date_series(frame, column):

    dates = pd.to_datetime(
        frame[column].astype(str).str[:10],
        format="%Y-%m-%d",
        errors="raise"
    )

    require(
        not dates.duplicated().any(),
        "Powtorzone daty"
    )

    require(
        dates.is_monotonic_increasing,
        "Daty nie sa uporzadkowane rosnaco"
    )

    return dates


def numeric(series):

    values = pd.to_numeric(
        series.replace(".", np.nan),
        errors="raise"
    )

    require(
        not np.isinf(
            values.dropna().to_numpy(dtype=float)
        ).any(),
        "Wykryto wartosc nieskonczona"
    )

    return values


def run_test(name, function):

    print("\n" + "-" * 75)
    print(name)
    print("-" * 75)

    warning_start = len(WARNINGS)

    try:

        details = function()

        warning_count = (
            len(WARNINGS) - warning_start
        )

        status = (
            "PASS_WITH_WARNINGS"
            if warning_count
            else "PASS"
        )

        result = {
            "test": name,
            "status": status,
            "details": details,
            "warnings": WARNINGS[warning_start:],
        }

    except Exception as error:

        result = {
            "test": name,
            "status": "FAIL",
            "error": str(error),
            "warnings": WARNINGS[warning_start:],
        }

        print(f"  BLAD: {error}")

    TEST_RESULTS.append(result)

    print(f"  WYNIK: {result['status']}")


# ============================================================
# 1. AUDYT NOTOWAN STOOQ
# ============================================================

def load_stooq(ticker):

    path = find_csv(
        RAW / "stooq",
        f"{ticker.lower()}_us_d"
    )

    frame = read_csv(path)

    columns = [
        "Data",
        "Otwarcie",
        "Najwyzszy",
        "Najnizszy",
        "Zamkniecie",
        "Wolumen",
    ]

    require(
        set(columns).issubset(frame.columns),
        f"{ticker}: niezgodne kolumny OHLCV"
    )

    frame["Data"] = date_series(
        frame,
        "Data"
    )

    for column in columns[1:]:

        frame[column] = numeric(
            frame[column]
        )

    require(
        not frame[columns].isna().any().any(),
        f"{ticker}: brakujace dane OHLCV"
    )

    price_columns = columns[1:5]

    require(
        (frame[price_columns] > 0).all().all(),
        f"{ticker}: niedodatnia cena"
    )

    require(
        (frame["Wolumen"] >= 0).all(),
        f"{ticker}: ujemny wolumen"
    )

    require(
        (
            frame["Najwyzszy"]
            >= frame[
                ["Otwarcie", "Najnizszy", "Zamkniecie"]
            ].max(axis=1)
        ).all(),
        f"{ticker}: niezgodna cena High"
    )

    require(
        (
            frame["Najnizszy"]
            <= frame[
                ["Otwarcie", "Najwyzszy", "Zamkniecie"]
            ].min(axis=1)
        ).all(),
        f"{ticker}: niezgodna cena Low"
    )

    require(
        frame["Data"].min() == pd.Timestamp("2016-01-04"),
        f"{ticker}: niezgodny poczatek historii"
    )

    require(
        frame["Data"].max() == pd.Timestamp(LAST_SESSION),
        f"{ticker}: niezgodny koniec historii"
    )

    return frame


def audit_stooq():

    spy = load_stooq("SPY")

    reference = set(spy["Data"])

    require(
        len(spy) == 2723,
        "Niezgodna liczba notowan SPY"
    )

    rows_total = len(spy)

    details = []

    for ticker in TICKERS:

        frame = load_stooq(ticker)

        require(
            set(frame["Data"]) == reference,
            f"{ticker}: kalendarz rozny od SPY"
        )

        rows_total += len(frame)

        daily = frame.loc[
            frame["Data"] >= DAILY_START
        ]

        require(
            len(daily) == 250,
            f"{ticker}: niekompletne dane dzienne"
        )

        monthly = frame.loc[
            frame["Data"] >= MONTHLY_BASE
        ]

        months = monthly["Data"].dt.to_period("M")

        require(
            months.nunique() == 61,
            f"{ticker}: brak miesiaca bazowego"
        )

        require(
            (
                frame["Data"]
                < pd.Timestamp(DAILY_START)
            ).any(),
            f"{ticker}: brak ceny bazowej"
        )

        print(
            f"  {ticker}: {len(frame)} notowan | PASS"
        )

        details.append({
            "ticker": ticker,
            "observations": len(frame),
            "daily_returns_available": 250,
            "monthly_returns_available": 60,
        })

    return {
        "companies": 10,
        "benchmark": "SPY",
        "total_price_rows": rows_total,
        "companies_detail": details,
    }


# ============================================================
# 2. AUDYT DANYCH FRED
# ============================================================

def load_fred(series_id):

    path = find_csv(
        RAW / "fred",
        series_id
    )

    frame = read_csv(path)

    require(
        set(
            ["observation_date", series_id]
        ).issubset(frame.columns),
        f"{series_id}: niezgodne kolumny"
    )

    frame["observation_date"] = date_series(
        frame,
        "observation_date"
    )

    frame[series_id] = numeric(
        frame[series_id]
    )

    return frame


def audit_fred():

    details = []

    expected_months = set(
        pd.period_range(
            "2015-12",
            "2026-10",
            freq="M"
        )
    )

    for name in FRED_MONTHLY:

        frame = load_fred(name)

        months = frame[
            "observation_date"
        ].dt.to_period("M")

        require(
            set(months) == expected_months
            and len(frame) == len(expected_months),
            f"{name}: niezgodny zakres miesieczny"
        )

        missing = frame.loc[
            frame[name].isna(),
            "observation_date"
        ].dt.strftime("%Y-%m-%d").tolist()

        allowed_missing = (
            {"2025-10-01"}
            if name in ("CPIAUCSL", "UNRATE")
            else set()
        )

        require(
            set(missing).issubset(allowed_missing),
            f"{name}: nieoczekiwane braki {missing}"
        )

        if missing:

            warn(
                f"{name}: brak danych {missing}"
            )

        details.append({
            "series": name,
            "frequency": "monthly",
            "rows": len(frame),
            "missing_dates": missing,
        })

        print(
            f"  {name}: {len(frame)} miesiecy"
        )

    spy = load_stooq("SPY")

    required_sessions = set(
        spy.loc[
            spy["Data"] >= MONTHLY_BASE,
            "Data"
        ]
    )

    for name in FRED_DAILY:

        frame = load_fred(name)

        valid = frame.dropna(
            subset=[name]
        )

        require(
            not valid.empty,
            f"{name}: brak danych liczbowych"
        )

        require(
            valid["observation_date"].max()
            <= pd.Timestamp(CUTOFF),
            f"{name}: dane poza cutoff"
        )

        if name == "SP500":

            actual = set(
                valid.loc[
                    valid["observation_date"]
                    >= MONTHLY_BASE,
                    "observation_date"
                ]
            )

            require(
                actual == required_sessions,
                "SP500: niezgodne sesje z SPY"
            )

            require(
                (valid[name] > 0).all(),
                "SP500: niedodatni poziom indeksu"
            )

            warn(
                "SP500: krotsza historia niz Stooq; "
                "pelne pokrycie wymaganego okresu"
            )

        if name == "DCOILWTICO":

            negative = int(
                (valid[name] < 0).sum()
            )

            if negative:

                warn(
                    "WTI: ujemne ceny historyczne; "
                    "nie usuwac automatycznie"
                )

        details.append({
            "series": name,
            "frequency": "daily",
            "rows": len(frame),
            "valid_rows": len(valid),
            "missing_rows": int(
                frame[name].isna().sum()
            ),
            "first_valid_date": str(
                valid["observation_date"].min().date()
            ),
            "last_valid_date": str(
                valid["observation_date"].max().date()
            ),
        })

        print(
            f"  {name}: {len(valid)} poprawnych wartosci"
        )

    warn(
        "FRED: uwzglednic opoznienia publikacji "
        "oraz rewizje danych w modelach"
    )

    return {
        "series_count": len(details),
        "series_detail": details,
    }


# ============================================================
# 3. AUDYT FAMA-FRENCH
# ============================================================

def load_factors(filename, digits, columns):

    path = RAW / "fama_french" / filename

    raw = register_file(path)

    text = raw.decode(
        "utf-8-sig",
        errors="strict"
    )

    pattern = re.compile(
        rf"^\s*\d{{{digits}}},"
    )

    rows = []

    header_found = False

    for line in text.splitlines():

        cells = [
            cell.strip()
            for cell in line.split(",")
        ]

        if cells == ["", *columns]:
            header_found = True

        if not pattern.match(line):
            continue

        require(
            len(cells) == len(columns) + 1,
            f"{filename}: niezgodna liczba kolumn"
        )

        rows.append(cells)

    require(
        header_found,
        f"{filename}: niezgodny naglowek"
    )

    frame = pd.DataFrame(
        rows,
        columns=["period", *columns]
    )

    require(
        not frame.empty,
        f"{filename}: brak obserwacji"
    )

    require(
        not frame["period"].duplicated().any(),
        f"{filename}: powtorzone okresy"
    )

    require(
        frame["period"].is_monotonic_increasing,
        f"{filename}: nieuporzadkowane okresy"
    )

    for column in columns:

        frame[column] = numeric(
            frame[column]
        )

    return frame


def audit_factors():

    configurations = [
        (
            "F-F_Research_Data_Factors.csv",
            6,
            ["Mkt-RF", "SMB", "HML", "RF"]
        ),
        (
            "F-F_Research_Data_Factors_daily.csv",
            8,
            ["Mkt-RF", "SMB", "HML", "RF"]
        ),
        (
            "F-F_Research_Data_5_Factors_2x3.csv",
            6,
            ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
        ),
    ]

    details = []

    spy = load_stooq("SPY")

    for filename, digits, columns in configurations:

        frame = load_factors(
            filename,
            digits,
            columns
        )

        if digits == 6:

            required = {
                period.strftime("%Y%m")
                for period in pd.period_range(
                    "2021-11",
                    "2026-10",
                    freq="M"
                )
            }

        else:

            required = set(
                spy.loc[
                    spy["Data"] >= DAILY_START,
                    "Data"
                ].dt.strftime("%Y%m%d")
            )

        selected = frame.loc[
            frame["period"].isin(required)
        ]

        values = selected[columns]

        require(
            not values.isna().any().any(),
            f"{filename}: brakujace wartosci"
        )

        require(
            not values.isin(
                [-99.99, -999, -999.99]
            ).any().any(),
            f"{filename}: znaczniki brakujacych danych"
        )

        missing = sorted(
            required - set(selected["period"])
        )

        completeness = (
            len(selected) / len(required)
        )

        if digits == 6:

            allowed = {"202610"}

        else:

            allowed = {
                period for period in required
                if period.startswith("202610")
            }

        require(
            set(missing).issubset(allowed),
            f"{filename}: nieoczekiwane braki {missing}"
        )

        if missing:

            warn(
                f"{filename}: "
                f"{len(selected)}/{len(required)} obserwacji"
            )

        details.append({
            "file": filename,
            "frequency": (
                "monthly" if digits == 6 else "daily"
            ),
            "first_available": frame["period"].min(),
            "last_available": frame["period"].max(),
            "required_observations": len(required),
            "available_observations": len(selected),
            "completeness_pct": completeness * 100,
            "missing_periods": missing,
            "source_unit": "percent",
        })

        print(
            f"  {filename}: "
            f"{len(selected)}/{len(required)}"
        )

    return {
        "files": len(details),
        "factor_details": details,
    }


# ============================================================
# 4. AUDYT SEC EDGAR
# ============================================================

def audit_sec():

    manifest = read_json(
        RAW / "financial_statements/sec_manifest.json"
    )

    require(
        manifest["companies_completed"] == 10,
        "SEC: niekompletny zestaw spolek"
    )

    require(
        not manifest["errors"],
        "SEC: manifest zawiera bledy"
    )

    require(
        manifest["analysis_cutoff"] == CUTOFF,
        "SEC: niezgodny cutoff"
    )

    files = manifest["files"]

    require(
        len(files) == 67,
        "SEC: niezgodna liczba plikow"
    )

    paths = [
        item["path"] for item in files
    ]

    require(
        len(set(paths)) == len(paths),
        "SEC: powtorzone pliki"
    )

    counts = {
        "companyfacts": 0,
        "submissions": 0,
        "archives": 0,
    }

    fact_ciks = set()
    submission_ciks = set()

    for item in files:

        path, raw = verify_manifest_file(item)

        payload = json.loads(raw)

        require(
            isinstance(payload, dict),
            f"SEC: niezgodna struktura {path.name}"
        )

        if "facts" in payload:

            cik = int(payload["cik"])

            fact_ciks.add(cik)

            require(
                bool(
                    payload["facts"].get("us-gaap")
                ),
                f"SEC: brak US GAAP {path.name}"
            )

            counts["companyfacts"] += 1

        else:

            if "filings" in payload:

                recent = payload["filings"]["recent"]

                submission_ciks.add(
                    int(payload["cik"])
                )

                counts["submissions"] += 1

            else:

                recent = payload

                counts["archives"] += 1

            required = [
                "accessionNumber",
                "filingDate",
                "form",
                "primaryDocument",
            ]

            lengths = [
                len(recent[key])
                for key in required
            ]

            require(
                len(set(lengths)) == 1
                and lengths[0] > 0,
                f"SEC: niezgodna historia {path.name}"
            )

    require(
        counts == {
            "companyfacts": 11,
            "submissions": 11,
            "archives": 45,
        },
        "SEC: niezgodne liczby typow plikow"
    )

    require(
        fact_ciks == EXPECTED_CIKS,
        "SEC: niezgodny zestaw CIK CompanyFacts"
    )

    require(
        submission_ciks == EXPECTED_CIKS,
        "SEC: niezgodny zestaw CIK Submissions"
    )

    warn(
        "XOM: konieczne polaczenie danych "
        "historycznego i aktualnego CIK"
    )

    warn(
        "SEC: wymagana kontrola semantyczna "
        "pozycji finansowych oraz dat filed"
    )

    return {
        "verified_files": len(files),
        "file_types": counts,
        "distinct_ciks": len(fact_ciks),
    }


# ============================================================
# 5. AUDYT NOTOWAN SEKTOROWYCH
# ============================================================

def normalize_column(value):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def audit_sector_prices():

    manifest = read_json(
        RAW / "sector_data/sector_manifest.json"
    )

    require(
        manifest["status"] == "PASS",
        "ETF: poprzedni audyt niezaliczony"
    )

    files = manifest["files"]

    require(
        len(files) == 10
        and {item["ticker"] for item in files}
        == set(ETF_MAP),
        "ETF: niezgodny zestaw sektorow"
    )

    spy = load_stooq("SPY")

    expected = set(
        spy.loc[
            spy["Data"] >= MONTHLY_BASE,
            "Data"
        ]
    )

    total_rows = 0

    details = []

    for item in files:

        ticker = item["ticker"]

        require(
            item["company"] == ETF_MAP[ticker],
            f"{ticker}: niezgodne przypisanie spolki"
        )

        path, _ = verify_manifest_file(item)

        frame = read_csv(path)

        normalized = {
            normalize_column(column): column
            for column in frame.columns
        }

        date_column = next(
            (
                normalized[key]
                for key in ("date", "data", "datetime")
                if key in normalized
            ),
            None
        )

        adj_column = next(
            (
                normalized[key]
                for key in (
                    "adjclose",
                    "adjustedclose"
                )
                if key in normalized
            ),
            None
        )

        require(
            date_column is not None,
            f"{ticker}: brak kolumny dat"
        )

        require(
            adj_column is not None,
            f"{ticker}: brak Adj Close"
        )

        dates = date_series(
            frame,
            date_column
        )

        prices = numeric(
            frame[adj_column]
        )

        require(
            prices.notna().all()
            and (prices > 0).all(),
            f"{ticker}: nieprawidlowe Adj Close"
        )

        require(
            len(frame) == item["observations"],
            f"{ticker}: niezgodna liczba notowan"
        )

        actual = set(
            dates[dates >= MONTHLY_BASE]
        )

        require(
            actual == expected,
            f"{ticker}: niepelne pokrycie sesji"
        )

        total_rows += len(frame)

        if ticker == "XLC":

            warn(
                "XLC: historia od 2018; "
                "wymagany okres jest kompletny"
            )

        details.append({
            "ticker": ticker,
            "observations": len(frame),
            "required_completeness_pct": 100.0,
        })

        print(
            f"  {ticker}: {len(frame)} | PASS"
        )

    return {
        "etfs": len(details),
        "total_rows": total_rows,
        "details": details,
    }


# ============================================================
# 6. AUDYT ESG
# ============================================================

def audit_esg():

    previous = accepted_audit(
        RESULTS / "esg_data_audit.json"
    )

    path = RAW / "esg/esg_ratings.csv"

    register_file(
        path,
        previous["sha256"]
    )

    frame = read_csv(path)

    require(
        len(frame) == 10
        and set(frame["ticker"]) == set(TICKERS),
        "ESG: niekompletny zestaw spolek"
    )

    scores = numeric(
        frame["esg_risk_score"]
    )

    require(
        scores.notna().all()
        and (scores >= 0).all(),
        "ESG: nieprawidlowe ratingi"
    )

    require(
        set(frame["provider"]) == {"Sustainalytics"},
        "ESG: niejednolity dostawca"
    )

    require(
        frame["source_url"].notna().all(),
        "ESG: brak adresu zrodla"
    )

    warn(
        "ESG: ratingi bez potwierdzonych dat "
        "historycznych; analiza retrospektywna"
    )

    warn(
        "ESG: XOM z alternatywnej platformy Saxo"
    )

    return {
        "ratings": len(frame),
        "provider": "Sustainalytics",
        "previous_warning_count": (
            previous["warning_count"]
        ),
        "historical_rating_dates": int(
            frame["rating_date"].notna().sum()
        ),
    }


# ============================================================
# 7. AUDYT FUNDAMENTOW SEKTOROWYCH
# ============================================================

def audit_sector_fundamentals():

    manifest = read_json(
        RAW / (
            "sector_data/fundamentals/"
            "sector_fundamentals_manifest.json"
        )
    )

    previous = accepted_audit(
        RESULTS / "sector_extraction_audit.json"
    )

    require(
        manifest["status"] == "PASS",
        "Fundamenty: niezaliczony manifest"
    )

    files = manifest["files"]

    require(
        len(files) == 10
        and {item["ticker"] for item in files}
        == set(ETF_MAP),
        "Fundamenty: niezgodny zestaw PDF"
    )

    for item in files:

        verify_manifest_file(item)

        require(
            item["report_date"] == "2026-09-30",
            "Fundamenty: niezgodna data"
        )

    path = (
        PROCESSED / "sector_fundamentals.csv"
    )

    register_file(
        path,
        previous["csv_sha256"]
    )

    frame = read_csv(path)

    require(
        len(frame) == 10
        and set(frame["ticker"]) == set(ETF_MAP),
        "Fundamenty: niekompletny CSV"
    )

    require(
        set(frame["report_date"]) == {"2026-09-30"},
        "Fundamenty: niezgodna data CSV"
    )

    for column in FUNDAMENTAL_COLUMNS:

        values = numeric(frame[column])

        require(
            values.notna().all(),
            f"Fundamenty: brak {column}"
        )

    require(
        previous["extracted_metrics"] == 80,
        "Fundamenty: niezgodny poprzedni audyt"
    )

    return {
        "verified_pdfs": len(files),
        "verified_metrics": 80,
        "report_date": "2026-09-30",
    }


# ============================================================
# 8. AUDYT EVENT STUDY
# ============================================================

def audit_event_study():

    previous = accepted_audit(
        RESULTS / "event_dataset_audit.json"
    )

    documents = read_json(
        RAW / (
            "corporate_events/event_documents/"
            "event_documents_manifest.json"
        )
    )

    document_audit = accepted_audit(
        RESULTS / "event_documents_audit.json"
    )

    require(
        documents == document_audit,
        "Event Study: niezgodne manifesty"
    )

    require(
        documents["accepted_companies"] == 10,
        "Event Study: brak dokumentacji spolek"
    )

    verified_documents = 0

    for item in documents["results"]:

        for document in [
            item["index"],
            *item["documents"]
        ]:

            verify_manifest_file(document)

            verified_documents += 1

            if document.get("text_file"):

                register_file(
                    ROOT / document["text_file"],
                    document["text_sha256"]
                )

                verified_documents += 1

    require(
        verified_documents == 72,
        "Event Study: niezgodna liczba dokumentow"
    )

    dates_audit = accepted_audit(
        RESULTS / "event_dates_audit.json"
    )

    candidates_audit = accepted_audit(
        RESULTS / "event_candidates_audit.json"
    )

    register_file(
        PROCESSED / "event_candidates.csv",
        candidates_audit["output_sha256"]
    )

    for filename, expected_hash in (
        dates_audit["output_sha256"].items()
    ):

        register_file(
            ROOT / filename,
            expected_hash
        )

    for filename, expected_hash in (
        previous["input_sha256"].items()
    ):

        register_file(
            ROOT / filename,
            expected_hash
        )

    path = (
        PROCESSED / "event_study_dataset.csv"
    )

    register_file(
        path,
        previous["output_sha256"]
    )

    frame = read_csv(path)

    require(
        len(frame) == 1410,
        "Event Study: niezgodna liczba obserwacji"
    )

    require(
        set(frame["ticker"]) == set(TICKERS),
        "Event Study: niezgodne tickery"
    )

    require(
        not frame.duplicated(
            ["ticker", "relative_day"]
        ).any(),
        "Event Study: duplikaty"
    )

    require(
        not frame.isna().any().any(),
        "Event Study: brakujace komorki"
    )

    expected_offsets = (
        set(range(-150, -30))
        | set(range(-10, 11))
    )

    for ticker in TICKERS:

        group = frame.loc[
            frame["ticker"] == ticker
        ]

        require(
            len(group) == 141
            and set(group["relative_day"])
            == expected_offsets,
            f"{ticker}: niezgodne okna Event Study"
        )

    return_columns = [
        "stock_return",
        "stock_log_return",
        "sp500_return",
        "sp500_log_return",
        "spy_return",
        "spy_log_return",
    ]

    for column in return_columns:

        values = numeric(
            frame[column]
        )

        require(
            values.notna().all(),
            f"Event Study: brak {column}"
        )

    require(
        previous["total_returns"] == 8460,
        "Event Study: niezgodna liczba stop zwrotu"
    )

    require(
        previous["error_count"] == 0,
        "Event Study: poprzedni audyt zawiera bledy"
    )

    require(
        all(previous["checks"].values()),
        "Event Study: niezaliczone testy"
    )

    warn(
        "Event Study: GOOGL i NEE - "
        "ograniczona dokladnosc czasu publikacji"
    )

    warn(
        "Event Study: nakladajace sie daty "
        "i okna zdarzen"
    )

    return {
        "companies": 10,
        "verified_documents": verified_documents,
        "observations": len(frame),
        "estimation_observations": int(
            (frame["window_type"] == "ESTIMATION").sum()
        ),
        "event_observations": int(
            (frame["window_type"] == "EVENT").sum()
        ),
        "return_values": len(frame) * len(return_columns),
    }


# ============================================================
# PROGRAM GLOWNY
# ============================================================

def main():

    print("=" * 75)
    print("FINANCIAL ANALYSIS PROJECT")
    print("GLOBAL DATA QUALITY AUDIT")
    print("=" * 75)

    tests = [
        (
            "01 | STOOQ - EQUITY AND MARKET PRICES",
            audit_stooq
        ),
        (
            "02 | FRED - MACROECONOMIC DATA",
            audit_fred
        ),
        (
            "03 | FAMA-FRENCH - RISK FACTORS",
            audit_factors
        ),
        (
            "04 | SEC EDGAR - FINANCIAL DATA",
            audit_sec
        ),
        (
            "05 | SECTOR ETF - MARKET DATA",
            audit_sector_prices
        ),
        (
            "06 | ESG - RISK RATINGS",
            audit_esg
        ),
        (
            "07 | SECTOR FUNDAMENTALS",
            audit_sector_fundamentals
        ),
        (
            "08 | EVENT STUDY DATASET",
            audit_event_study
        ),
    ]

    for name, function in tests:

        run_test(name, function)

    failed = sum(
        item["status"] == "FAIL"
        for item in TEST_RESULTS
    )

    accepted = len(TEST_RESULTS) - failed

    status = (
        "FAIL"
        if failed
        else "PASS_WITH_WARNINGS"
        if WARNINGS
        else "PASS"
    )

    verified = sum(
        item["integrity_status"] == "VERIFIED"
        for item in FILE_REGISTRY.values()
    )

    baseline = (
        len(FILE_REGISTRY) - verified
    )

    total_bytes = sum(
        item["bytes"]
        for item in FILE_REGISTRY.values()
    )

    # --------------------------------------------------------
    # ZAPIS REJESTRU PLIKOW
    # --------------------------------------------------------

    inventory_rows = sorted(
        FILE_REGISTRY.values(),
        key=lambda item: item["file"]
    )

    with INVENTORY.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "file",
                "bytes",
                "sha256",
                "integrity_status",
            ]
        )

        writer.writeheader()
        writer.writerows(inventory_rows)

    inventory_hash = hashlib.sha256(
        INVENTORY.read_bytes()
    ).hexdigest()

    # --------------------------------------------------------
    # RAPORT GLOBALNY
    # --------------------------------------------------------

    report = {
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "status": status,
        "analysis_cutoff": CUTOFF,
        "companies": TICKERS,

        "expected_modules": len(tests),
        "accepted_modules": accepted,
        "failed_modules": failed,

        "registered_files": len(FILE_REGISTRY),
        "verified_against_previous_hash": verified,
        "baseline_hash_created": baseline,
        "total_bytes": total_bytes,

        "warning_count": len(WARNINGS),
        "warnings": WARNINGS,

        "inventory_file": relative(INVENTORY),
        "inventory_sha256": inventory_hash,

        "software": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },

        "methodological_notes": [
            "No raw source files were modified.",
            "No missing values were interpolated.",
            "Baseline hashes do not independently "
            "authenticate the original provider.",
            "SEC financial statement semantic "
            "validation remains necessary.",
            "Factor models must use common periods.",
            "ESG analysis is retrospective.",
            "Event Study cross-sectional dependence "
            "must be considered.",
        ],

        "results": TEST_RESULTS,
    }

    temporary = AUDIT.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temporary.replace(AUDIT)

    # --------------------------------------------------------
    # PODSUMOWANIE
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("PODSUMOWANIE GLOBAL DATA QUALITY AUDIT")
    print("=" * 75)

    for item in TEST_RESULTS:

        print(
            f"{item['test']}: {item['status']}"
        )

    print("-" * 75)

    print(
        f"Zaakceptowane moduly: {accepted}/{len(tests)}"
    )

    print(
        f"Zarejestrowane pliki: {len(FILE_REGISTRY)}"
    )

    print(
        f"Zweryfikowane poprzednie SHA-256: {verified}"
    )

    print(
        f"Nowe sumy bazowe SHA-256: {baseline}"
    )

    print(
        f"Rozmiar danych: {total_bytes / 1024**2:.2f} MB"
    )

    print(f"Bledy modulow: {failed}")
    print(f"Ostrzezenia: {len(WARNINGS)}")
    print(f"Wynik audytu: {status}")

    print(f"\nRaport audytu: {AUDIT}")
    print(f"Rejestr plikow: {INVENTORY}")

    print("=" * 75)

    return 0 if failed == 0 else 1


if __name__ == "__main__":

    raise SystemExit(main())