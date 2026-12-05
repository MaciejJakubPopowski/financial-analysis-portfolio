
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


# ============================================================
# KONFIGURACJA
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
OUTPUT = RAW / "sector_data"
RESULTS = ROOT / "results"

OUTPUT.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

START = "2016-01-01"
END = "2026-11-01"

REQUIRED_START = "2021-10-01"
CUTOFF = "2026-10-31"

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


# ============================================================
# KALENDARZ SESJI NA PODSTAWIE SPY
# ============================================================

spy_path = RAW / "stooq" / "spy_us_d.csv"

spy = pd.read_csv(spy_path)

spy_dates = pd.DatetimeIndex(
    pd.to_datetime(
        spy.iloc[:, 0],
        errors="raise"
    )
).normalize()

expected_dates = spy_dates[
    (spy_dates >= REQUIRED_START)
    & (spy_dates <= CUTOFF)
]

if expected_dates.empty:
    raise RuntimeError(
        "Brak wymaganych dat w pliku SPY."
    )

if expected_dates.has_duplicates:
    raise RuntimeError(
        "Wykryto duplikaty dat w pliku SPY."
    )


# ============================================================
# WALIDACJA DANYCH
# ============================================================

def validate(data, ticker):

    errors = []

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume",
        "Dividends",
        "Stock Splits",
    ]

    if data.empty:
        raise ValueError("Pusty zbior danych")

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Brak kolumn: {missing_columns}"
        )

    if data.index.has_duplicates:
        errors.append("Zduplikowane daty")

    if not data.index.is_monotonic_increasing:
        errors.append("Niechronologiczne daty")

    numeric = data[required_columns].apply(
        pd.to_numeric,
        errors="coerce"
    )

    if not np.isfinite(numeric.to_numpy()).all():
        errors.append("Braki lub wartosci nieskonczone")

    prices = numeric[
        ["Open", "High", "Low", "Close", "Adj Close"]
    ]

    if (prices <= 0).any().any():
        errors.append("Niedodatnie ceny")

    if (numeric["Volume"] < 0).any():
        errors.append("Ujemny wolumen")

    if (
        numeric["High"]
        < numeric[["Open", "Close", "Low"]].max(axis=1)
    ).any():
        errors.append("Nieprawidlowa cena High")

    if (
        numeric["Low"]
        > numeric[["Open", "Close", "High"]].min(axis=1)
    ).any():
        errors.append("Nieprawidlowa cena Low")

    if data.index.min() < pd.Timestamp(START):
        errors.append("Dane przed data poczatkowa")

    if data.index.max() > pd.Timestamp(CUTOFF):
        errors.append("Dane po dacie granicznej")

    # Kontrola pelnego wymaganego okresu 5-letniego
    missing_dates = expected_dates.difference(
        data.index
    )

    if len(missing_dates) > 0:
        errors.append(
            f"Brak wymaganych sesji: {len(missing_dates)}"
        )

    # Kontrola dodatkowej historii
    full_start = (
        "2018-06-18"
        if ticker == "XLC"
        else START
    )

    historical_dates = spy_dates[
        (spy_dates >= full_start)
        & (spy_dates <= CUTOFF)
    ]

    historical_missing = historical_dates.difference(
        data.index
    )

    completeness = (
        100
        * (len(expected_dates) - len(missing_dates))
        / len(expected_dates)
    )

    return {
        "errors": errors,
        "observations": len(data),
        "first_date": str(data.index.min().date()),
        "last_date": str(data.index.max().date()),
        "required_completeness_pct": round(
            completeness, 6
        ),
        "missing_required_dates": [
            str(d.date()) for d in missing_dates
        ],
        "missing_extended_history": [
            str(d.date()) for d in historical_missing
        ],
    }


# ============================================================
# POBIERANIE DANYCH
# ============================================================

manifest = []
passed = 0

print("=" * 70)
print("FINANCIAL ANALYSIS PROJECT")
print("SECTOR ETF - DATA COLLECTION")
print("=" * 70)

for index, (ticker, info) in enumerate(
    SECTORS.items(),
    start=1
):

    sector, company = info
    path = OUTPUT / f"{ticker}_sector_daily.csv"

    print(
        f"\n[{index}/10] {ticker} | {sector}",
        flush=True
    )

    entry = {
        "ticker": ticker,
        "sector": sector,
        "company": company,
        "source": "Yahoo Finance via yfinance",
        "source_url": (
            f"https://finance.yahoo.com/quote/"
            f"{ticker}/history/"
        ),
        "file": path.relative_to(ROOT).as_posix(),
    }

    try:

        if path.exists():

            print("  Weryfikacja istniejacego pliku")

            data = pd.read_csv(
                path,
                index_col="Date",
                parse_dates=True
            )

            source_status = "existing"

        else:

            time.sleep(2)

            data = yf.download(
                ticker,
                start=START,
                end=END,
                interval="1d",
                auto_adjust=False,
                back_adjust=False,
                actions=True,
                repair=False,
                threads=False,
                progress=False,
                keepna=True,
                ignore_tz=True,
                multi_level_index=False,
                timeout=60,
            )

            source_status = "downloaded"

        if data is None or data.empty:
            raise ValueError("Nie pobrano danych")

        data.index = pd.DatetimeIndex(
            data.index
        )

        if data.index.tz is not None:
            data.index = data.index.tz_localize(None)

        data.index = data.index.normalize()
        data.index.name = "Date"

        audit = validate(data, ticker)

        entry.update(audit)
        entry["download_status"] = source_status

        if audit["errors"]:

            entry["status"] = "FAIL"

            for error in audit["errors"]:
                print(f"  BLAD: {error}")

        else:

            if not path.exists():

                temporary = path.with_suffix(
                    ".csv.tmp"
                )

                data.to_csv(
                    temporary,
                    encoding="utf-8"
                )

                temporary.replace(path)

            raw = path.read_bytes()

            entry["sha256"] = hashlib.sha256(
                raw
            ).hexdigest()

            entry["bytes"] = len(raw)
            entry["status"] = "PASS"

            passed += 1

            print(f"  PASS: {len(data)} obserwacji")

            print(
                f"  Zakres: "
                f"{audit['first_date']} - "
                f"{audit['last_date']}"
            )

            print(
                f"  Kompletność okresu badawczego: "
                f"{audit['required_completeness_pct']:.2f}%"
            )

            if audit["missing_extended_history"]:
                print(
                    "  UWAGA: sprawdz dodatkowa historie:",
                    len(audit["missing_extended_history"])
                )

    except Exception as error:

        entry["status"] = "FAIL"
        entry["errors"] = [str(error)]

        print(f"  BLAD: {error}")

    manifest.append(entry)


# ============================================================
# RAPORT KONTROLI JAKOSCI
# ============================================================

report = {

    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),

    "source": "Yahoo Finance via yfinance",

    "yfinance_version": yf.__version__,
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,

    "start": START,
    "cutoff": CUTOFF,
    "required_start": REQUIRED_START,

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

report_path = OUTPUT / "sector_manifest.json"

report_path.write_text(
    json.dumps(
        report,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

audit_path = RESULTS / "sector_data_audit.json"

audit_path.write_text(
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
print("PODSUMOWANIE POBIERANIA DANYCH SEKTOROWYCH")
print("=" * 70)

print(f"ETF-y poprawne: {passed}/10")
print(f"Testy FAIL: {10 - passed}")

print(
    f"Laczna liczba zaakceptowanych obserwacji: "
    f"{sum(x.get('observations', 0) for x in manifest if x['status'] == 'PASS')}"
)

print(f"Wynik audytu: {report['status']}")
print(f"Dane zapisano: {OUTPUT}")
print(f"Raport zapisano: {audit_path}")

print("=" * 70)

raise SystemExit(
    0 if passed == len(SECTORS) else 1
)
