
import csv
import hashlib
import json

from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlparse


# ============================================================
# KONFIGURACJA PROJEKTU
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/raw/esg/esg_ratings.csv"
OUTPUT = ROOT / "results/esg_data_audit.json"

CUTOFF = date(2026, 10, 31)

TICKERS = set(
    "AAPL JPM XOM JNJ WMT AMZN CAT GOOGL NEE NEM".split()
)

COLUMNS = (
    "ticker esg_risk_score score_decimals risk_category "
    "company_exposure exposure_category manageable_risk "
    "managed_risk managed_risk_pct management_gap "
    "management_gap_pct unmanageable_risk "
    "overall_unmanaged_risk controversy_level "
    "environmental_risk social_risk governance_risk "
    "provider platform collection_date rating_date source_url"
).split()

BREAKDOWN = (
    "company_exposure manageable_risk managed_risk "
    "managed_risk_pct management_gap management_gap_pct "
    "unmanageable_risk overall_unmanaged_risk"
).split()

PILLARS = (
    "environmental_risk social_risk governance_risk"
).split()

D = Decimal


# ============================================================
# KLASYFIKACJA RYZYKA ESG
# ============================================================

def category(score):

    limits = [
        (10, "Negligible"),
        (20, "Low"),
        (30, "Medium"),
        (40, "High"),
    ]

    for limit, name in limits:

        if score < limit:
            return name

    return "Severe"


# ============================================================
# AUDYT POJEDYNCZEJ SPOLKI
# ============================================================

def audit_row(row):

    errors = []
    warnings = []
    values = {}

    numeric_columns = [
        "esg_risk_score",
        *BREAKDOWN,
        "controversy_level",
        *PILLARS,
    ]

    for key in numeric_columns:

        text = row[key].strip()

        if not text:
            continue

        try:

            value = D(text)

            if not value.is_finite() or value < 0:
                raise ValueError()

            if key.endswith("_pct") and value > 100:
                raise ValueError()

            if (
                key == "controversy_level"
                and value not in map(D, range(1, 6))
            ):
                raise ValueError()

            values[key] = value

        except (InvalidOperation, ValueError):

            errors.append(
                f"Nieprawidlowa wartosc: {key}"
            )


    # ========================================================
    # KONTROLA TOLERANCJI MATEMATYCZNYCH
    # ========================================================

    def check(total, parts, tolerance):

        if all(k in values for k in [total, *parts]):

            diff = abs(
                values[total]
                - sum(values[k] for k in parts)
            )

            if diff > D(tolerance):

                errors.append(
                    f"{total}: roznica "
                    f"{diff} > {tolerance}"
                )


    # ========================================================
    # KONTROLA GLOWNEGO RATINGU
    # ========================================================

    score = values.get("esg_risk_score")

    if score is None:

        errors.append(
            "Brak poprawnego ratingu ESG"
        )

    else:

        if category(score) != row["risk_category"]:

            errors.append(
                "Niezgodna kategoria ryzyka"
            )

        if (
            row["score_decimals"] not in ("1", "2")
            or (
                row["score_decimals"] in ("1", "2")
                and max(
                    0, -score.as_tuple().exponent
                ) != int(row["score_decimals"])
            )
        ):

            errors.append(
                "Niezgodna precyzja ratingu"
            )


    # ========================================================
    # KONTROLA SKLADOWYCH RYZYKA
    # ========================================================

    check(
        "company_exposure",
        ["manageable_risk", "unmanageable_risk"],
        "0.15"
    )

    check(
        "manageable_risk",
        ["managed_risk", "management_gap"],
        "0.15"
    )

    check(
        "overall_unmanaged_risk",
        ["management_gap", "unmanageable_risk"],
        "0.15"
    )

    check(
        "esg_risk_score",
        PILLARS,
        "0.02"
    )


    # ========================================================
    # KONTROLA WARTOSCI PROCENTOWYCH
    # ========================================================

    if (
        "managed_risk_pct" in values
        and "management_gap_pct" in values
    ):

        percentage_sum = (
            values["managed_risk_pct"]
            + values["management_gap_pct"]
        )

        if abs(
            percentage_sum - D("100")
        ) > D("0.10"):

            errors.append(
                "Suma procentow ryzyka nie wynosi 100%"
            )


    # ========================================================
    # POROWNANIE RATINGU Z RYZYKIEM NIEZARZADZANYM
    # ========================================================

    if (
        score is not None
        and "overall_unmanaged_risk" in values
        and row["score_decimals"] in ("1", "2")
    ):

        tolerance = (
            D("0.05")
            + D("0.5")
            * D(10) ** -int(row["score_decimals"])
        )

        difference = abs(
            score - values["overall_unmanaged_risk"]
        )

        if difference > tolerance:

            errors.append(
                "Niezgodnosc ratingu "
                "i Overall Unmanaged Risk"
            )


    # ========================================================
    # KONTROLA DANYCH OPCJONALNYCH
    # ========================================================

    for group, name in [

        (BREAKDOWN, "rozklad ryzyka"),
        (PILLARS, "skladowe E/S/G"),

    ]:

        missing = [
            key for key in group
            if key not in values
        ]

        if missing:

            warnings.append(
                f"Niepelny {name}: "
                f'{", ".join(missing)}'
            )

    if "controversy_level" not in values:

        warnings.append(
            "Brak poziomu kontrowersji"
        )


    # ========================================================
    # KONTROLA DOSTAWCY I ZRODEL
    # ========================================================

    if row["provider"] != "Sustainalytics":

        errors.append(
            "Niezgodny dostawca ratingu"
        )

    if row["platform"] not in (
        "Morningstar",
        "Saxo Bank"
    ):

        errors.append(
            "Nieznana platforma"
        )

    elif row["platform"] == "Saxo Bank":

        warnings.append(
            "Inna platforma: potwierdzic "
            "porownywalnosc i aktualnosc ratingu"
        )

    url = urlparse(row["source_url"])

    domains = {
        "Morningstar": "www.morningstar.com",
        "Saxo Bank": "www.home.saxo",
    }

    if (
        url.scheme != "https"
        or url.hostname != domains.get(row["platform"])
    ):

        errors.append(
            "Nieprawidlowy adres zrodla"
        )


    # ========================================================
    # KONTROLA DAT I RYZYKA LOOK-AHEAD BIAS
    # ========================================================

    try:

        collected = date.fromisoformat(
            row["collection_date"]
        )

        if row["rating_date"]:

            rated = date.fromisoformat(
                row["rating_date"]
            )

            if rated > collected:

                errors.append(
                    "Data ratingu pozniejsza "
                    "od daty pozyskania"
                )

            if rated > CUTOFF:

                warnings.append(
                    "Rating po dacie granicznej badania"
                )

        else:

            warnings.append(
                "Brak potwierdzonej daty ratingu"
            )

        if collected > CUTOFF:

            warnings.append(
                "Dane pozyskane po dacie granicznej "
                "- analiza retrospektywna"
            )

    except ValueError:

        errors.append(
            "Nieprawidlowy format daty"
        )

    return errors, warnings


# ============================================================
# PROGRAM GLOWNY
# ============================================================

def main():

    errors = []
    results = []
    seen = set()

    raw = SOURCE.read_bytes()

    print("=" * 70)
    print("FINANCIAL ANALYSIS PROJECT")
    print("ESG DATA QUALITY AUDIT")
    print("=" * 70)

    with SOURCE.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.reader(file, strict=True)

        header = next(reader, [])

        if header != COLUMNS:

            errors.append(
                "Niezgodny naglowek CSV"
            )

        else:

            for index, fields in enumerate(
                reader,
                start=2
            ):

                if len(fields) != len(COLUMNS):

                    errors.append(
                        f"Wiersz {index}: "
                        f"{len(fields)} zamiast 22 kolumn"
                    )

                    continue

                row = dict(
                    zip(COLUMNS, fields)
                )

                ticker = row["ticker"]

                e, w = audit_row(row)

                if ticker in seen:

                    e.append(
                        "Powtorzony ticker"
                    )

                if ticker not in TICKERS:

                    e.append(
                        "Nieoczekiwany ticker"
                    )

                seen.add(ticker)

                status = (
                    "FAIL" if e
                    else "PASS_WITH_WARNINGS" if w
                    else "PASS"
                )

                results.append({

                    "ticker": ticker,
                    "status": status,
                    "errors": e,
                    "warnings": w,

                })

                print(
                    f"\n{ticker}: {status}"
                )

                for message in e + w:

                    print(f"  {message}")


    # ========================================================
    # KONTROLA KOMPLETNOSCI PROBY
    # ========================================================

    if seen != TICKERS or len(results) != 10:

        errors.append(

            f"Niezgodna proba: "
            f"brak {sorted(TICKERS - seen)}, "
            f"dodatkowe {sorted(seen - TICKERS)}, "
            f"wiersze {len(results)}"

        )

    failed = sum(
        bool(row["errors"])
        for row in results
    )

    warning_count = sum(
        len(row["warnings"])
        for row in results
    )

    status = (

        "FAIL" if errors or failed
        else "PASS_WITH_WARNINGS" if warning_count
        else "PASS"

    )


    # ========================================================
    # RAPORT AUDYTU
    # ========================================================

    report = {

        "audit_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "source": SOURCE.relative_to(
            ROOT
        ).as_posix(),

        "sha256": hashlib.sha256(
            raw
        ).hexdigest(),

        "cutoff": CUTOFF.isoformat(),

        "status": status,

        "rows": len(results),

        "accepted": len(results) - failed,

        "failed": failed,

        "warning_count": warning_count,

        "errors": errors,

        "results": results,

    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT.write_text(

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

    print("\n" + "=" * 70)
    print("PODSUMOWANIE AUDYTU ESG")
    print("=" * 70)

    for message in errors:

        print(f"BLAD: {message}")

    print(
        f"Spolki sprawdzone: {len(results)}/10"
    )

    print(
        f"Zaakceptowane spolki: "
        f"{len(results) - failed}/10"
    )

    print(
        f"Spolki z bledami: {failed}"
    )

    print(
        f"Bledy strukturalne: {len(errors)}"
    )

    print(
        f"Liczba ostrzezen: {warning_count}"
    )

    print(
        f"Wynik audytu: {status}"
    )

    print(
        f"Raport zapisano: {OUTPUT}"
    )

    print("=" * 70)

    return int(status == "FAIL")


if __name__ == "__main__":

    raise SystemExit(main())
