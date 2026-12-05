
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]

MANIFEST = (
    ROOT / "data" / "raw"
    / "financial_statements"
    / "sec_manifest.json"
)

RESULTS = ROOT / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

manifest = json.loads(
    MANIFEST.read_text(encoding="utf-8")
)

files = manifest["files"]

passed = 0
failed = 0
total_bytes = 0
audit_results = []

print("=" * 70)
print("FINANCIAL ANALYSIS PROJECT")
print("SEC EDGAR - DATA INTEGRITY AUDIT")
print("=" * 70)

for index, entry in enumerate(files, start=1):

    path = ROOT / entry["path"]
    errors = []

    try:

        if not path.is_file():
            raise FileNotFoundError(path.name)

        raw = path.read_bytes()

        actual_hash = hashlib.sha256(raw).hexdigest()
        actual_size = len(raw)

        total_bytes += actual_size

        if actual_hash != entry["sha256"]:
            errors.append("Niezgodna suma SHA-256")

        if actual_size != entry["bytes"]:
            errors.append("Niezgodny rozmiar pliku")

        data = json.loads(raw)

        if not isinstance(data, dict):
            errors.append("Nieprawidlowa struktura JSON")

        elif path.name.endswith("_companyfacts.json"):

            if not data.get("facts", {}).get("us-gaap"):
                errors.append("Brak danych US GAAP")

    except Exception as error:

        errors.append(str(error))

    status = "FAIL" if errors else "PASS"

    if errors:
        failed += 1
    else:
        passed += 1

    audit_results.append({
        "file": entry["path"],
        "status": status,
        "errors": errors,
    })

    print(
        f"[{index:02d}/{len(files)}] "
        f"{status}: {path.name}"
    )

    for error in errors:
        print(f"    BLAD: {error}")


success = (
    failed == 0
    and len(files) > 0
    and manifest["companies_completed"] == 10
    and not manifest["errors"]
)

report = {
    "audit_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "files_expected": len(files),
    "files_passed": passed,
    "files_failed": failed,
    "total_bytes": total_bytes,
    "status": "PASS" if success else "FAIL",
    "results": audit_results,
}

output = RESULTS / "sec_integrity_audit.json"

output.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("PODSUMOWANIE AUDYTU")
print("=" * 70)

print(f"Pliki sprawdzone: {len(files)}")
print(f"Testy PASS: {passed}")
print(f"Testy FAIL: {failed}")
print(f"Rozmiar danych: {total_bytes / 1_000_000:.2f} MB")

print(f"Wynik audytu: {report['status']}")
print(f"Raport zapisano: {output}")

print("=" * 70)

raise SystemExit(0 if success else 1)
