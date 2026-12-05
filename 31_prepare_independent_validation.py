
import csv
import hashlib
import json
import re
import zipfile

from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"

CUTOFF = "2026-10-31"
TOLERANCE = 1e-12

FINAL_AUDIT = (
    RESULTS / "final_analytical_data_audit.json"
)

CONSOLIDATED_AUDIT = (
    RESULTS / "consolidated_results_audit.json"
)

MODULE_SUMMARY = (
    RESULTS / "consolidated_module_audits.csv"
)

PACKAGE = (
    ROOT / "independent_validation_package.zip"
)

TEMP_PACKAGE = (
    ROOT / "independent_validation_package.tmp.zip"
)

AUDIT_OUTPUT = (
    RESULTS / "independent_validation_package_audit.json"
)

ACCEPTED_STATUSES = {
    "PASS",
    "PASS_WITH_WARNINGS",
    "PASS_WITH_LIMITATIONS"
}

EXPECTED_MODULES = {
    "DESCRIPTIVE",
    "CAPM",
    "FAMA_FRENCH",
    "APT",
    "VAR_ES",
    "PANEL",
    "EVENT_STUDY",
    "ESG"
}

FILES = {}

HASH_CHECKS = 0


# ============================================================
# GENERAL HELPERS
# ============================================================

def require(condition, message):

    if not condition:

        raise ValueError(message)


def timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def write_json(path, payload):

    temporary = path.with_suffix(
        ".json.tmp"
    )

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)


def relative(path):

    return path.resolve().relative_to(
        ROOT.resolve()
    ).as_posix()


def resolve_path(value):

    normalized = str(value).replace(
        "\\", "/"
    )

    path = (ROOT / normalized).resolve()

    require(
        path.is_relative_to(ROOT.resolve()),
        f"Path outside project: {value}"
    )

    require(
        path.is_file(),
        f"Required file missing: {value}"
    )

    return path


# ============================================================
# VALIDATE PREVIOUS AUDIT
# ============================================================

def validate_audit(audit, label):

    require(
        audit.get("status")
        in ACCEPTED_STATUSES,
        f"{label}: audit not accepted"
    )

    require(
        audit.get("error_count") == 0,
        f"{label}: previous errors"
    )

    require(
        audit.get("analysis_cutoff") == CUTOFF,
        f"{label}: cutoff mismatch"
    )

    error = audit.get(
        "max_absolute_numerical_error"
    )

    require(
        error is not None
        and 0 <= float(error) <= TOLERANCE,
        f"{label}: numerical tolerance exceeded"
    )


# ============================================================
# REGISTER AND VERIFY FILES
# ============================================================

def register_file(
    path,
    category,
    expected_hash=None
):

    global HASH_CHECKS

    path = path.resolve()

    key = relative(path)

    require(
        path.is_file(),
        f"Missing file: {key}"
    )

    actual = sha256(path)

    if expected_hash is not None:

        require(
            isinstance(expected_hash, str)
            and re.fullmatch(
                r"[0-9a-fA-F]{64}",
                expected_hash
            ) is not None,
            f"Invalid expected SHA-256: {key}"
        )

        require(
            actual.lower()
            == expected_hash.lower(),
            f"SHA-256 mismatch: {key}"
        )

        HASH_CHECKS += 1

    if key in FILES:

        require(
            FILES[key]["sha256"] == actual,
            f"Conflicting source hash: {key}"
        )

        if category not in FILES[key]["categories"]:

            FILES[key]["categories"].append(
                category
            )

        if expected_hash is not None:

            FILES[key][
                "previous_hash_verified"
            ] = True

        return

    FILES[key] = dict(
        path=key,

        size_bytes=path.stat().st_size,

        sha256=actual,

        categories=[category],

        previous_hash_verified=(
            expected_hash is not None
        )
    )


# ============================================================
# VERIFY CONSOLIDATED SOURCES
# ============================================================

def verify_consolidated_sources():

    final = read_json(FINAL_AUDIT)

    consolidated = read_json(
        CONSOLIDATED_AUDIT
    )

    validate_audit(
        final,
        "Final analytical data"
    )

    validate_audit(
        consolidated,
        "Consolidated results"
    )

    require(
        final.get(
            "ready_for_model_estimation"
        ) is True,
        "Analytical data not approved"
    )

    require(
        consolidated.get(
            "consolidation_completed"
        ) is True,
        "Consolidation incomplete"
    )

    require(
        consolidated.get(
            "ready_for_independent_validation"
        ) is True,
        "Independent validation not approved"
    )

    require(
        consolidated["parent_audit_sha256"]
        == sha256(FINAL_AUDIT),
        "Final analytical audit hash mismatch"
    )

    require(
        consolidated[
            "completed_analytical_modules"
        ] == 8,
        "Incorrect analytical module count"
    )

    require(
        consolidated[
            "main_regression_models"
        ] == 150,
        "Incorrect model count"
    )

    require(
        consolidated[
            "verified_module_output_files"
        ] == 44,
        "Incorrect module output count"
    )

    sources = consolidated["source_sha256"]

    outputs = consolidated["output_sha256"]

    require(
        len(sources) == 72,
        "Expected 72 consolidated source files"
    )

    require(
        len(outputs) == 9,
        "Expected 9 consolidated output files"
    )

    register_file(
        FINAL_AUDIT,
        "FINAL_ANALYTICAL_AUDIT",
        consolidated["parent_audit_sha256"]
    )

    register_file(
        CONSOLIDATED_AUDIT,
        "CONSOLIDATED_AUDIT"
    )

    for key, expected in sources.items():

        register_file(
            resolve_path(key),
            "CONSOLIDATED_SOURCE",
            expected
        )

    for key, expected in outputs.items():

        register_file(
            resolve_path(key),
            "CONSOLIDATED_OUTPUT",
            expected
        )

    print("Final analytical audit: PASS")

    print("Consolidated results audit: PASS")

    print("Consolidated source files: 72/72")

    print("Consolidated output files: 9/9")

    return final, consolidated


# ============================================================
# VERIFY EIGHT MODULE AUDITS
# ============================================================

def register_module_audits(consolidated):

    with MODULE_SUMMARY.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        records = list(
            csv.DictReader(file)
        )

    require(
        len(records) == 8,
        "Expected eight module audit records"
    )

    require(
        {row["module"] for row in records}
        == EXPECTED_MODULES,
        "Incorrect module coverage"
    )

    module_hashes = consolidated[
        "module_audit_sha256"
    ]

    registered_outputs = set()

    for row in records:

        module = row["module"]

        path = resolve_path(
            row["audit_file"]
        )

        expected = module_hashes[module]

        require(
            expected == row["audit_sha256"],
            f"{module}: audit reference mismatch"
        )

        register_file(
            path,
            "MODULE_AUDIT_" + module,
            expected
        )

        audit = read_json(path)

        validate_audit(
            audit,
            module
        )

        outputs = audit["output_sha256"]

        count = 0

        for key, digest in outputs.items():

            if not str(key).lower().endswith(
                ".csv"
            ):

                continue

            source = resolve_path(key)

            rel = relative(source)

            require(
                rel not in registered_outputs,
                f"Duplicate module output: {rel}"
            )

            register_file(
                source,
                "MODULE_OUTPUT_" + module,
                digest
            )

            registered_outputs.add(rel)

            count += 1

        require(
            count == int(
                row["verified_csv_files"]
            ),
            f"{module}: output count mismatch"
        )

        print(
            f"{module:15s} | "
            f"{count} output files | PASS"
        )

    require(
        len(registered_outputs) == 44,
        "Expected 44 module output files"
    )

    print("Module audits: 8/8")

    print("Module output files: 44/44")

    return len(registered_outputs)


# ============================================================
# REGISTER APPROVED DATA INPUTS
#
# Original numerical CSV sources are included.
# Large SEC HTML and JSON documents are excluded
# from this numerical replication package.
# ============================================================

def register_analytical_inputs(final):

    inventory = final[
        "verified_file_sha256"
    ]

    counts = dict(
        raw_csv=0,
        processed_csv=0,
        prior_json_audits=0
    )

    for key, expected in inventory.items():

        normalized = str(key).replace(
            "\\", "/"
        )

        suffix = Path(normalized).suffix.lower()

        category = None

        if (
            normalized.startswith("data/raw/")
            and suffix == ".csv"
        ):

            category = "ORIGINAL_NUMERICAL_SOURCE"

            counts["raw_csv"] += 1

        elif (
            normalized.startswith("data/processed/")
            and suffix == ".csv"
        ):

            category = "APPROVED_PROCESSED_DATA"

            counts["processed_csv"] += 1

        elif (
            normalized.startswith("results/")
            and suffix == ".json"
            and "audit" in Path(
                normalized
            ).name.lower()
        ):

            category = "PREVIOUS_DATA_AUDIT"

            counts["prior_json_audits"] += 1

        if category is not None:

            register_file(
                resolve_path(normalized),
                category,
                expected
            )

    require(
        counts["processed_csv"] > 0,
        "No approved processed data found"
    )

    print(
        "Original numerical CSV sources: "
        f"{counts['raw_csv']}"
    )

    print(
        "Approved processed CSV sources: "
        f"{counts['processed_csv']}"
    )

    print(
        "Previous data audits: "
        f"{counts['prior_json_audits']}"
    )

    return counts


# ============================================================
# CHECK REQUIRED REPLICATION INPUTS
# ============================================================

def verify_required_inputs():

    required = [
        "market_prices_aligned.csv",
        "market_returns_daily.csv",
        "market_returns_monthly.csv",
        "market_factors_daily.csv",
        "market_factors_monthly.csv",
        "market_macro_monthly.csv",
        "panel_model_monthly.csv",
        "panel_fundamental_monthly.csv",
        "event_study_dataset.csv",
        "esg_cross_section.csv",
        "sector_fundamentals.csv"
    ]

    filenames = {
        Path(key).name
        for key in FILES
    }

    missing = [
        filename
        for filename in required
        if filename not in filenames
    ]

    require(
        not missing,
        "Missing replication inputs: "
        + ", ".join(missing)
    )

    print(
        f"Core replication inputs: "
        f"{len(required)}/{len(required)}"
    )

    return len(required)


# ============================================================
# CREATE VALIDATION MANIFEST
# ============================================================

def build_manifest(
    counts,
    module_output_count,
    core_inputs
):

    records = [
        FILES[key]
        for key in sorted(FILES)
    ]

    return dict(
        created_utc=timestamp(),

        package_version="1.0",

        analysis_cutoff=CUTOFF,

        numerical_tolerance=TOLERANCE,

        companies=10,

        analytical_modules=8,

        main_regression_models=150,

        module_output_files=module_output_count,

        consolidated_output_files=9,

        consolidated_source_files=72,

        core_replication_inputs=core_inputs,

        registered_files=len(records),

        prior_sha256_checks=HASH_CHECKS,

        files_with_previous_hash_verified=sum(
            record["previous_hash_verified"]
            for record in records
        ),

        total_uncompressed_bytes=sum(
            record["size_bytes"]
            for record in records
        ),

        analytical_input_counts=counts,

        independent_replication_completed=False,

        package_scope=[
            "Numerical model replication",
            "Market and macroeconomic data validation",
            "Financial and sector numerical results",
            "Risk and event study validation",
            "ESG analysis validation",
            "Audit and result integrity verification"
        ],

        exclusions=[
            "Original SEC annual report HTML documents",
            "Original SEC CompanyFacts JSON documents",
            "Large raw semantic evidence documents",
            "Virtual environment",
            "Python cache files",
            "Personal configuration files"
        ],

        files=records
    )


# ============================================================
# CREATE ZIP PACKAGE
#
# Preserve project-relative paths.
# Do not modify previous project data.
# ============================================================

def create_package(manifest):

    if TEMP_PACKAGE.exists():

        TEMP_PACKAGE.unlink()

    with zipfile.ZipFile(
        TEMP_PACKAGE,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True
    ) as archive:

        for key in sorted(FILES):

            path = resolve_path(key)

            archive.write(
                path,
                arcname=key
            )

        archive.writestr(
            "validation_manifest.json",

            json.dumps(
                manifest,
                indent=2,
                ensure_ascii=False,
                allow_nan=False
            )
        )

    print("ZIP package creation: PASS")


# ============================================================
# VERIFY EVERY ARCHIVED FILE
#
# CRC validation and independent SHA-256 verification.
# ============================================================

def verify_package(manifest):

    expected_names = (
        set(FILES)
        | {"validation_manifest.json"}
    )

    count = 0

    with zipfile.ZipFile(
        TEMP_PACKAGE,
        mode="r"
    ) as archive:

        require(
            archive.testzip() is None,
            "ZIP CRC verification failed"
        )

        names = archive.namelist()

        require(
            len(names) == len(set(names)),
            "Duplicate ZIP entries"
        )

        require(
            set(names) == expected_names,
            "ZIP content mismatch"
        )

        saved_manifest = json.loads(
            archive.read(
                "validation_manifest.json"
            )
        )

        require(
            saved_manifest == manifest,
            "Manifest read-back mismatch"
        )

        for key, record in FILES.items():

            digest = hashlib.sha256()

            size = 0

            with archive.open(key) as file:

                for block in iter(
                    lambda: file.read(1024 * 1024),
                    b""
                ):

                    digest.update(block)

                    size += len(block)

            require(
                digest.hexdigest()
                == record["sha256"],
                f"Archived SHA-256 mismatch: {key}"
            )

            require(
                size == record["size_bytes"],
                f"Archived file size mismatch: {key}"
            )

            count += 1

    require(
        count == len(FILES),
        "Incomplete ZIP verification"
    )

    TEMP_PACKAGE.replace(PACKAGE)

    print("ZIP CRC verification: PASS")

    print("Manifest read-back verification: PASS")

    print(
        f"Archived file SHA-256: "
        f"{count}/{len(FILES)}"
    )

    return count


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75, flush=True)

    print("FINANCIAL ANALYSIS PROJECT")

    print("INDEPENDENT VALIDATION PACKAGE")

    print("=" * 75, flush=True)

    print("\n01 | VERIFY CONSOLIDATED RESULTS")

    final, consolidated = (
        verify_consolidated_sources()
    )

    print("\n02 | VERIFY MODULE AUDITS")

    module_output_count = (
        register_module_audits(
            consolidated
        )
    )

    print("\n03 | REGISTER APPROVED DATA")

    counts = register_analytical_inputs(
        final
    )

    core_inputs = verify_required_inputs()

    print("\n04 | BUILD VALIDATION MANIFEST")

    manifest = build_manifest(
        counts,
        module_output_count,
        core_inputs
    )

    print(
        f"Unique registered files: "
        f"{len(FILES)}"
    )

    print(
        f"Previous SHA-256 checks: "
        f"{HASH_CHECKS}"
    )

    print("\n05 | CREATE VALIDATION ZIP")

    create_package(manifest)

    print("\n06 | VERIFY ARCHIVE CONTENTS")

    verified_files = verify_package(
        manifest
    )

    package_size = PACKAGE.stat().st_size

    report = dict(
        created_utc=timestamp(),

        status="PASS",

        analysis_cutoff=CUTOFF,

        registered_files=len(FILES),

        verified_archived_files=verified_files,

        module_audits=8,

        module_output_files=module_output_count,

        consolidated_output_files=9,

        main_regression_models=150,

        prior_sha256_checks=HASH_CHECKS,

        original_numerical_sources=(
            counts["raw_csv"]
        ),

        approved_processed_sources=(
            counts["processed_csv"]
        ),

        core_replication_inputs=core_inputs,

        package_file=PACKAGE.name,

        package_sha256=sha256(PACKAGE),

        package_size_bytes=package_size,

        manifest_verified=True,

        zip_crc_verified=True,

        independent_replication_completed=False,

        ready_for_independent_replication=True,

        error_count=0
    )

    write_json(
        AUDIT_OUTPUT,
        report
    )

    print("\n" + "=" * 75)

    print("INDEPENDENT VALIDATION PACKAGE SUMMARY")

    print("=" * 75)

    print("Companies: 10/10")

    print("Analytical modules: 8/8")

    print("Module audits: 8/8")

    print("Module output files: 44/44")

    print("Consolidated source files: 72/72")

    print("Consolidated output files: 9/9")

    print("Main regression models: 150/150")

    print("-" * 75)

    print(
        f"Core replication inputs: "
        f"{core_inputs}/11"
    )

    print(
        f"Original numerical CSV sources: "
        f"{counts['raw_csv']}"
    )

    print(
        f"Approved processed CSV sources: "
        f"{counts['processed_csv']}"
    )

    print(
        f"Unique registered files: "
        f"{len(FILES)}"
    )

    print(
        f"Previous SHA-256 checks: "
        f"{HASH_CHECKS}"
    )

    print(
        f"Archived files verified: "
        f"{verified_files}/{len(FILES)}"
    )

    print("-" * 75)

    print("ZIP CRC verification: PASS")

    print("Manifest verification: PASS")

    print(
        f"Archive size: "
        f"{package_size / (1024 ** 2):.2f} MB"
    )

    print("Errors: 0")

    print(
        "Independent replication completed: NO"
    )

    print(
        "Ready for independent replication: YES"
    )

    print("Audit status: PASS")

    print("\nGenerated package:")

    print(PACKAGE)

    print("\nPackage SHA-256:")

    print(report["package_sha256"])

    print("=" * 75)

    return 0


if __name__ == "__main__":

    try:

        raise SystemExit(main())

    except Exception as error:

        if TEMP_PACKAGE.exists():

            TEMP_PACKAGE.unlink()

        RESULTS.mkdir(
            parents=True,
            exist_ok=True
        )

        write_json(
            AUDIT_OUTPUT,

            dict(
                created_utc=timestamp(),

                status="FAIL",

                error_count=1,

                error_type=type(error).__name__,

                error_message=str(error)
            )
        )

        print(
            f"\nPACKAGE CREATION FAILED: {error}",
            flush=True
        )

        raise
