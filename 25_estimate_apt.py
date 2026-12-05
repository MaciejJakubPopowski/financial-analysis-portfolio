
import math
import runpy

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels
import statsmodels.api as sm

from scipy import stats

from statsmodels.stats.diagnostic import (
    het_breuschpagan,
    acorr_ljungbox
)

from statsmodels.stats.stattools import (
    durbin_watson,
    jarque_bera
)

from statsmodels.stats.multitest import multipletests


# ============================================================
# CONFIGURATION
# VERSION 2.0 - QR-BASED CALENDAR HAC VERIFICATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

CUTOFF = "2026-10-31"

TOLERANCE = 1e-12
SIGNIFICANCE = 0.05

ANNUALIZATION = 12
HAC_LAGS = 3

TICKERS = sorted([
    "AAPL", "JPM", "XOM", "JNJ", "WMT",
    "AMZN", "CAT", "GOOGL", "NEE", "NEM"
])

MONTHS = pd.period_range(
    "2021-11",
    "2026-10",
    freq="M"
).astype(str).tolist()

EXCLUDED_MONTHS = [
    "2025-10",
    "2025-11",
    "2026-10"
]

MODEL_MONTHS = [
    month for month in MONTHS
    if month not in EXCLUDED_MONTHS
]

PRIMARY_FACTORS = [
    "inflation_log",
    "industrial_production_log",
    "term_spread_change",
    "credit_spread_change",
    "wti_log_change"
]

INNOVATION_FACTORS = [
    name + "_innovation"
    for name in PRIMARY_FACTORS
]

SPECIFICATIONS = {
    "APT_A": PRIMARY_FACTORS,
    "APT_B": INNOVATION_FACTORS,
    "APT_C": ["ff3_mkt_rf"] + PRIMARY_FACTORS
}

AVAILABILITY_FLAGS = {
    "APT_A": "apt_available",
    "APT_B": "apt_innovations_available",
    "APT_C": "apt_market_augmented_available"
}

BASELINE_SPECIFICATIONS = {
    "CAPM": ["ff3_mkt_rf"],

    "FF3": [
        "ff3_mkt_rf",
        "ff3_smb",
        "ff3_hml"
    ],

    "FF5": [
        "ff5_mkt_rf",
        "ff5_smb",
        "ff5_hml",
        "ff5_rmw",
        "ff5_cma"
    ]
}

FINAL_AUDIT = (
    RESULTS / "final_analytical_data_audit.json"
)

CAPM_AUDIT = RESULTS / "capm_audit.json"

FF_AUDIT = RESULTS / "fama_french_audit.json"

MACRO_AUDIT = (
    RESULTS / "macroeconomic_factors_audit.json"
)

APT_INPUT = (
    PROCESSED / "market_macro_monthly.csv"
)

FACTOR_INPUT = (
    PROCESSED / "market_factors_monthly.csv"
)

CAPM_RESULTS = RESULTS / "capm_results.csv"

FF_RESULTS = RESULTS / "fama_french_results.csv"

MODEL_OUTPUT = RESULTS / "apt_results.csv"

COEFFICIENT_OUTPUT = (
    RESULTS / "apt_coefficients.csv"
)

RESIDUAL_OUTPUT = RESULTS / "apt_residuals.csv"

VIF_OUTPUT = RESULTS / "apt_vif.csv"

BASELINE_OUTPUT = (
    RESULTS / "apt_common_sample_baselines.csv"
)

COMPARISON_OUTPUT = (
    RESULTS / "apt_model_comparison.csv"
)

NESTED_OUTPUT = (
    RESULTS / "apt_nested_hypothesis_tests.csv"
)

AUDIT_OUTPUT = RESULTS / "apt_audit.json"

WARNINGS = []

RAW_COVARIANCE_ERRORS = []
SCALED_COVARIANCE_ERRORS = []
STANDARDIZED_COVARIANCE_ERRORS = []


# ============================================================
# REUSE VERIFIED NUMERICAL UTILITIES
# ============================================================

previous = runpy.run_path(
    str(
        ROOT / "scripts/24_estimate_fama_french.py"
    )
)

require = previous["require"]
sha256 = previous["sha256"]
relative = previous["relative"]
read_json = previous["read_json"]
write_json = previous["write_json"]

verify_hash = previous["verify_hash"]
verify_numeric = previous["verify_numeric"]
save_verified_csv = previous["save_verified_csv"]

verify_regression = previous["verify_regression"]
calculate_vif = previous["calculate_vif"]

SOURCE_HASHES = previous["SOURCE_HASHES"]
NUMERICAL_ERRORS = previous["NUMERICAL_ERRORS"]


def warn(message):

    WARNINGS.append(message)

    print(
        f"WARNING: {message}",
        flush=True
    )


# ============================================================
# SCALE-AWARE NUMERICAL VERIFICATION
# ============================================================

def compare_scaled(first, second, label):

    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)

    require(
        a.shape == b.shape,
        f"{label}: shape mismatch"
    )

    require(
        np.isfinite(a).all()
        and np.isfinite(b).all(),
        f"{label}: nonfinite observations"
    )

    scale = np.maximum(
        1.0,
        np.maximum(
            np.abs(a),
            np.abs(b)
        )
    )

    error = float(
        np.max(
            np.abs(a - b) / scale
        )
    )

    require(
        error <= TOLERANCE,
        f"{label}: scaled numerical error {error:.6e}"
    )

    NUMERICAL_ERRORS.append(error)

    return error


# ============================================================
# VERIFY PREVIOUS AUDITS AND APPROVED INPUTS
# ============================================================

def verify_sources():

    final = read_json(FINAL_AUDIT)
    capm = read_json(CAPM_AUDIT)
    ff = read_json(FF_AUDIT)
    macro = read_json(MACRO_AUDIT)

    accepted = (
        "PASS",
        "PASS_WITH_WARNINGS",
        "PASS_WITH_LIMITATIONS"
    )

    for label, audit in [
        ("Final analytical audit", final),
        ("CAPM", capm),
        ("Fama-French", ff),
        ("Macroeconomic data", macro)
    ]:

        require(
            audit["status"] in accepted,
            f"{label}: previous audit failed"
        )

        require(
            audit["error_count"] == 0,
            f"{label}: previous errors"
        )

        require(
            audit["analysis_cutoff"] == CUTOFF,
            f"{label}: cutoff mismatch"
        )

        require(
            audit["max_absolute_numerical_error"]
            <= TOLERANCE,
            f"{label}: previous numerical error"
        )

    require(
        final["ready_for_model_estimation"] is True,
        "Analytical data not approved"
    )

    require(
        capm["parent_audit_sha256"]
        == sha256(FINAL_AUDIT),
        "CAPM parent audit mismatch"
    )

    require(
        ff["parent_audit_sha256"]
        == sha256(FINAL_AUDIT),
        "Fama-French parent audit mismatch"
    )

    require(
        ff["capm_audit_sha256"]
        == sha256(CAPM_AUDIT),
        "CAPM and Fama-French audit mismatch"
    )

    require(
        capm["total_models"] == 60
        and ff["total_models"] == 30,
        "Previous model count mismatch"
    )

    require(
        macro["apt_available_rows"] == 570
        and macro["apt_innovation_available_rows"] == 570
        and macro["apt_market_augmented_available_rows"] == 570,
        "APT readiness mismatch"
    )

    for path in [
        APT_INPUT,
        FACTOR_INPUT
    ]:

        verify_hash(
            path,
            final["verified_file_sha256"][
                relative(path)
            ]
        )

    require(
        SOURCE_HASHES[relative(APT_INPUT)]
        == macro["output_sha256"][relative(APT_INPUT)],
        "Macro output hash mismatch"
    )

    for path, audit in [
        (CAPM_RESULTS, capm),
        (FF_RESULTS, ff)
    ]:

        verify_hash(
            path,
            audit["output_sha256"][
                relative(path)
            ]
        )

    require(
        len(pd.read_csv(CAPM_RESULTS)) == 60,
        "CAPM result count mismatch"
    )

    require(
        len(pd.read_csv(FF_RESULTS)) == 30,
        "Fama-French result count mismatch"
    )

    print("Final analytical audit: PASS")
    print("CAPM audit: PASS")
    print("Fama-French audit: PASS")
    print("Macroeconomic audit: PASS")
    print("Verified source files: 4/4")


# ============================================================
# LOAD AND VALIDATE APT REGRESSION SAMPLE
# ============================================================

def load_apt_sample():

    frame = pd.read_csv(
        APT_INPUT,
        encoding="utf-8-sig"
    )

    factor_source = pd.read_csv(
        FACTOR_INPUT,
        encoding="utf-8-sig"
    )

    factor_columns = sorted(
        set(
            BASELINE_SPECIFICATIONS["FF3"]
            + BASELINE_SPECIFICATIONS["FF5"]
            + [
                "ff3_rf",
                "ff5_rf",
                "stock_return",
                "stock_excess_ff3",
                "stock_excess_ff5"
            ]
        )
    )

    required = [
        "ticker",
        "month",
        "session_date",
        "frequency",
        *factor_columns,
        *PRIMARY_FACTORS,
        *INNOVATION_FACTORS,
        *AVAILABILITY_FLAGS.values()
    ]

    require(
        set(required) <= set(frame.columns),
        "Missing APT source columns"
    )

    keys = ["ticker", "month"]

    for label, source in [
        ("APT", frame),
        ("Factor source", factor_source)
    ]:

        require(
            len(source) == 600,
            f"{label}: expected 600 observations"
        )

        require(
            not source.duplicated(keys).any(),
            f"{label}: duplicate keys"
        )

        require(
            set(source["ticker"]) == set(TICKERS),
            f"{label}: company set mismatch"
        )

    frame = frame.sort_values(
        keys
    ).reset_index(drop=True)

    factor_source = factor_source.sort_values(
        keys
    ).reset_index(drop=True)

    require(
        frame[keys].equals(factor_source[keys]),
        "APT and factor source keys differ"
    )

    for column in factor_columns:

        first = frame[column]
        second = factor_source[column]

        require(
            first.isna().equals(second.isna()),
            f"{column}: missing mask mismatch"
        )

        valid = first.notna()

        verify_numeric(
            first.loc[valid],
            second.loc[valid],
            f"{column}: source preservation"
        )

    require(
        frame["frequency"].eq("monthly").all(),
        "APT requires monthly observations"
    )

    dates = pd.to_datetime(
        frame["session_date"],
        format="%Y-%m-%d",
        errors="raise"
    )

    require(
        not dates.isna().any(),
        "Missing dates"
    )

    require(
        dates.max() <= pd.Timestamp(CUTOFF),
        "Analysis cutoff exceeded"
    )

    require(
        dates.dt.strftime("%Y-%m")
        .eq(frame["month"]).all(),
        "Month/date mismatch"
    )

    require(
        not frame.duplicated(
            ["ticker", "session_date"]
        ).any(),
        "Duplicate regression dates"
    )

    for ticker, group in frame.groupby("ticker"):

        require(
            group["month"].tolist() == MONTHS,
            f"{ticker}: full calendar mismatch"
        )

    common_mask = None

    for name, columns in SPECIFICATIONS.items():

        flag = AVAILABILITY_FLAGS[name]

        expected = frame[
            columns + [
                "ff3_rf",
                "stock_excess_ff3"
            ]
        ].notna().all(axis=1)

        actual = frame[flag].eq(1)

        require(
            frame[flag].isin([0, 1]).all(),
            f"{name}: invalid flags"
        )

        require(
            expected.equals(actual),
            f"{name}: invalid sample flag"
        )

        require(
            int(actual.sum()) == 570,
            f"{name}: expected 570 observations"
        )

        if common_mask is None:

            common_mask = actual

        else:

            require(
                common_mask.equals(actual),
                "APT samples differ"
            )

    sample = frame.loc[
        common_mask
    ].copy().reset_index(drop=True)

    require(
        np.isfinite(
            sample[
                factor_columns
                + PRIMARY_FACTORS
                + INNOVATION_FACTORS
            ].to_numpy(dtype=float)
        ).all(),
        "Invalid regression values"
    )

    verify_numeric(
        sample["ff3_rf"],
        sample["ff5_rf"],
        "Common FF3 and FF5 RF"
    )

    verify_numeric(
        sample["stock_excess_ff3"],
        sample["stock_excess_ff5"],
        "Common dependent variable"
    )

    verify_numeric(
        sample["stock_excess_ff3"],
        sample["stock_return"] - sample["ff3_rf"],
        "Excess-return reconstruction"
    )

    common_factors = sorted(
        set(
            PRIMARY_FACTORS
            + INNOVATION_FACTORS
            + BASELINE_SPECIFICATIONS["FF3"]
            + BASELINE_SPECIFICATIONS["FF5"]
            + ["ff3_rf", "ff5_rf"]
        )
    )

    reference = None

    for ticker, group in sample.groupby("ticker"):

        require(
            group["month"].tolist() == MODEL_MONTHS,
            f"{ticker}: common sample mismatch"
        )

        require(
            len(group) == 57,
            f"{ticker}: incorrect sample size"
        )

        if reference is None:

            reference = group.copy()

        else:

            for column in common_factors:

                verify_numeric(
                    group[column],
                    reference[column],
                    f"{ticker}: common factor {column}"
                )

    print("Full monthly dataset: 600/600")
    print("Common regression sample: 570/570")
    print("Observations per company: 57")
    print(f"Excluded months: {EXCLUDED_MONTHS}")

    return sample


# ============================================================
# STANDARDIZED REGRESSION DESIGN
# ============================================================

def standardized_design(x):

    means = x.mean(axis=0)

    std = x.std(
        axis=0,
        ddof=1
    )

    require(
        (std > 0).all(),
        "Constant explanatory variable"
    )

    standardized = (
        x - means
    ) / std

    design = np.column_stack([
        np.ones(len(x)),
        standardized
    ])

    k = design.shape[1]

    transform = np.eye(k)

    transform[0, 1:] = (
        -means / std
    )

    transform[1:, 1:] = np.diag(
        1.0 / std
    )

    require(
        np.linalg.matrix_rank(design) == k,
        "Rank-deficient regression design"
    )

    raw_design = np.column_stack([
        np.ones(len(x)),
        x
    ])

    verify_numeric(
        raw_design @ transform,
        design,
        "Standardized design reconstruction"
    )

    return design, transform


# ============================================================
# QR-BASED REGRESSION INFLUENCE MATRIX
#
# Avoids direct inversion of X'X.
# X = QR
# Influence = R^-1 Q' * residuals
# ============================================================

def qr_influence(design, residuals):

    q, r = np.linalg.qr(
        design,
        mode="reduced"
    )

    k = design.shape[1]

    require(
        np.linalg.matrix_rank(r) == k,
        "Singular QR regression design"
    )

    influence = (
        np.linalg.solve(r, q.T)
        * residuals[None, :]
    )

    require(
        np.isfinite(influence).all(),
        "Invalid regression influence matrix"
    )

    return influence


# ============================================================
# CALENDAR-AWARE HAC
# VERSION 2.0
#
# Method 1: calendar grid and lagged cross-products.
# Method 2: direct pairwise Bartlett weights.
# Both use QR-based regression influence.
# ============================================================

def calendar_hac(
    design,
    residuals,
    months,
    label
):

    n, k = design.shape

    position = np.asarray([
        MONTHS.index(month)
        for month in months
    ], dtype=int)

    require(
        len(np.unique(position)) == n,
        f"{label}: duplicate time positions"
    )

    require(
        np.all(np.diff(position) > 0),
        f"{label}: unordered time positions"
    )

    influence = qr_influence(
        design,
        residuals
    )

    grid = np.zeros(
        (len(MONTHS), k),
        dtype=float
    )

    grid[position] = influence.T

    covariance = grid.T @ grid

    for lag in range(1, HAC_LAGS + 1):

        weight = (
            1.0
            - lag / (HAC_LAGS + 1.0)
        )

        cross = (
            grid[lag:].T
            @ grid[:-lag]
        )

        covariance += weight * (
            cross + cross.T
        )

    covariance *= n / (n - k)

    # Independent calendar-distance formulation.

    distance = np.abs(
        position[:, None]
        - position[None, :]
    )

    weights = np.maximum(
        0.0,
        1.0
        - distance / (HAC_LAGS + 1.0)
    )

    independent_covariance = (
        influence
        @ weights
        @ influence.T
        * n / (n - k)
    )

    verify_numeric(
        covariance,
        independent_covariance,
        f"{label}: standardized calendar HAC"
    )

    verify_numeric(
        covariance,
        covariance.T,
        f"{label}: standardized HAC symmetry"
    )

    covariance = (
        covariance + covariance.T
    ) / 2.0

    require(
        np.linalg.eigvalsh(covariance).min()
        >= -TOLERANCE,
        f"{label}: covariance is not PSD"
    )

    require(
        (np.diag(covariance) > 0).all(),
        f"{label}: invalid HAC variances"
    )

    return covariance, weights


# ============================================================
# VERIFY ORIGINAL-UNIT HAC COVARIANCE
# VERSION 2.0
#
# Raw absolute differences are recorded separately.
# Scale-aware and standardized errors must both
# satisfy the unchanged 1e-12 tolerance.
# ============================================================

def verify_original_covariance(
    raw_design,
    residuals,
    weights,
    transform,
    standardized_covariance,
    original_covariance,
    label
):

    n, k = raw_design.shape

    raw_influence = qr_influence(
        raw_design,
        residuals
    )

    independent_original = (
        raw_influence
        @ weights
        @ raw_influence.T
        * n / (n - k)
    )

    raw_error = float(
        np.max(
            np.abs(
                original_covariance
                - independent_original
            )
        )
    )

    RAW_COVARIANCE_ERRORS.append(raw_error)

    scaled_error = compare_scaled(
        original_covariance,
        independent_original,
        f"{label}: original-unit HAC covariance"
    )

    SCALED_COVARIANCE_ERRORS.append(
        scaled_error
    )

    compare_scaled(
        independent_original,
        independent_original.T,
        f"{label}: original-unit HAC symmetry"
    )

    inverse_transform = np.linalg.solve(
        transform,
        np.eye(k)
    )

    reconstructed_standardized = (
        inverse_transform
        @ independent_original
        @ inverse_transform.T
    )

    standardized_error = verify_numeric(
        standardized_covariance,
        reconstructed_standardized,
        f"{label}: standardized HAC back-transform"
    )

    STANDARDIZED_COVARIANCE_ERRORS.append(
        standardized_error
    )

    require(
        (np.diag(original_covariance) > 0).all(),
        f"{label}: invalid original-unit variances"
    )

    return dict(
        raw_absolute_error=raw_error,
        scaled_error=scaled_error,
        standardized_error=standardized_error
    )


# ============================================================
# COEFFICIENT INFERENCE
# ============================================================

def coefficient_inference(
    parameters,
    covariance,
    df
):

    standard_errors = np.sqrt(
        np.diag(covariance)
    )

    require(
        np.isfinite(standard_errors).all()
        and (standard_errors > 0).all(),
        "Invalid coefficient standard errors"
    )

    t_values = (
        parameters / standard_errors
    )

    p_values = (
        2.0 * stats.t.sf(
            np.abs(t_values),
            df=df
        )
    )

    critical = stats.t.ppf(
        1.0 - SIGNIFICANCE / 2.0,
        df=df
    )

    confidence = np.column_stack([
        parameters - critical * standard_errors,
        parameters + critical * standard_errors
    ])

    return dict(
        se=standard_errors,
        t=t_values,
        p=p_values,
        ci=confidence
    )


# ============================================================
# JOINT WALD F TEST
# ============================================================

def joint_test(
    parameters,
    covariance,
    indices,
    df,
    label
):

    indices = np.asarray(
        indices,
        dtype=int
    )

    restricted = parameters[indices]

    cov = covariance[
        np.ix_(indices, indices)
    ]

    cov = (cov + cov.T) / 2.0

    q = len(indices)

    require(
        np.linalg.matrix_rank(cov) == q,
        f"{label}: singular restriction covariance"
    )

    f_stat = float(
        restricted
        @ np.linalg.solve(
            cov,
            restricted
        )
        / q
    )

    chol = np.linalg.cholesky(cov)

    whitened = np.linalg.solve(
        chol,
        restricted
    )

    independent_f = float(
        whitened @ whitened / q
    )

    compare_scaled(
        [f_stat],
        [independent_f],
        f"{label}: independent Wald test"
    )

    p_value = float(
        stats.f.sf(
            f_stat,
            q,
            df
        )
    )

    require(
        f_stat >= 0
        and 0 <= p_value <= 1,
        f"{label}: invalid Wald test"
    )

    return f_stat, p_value


# ============================================================
# ESTIMATE SINGLE APT MODEL
# ============================================================

def estimate_apt(
    group,
    specification,
    factors
):

    ticker = group["ticker"].iloc[0]

    model_id = (
        f"monthly_{ticker}_{specification}"
    )

    x = group[factors].to_numpy(dtype=float)

    y = group[
        "stock_excess_ff3"
    ].to_numpy(dtype=float)

    rf = group[
        "ff3_rf"
    ].to_numpy(dtype=float)

    stock = group[
        "stock_return"
    ].to_numpy(dtype=float)

    n = len(y)

    design, transform = (
        standardized_design(x)
    )

    k = design.shape[1]

    df = n - k

    require(
        n == 57 and df > 0,
        f"{model_id}: invalid sample"
    )

    model = sm.OLS(
        y,
        design,
        missing="raise"
    ).fit()

    robust = model.get_robustcov_results(
        cov_type="HAC",
        maxlags=HAC_LAGS,
        use_correction=True,
        use_t=True
    )

    residuals = verify_regression(
        design,
        y,
        model,
        robust,
        HAC_LAGS,
        model_id
    )

    # Primary calendar-aware HAC.

    calendar_cov, weights = calendar_hac(
        design,
        residuals,
        group["month"].tolist(),
        model_id
    )

    # Recover original economic units.

    parameters = (
        transform
        @ np.asarray(model.params)
    )

    classical_cov = (
        transform
        @ model.cov_params()
        @ transform.T
    )

    compressed_cov = (
        transform
        @ robust.cov_params()
        @ transform.T
    )

    original_calendar_cov = (
        transform
        @ calendar_cov
        @ transform.T
    )

    raw_design = np.column_stack([
        np.ones(n),
        x
    ])

    independent_parameters = np.linalg.lstsq(
        raw_design,
        y,
        rcond=None
    )[0]

    compare_scaled(
        parameters,
        independent_parameters,
        model_id + ": original coefficients"
    )

    verify_numeric(
        raw_design @ parameters,
        model.fittedvalues,
        model_id + ": transformed predictions"
    )

    covariance_diagnostics = (
        verify_original_covariance(
            raw_design,
            residuals,
            weights,
            transform,
            calendar_cov,
            original_calendar_cov,
            model_id
        )
    )

    classical = coefficient_inference(
        parameters,
        classical_cov,
        df
    )

    primary = coefficient_inference(
        parameters,
        original_calendar_cov,
        df
    )

    sensitivity = coefficient_inference(
        parameters,
        compressed_cov,
        df
    )

    # Slope t-statistics must be invariant
    # to positive rescaling of regressors.

    standardized_inference = (
        coefficient_inference(
            np.asarray(model.params),
            calendar_cov,
            df
        )
    )

    compare_scaled(
        primary["t"][1:],
        standardized_inference["t"][1:],
        model_id + ": slope inference invariance"
    )

    verify_numeric(
        primary["p"][1:],
        standardized_inference["p"][1:],
        model_id + ": slope p-value invariance"
    )

    joint_f, joint_p = joint_test(
        np.asarray(model.params),
        calendar_cov,
        list(range(1, k)),
        df,
        model_id + ": all factors"
    )

    _, joint_p_sensitivity = joint_test(
        np.asarray(model.params),
        robust.cov_params(),
        list(range(1, k)),
        df,
        model_id + ": standard HAC"
    )

    vif_records, max_vif, condition = (
        calculate_vif(
            x,
            factors,
            model_id
        )
    )

    # --------------------------------------------------------
    # Residual diagnostics
    # --------------------------------------------------------

    bp_lm, bp_p, _, _ = (
        het_breuschpagan(
            residuals,
            design
        )
    )

    lb = acorr_ljungbox(
        residuals,
        lags=[HAC_LAGS],
        return_df=True
    )

    lb_stat = float(
        lb["lb_stat"].iloc[-1]
    )

    lb_p = float(
        lb["lb_pvalue"].iloc[-1]
    )

    jb, jb_p, skew, kurtosis = (
        jarque_bera(residuals)
    )

    dw = float(
        durbin_watson(residuals)
    )

    # --------------------------------------------------------
    # Explained and unexplained variance
    # --------------------------------------------------------

    factor_cov = np.cov(
        x,
        rowvar=False,
        ddof=1
    )

    betas = parameters[1:]

    explained_variance = float(
        betas @ factor_cov @ betas
    )

    residual_variance = float(
        np.var(residuals, ddof=1)
    )

    total_variance = float(
        np.var(y, ddof=1)
    )

    require(
        total_variance > 0,
        "Zero dependent-variable variance"
    )

    verify_numeric(
        [total_variance],
        [
            explained_variance
            + residual_variance
        ],
        model_id + ": variance decomposition"
    )

    verify_numeric(
        [explained_variance / total_variance],
        [model.rsquared],
        model_id + ": explained variance share"
    )

    # --------------------------------------------------------
    # Alpha and historical implied returns
    # --------------------------------------------------------

    implied_return = float(
        rf.mean()
        + betas @ x.mean(axis=0)
    )

    observed_return = float(
        stock.mean()
    )

    verify_numeric(
        [observed_return - implied_return],
        [parameters[0]],
        model_id + ": alpha reconstruction"
    )

    # --------------------------------------------------------
    # Model-level results
    # --------------------------------------------------------

    result = dict(
        model_id=model_id,
        ticker=ticker,
        frequency="monthly",
        specification=specification,
        observations=n,
        parameters=k,
        residual_degrees_of_freedom=df,

        first_date=group["session_date"].iloc[0],
        last_date=group["session_date"].iloc[-1],

        hac_lags=HAC_LAGS,

        alpha=float(parameters[0]),

        annualized_alpha_arithmetic=float(
            parameters[0] * ANNUALIZATION
        ),

        alpha_hac_se=float(primary["se"][0]),
        alpha_hac_p=float(primary["p"][0]),

        alpha_standard_hac_p=float(
            sensitivity["p"][0]
        ),

        alpha_significant=int(
            primary["p"][0] < SIGNIFICANCE
        ),

        r_squared=float(model.rsquared),

        adjusted_r_squared=float(
            model.rsquared_adj
        ),

        aic=float(model.aic),
        bic=float(model.bic),

        log_likelihood=float(model.llf),

        rmse=float(
            np.sqrt(
                np.mean(residuals ** 2)
            )
        ),

        residual_standard_error=float(
            math.sqrt(model.mse_resid)
        ),

        joint_hac_f=joint_f,
        joint_hac_p=joint_p,

        joint_standard_hac_p=(
            joint_p_sensitivity
        ),

        max_vif=max_vif,

        standardized_condition_number=condition,

        total_excess_variance=total_variance,
        explained_variance=explained_variance,
        residual_variance=residual_variance,

        explained_risk_share=(
            explained_variance / total_variance
        ),

        unexplained_risk_share=(
            residual_variance / total_variance
        ),

        observed_mean_return=observed_return,

        model_implied_mean_return=implied_return,

        mean_risk_free_return=float(rf.mean()),

        breusch_pagan_lm=float(bp_lm),
        breusch_pagan_p=float(bp_p),

        ljung_box_compressed_stat=lb_stat,
        ljung_box_compressed_p=lb_p,

        durbin_watson_compressed=dw,

        jarque_bera_stat=float(jb),
        jarque_bera_p=float(jb_p),

        residual_skewness=float(skew),
        residual_kurtosis=float(kurtosis),

        heteroskedasticity_detected=int(
            bp_p < SIGNIFICANCE
        ),

        autocorrelation_detected=int(
            lb_p < SIGNIFICANCE
        ),

        normality_rejected=int(
            jb_p < SIGNIFICANCE
        ),

        original_hac_raw_absolute_error=(
            covariance_diagnostics[
                "raw_absolute_error"
            ]
        ),

        original_hac_scaled_error=(
            covariance_diagnostics[
                "scaled_error"
            ]
        ),

        original_hac_standardized_error=(
            covariance_diagnostics[
                "standardized_error"
            ]
        )
    )

    # --------------------------------------------------------
    # Coefficient-level results
    # --------------------------------------------------------

    coefficients = []

    for index, name in enumerate(
        ["alpha"] + factors
    ):

        coefficients.append(
            dict(
                model_id=model_id,
                ticker=ticker,
                frequency="monthly",
                specification=specification,
                parameter=name,

                estimate=float(
                    parameters[index]
                ),

                standardized_design_estimate=float(
                    model.params[index]
                ),

                classical_se=float(
                    classical["se"][index]
                ),

                classical_t=float(
                    classical["t"][index]
                ),

                classical_p=float(
                    classical["p"][index]
                ),

                hac_se=float(
                    primary["se"][index]
                ),

                hac_t=float(
                    primary["t"][index]
                ),

                hac_p=float(
                    primary["p"][index]
                ),

                hac_ci_low=float(
                    primary["ci"][index, 0]
                ),

                hac_ci_high=float(
                    primary["ci"][index, 1]
                ),

                standard_hac_se=float(
                    sensitivity["se"][index]
                ),

                standard_hac_p=float(
                    sensitivity["p"][index]
                ),

                significant=int(
                    primary["p"][index]
                    < SIGNIFICANCE
                ),

                standard_hac_significant=int(
                    sensitivity["p"][index]
                    < SIGNIFICANCE
                ),

                hac_significance_changed=int(
                    (
                        primary["p"][index]
                        < SIGNIFICANCE
                    )
                    !=
                    (
                        sensitivity["p"][index]
                        < SIGNIFICANCE
                    )
                )
            )
        )

    # --------------------------------------------------------
    # Observation-level results
    # --------------------------------------------------------

    residual_frame = pd.DataFrame(
        dict(
            model_id=model_id,
            ticker=ticker,
            frequency="monthly",
            specification=specification,

            month=group["month"].to_numpy(),

            session_date=group[
                "session_date"
            ].to_numpy(),

            stock_return=stock,
            risk_free_return=rf,
            observed_stock_excess=y,

            fitted_stock_excess=np.asarray(
                model.fittedvalues
            ),

            fitted_stock_return=(
                np.asarray(model.fittedvalues)
                + rf
            ),

            residual=np.asarray(
                model.resid
            )
        )
    )

    verify_numeric(
        residual_frame["fitted_stock_excess"]
        + residual_frame["residual"],
        y,
        model_id + ": residual reconstruction"
    )

    # --------------------------------------------------------
    # Nested hypotheses for APT C
    # --------------------------------------------------------

    nested_tests = None

    if specification == "APT_C":

        market_f, market_p = joint_test(
            np.asarray(model.params),
            calendar_cov,
            [1],
            df,
            model_id + ": market contribution"
        )

        macro_f, macro_p = joint_test(
            np.asarray(model.params),
            calendar_cov,
            list(range(2, k)),
            df,
            model_id + ": macro contribution"
        )

        nested_tests = dict(
            market_added_hac_f=market_f,
            market_added_hac_p=market_p,
            macro_added_hac_f=macro_f,
            macro_added_hac_p=macro_p
        )

    print(
        f"  {ticker:5s} | "
        f"{specification} | "
        f"R2={model.rsquared:.4f} | "
        f"Adj.R2={model.rsquared_adj:.4f} | PASS"
    )

    print(
        "    QR HAC verification: "
        f"scaled={covariance_diagnostics['scaled_error']:.3e} | "
        f"standardized="
        f"{covariance_diagnostics['standardized_error']:.3e}"
    )

    return (
        result,
        coefficients,
        residual_frame,
        vif_records,
        nested_tests
    )


# ============================================================
# REFIT BASELINE MODELS ON COMMON 57-MONTH SAMPLE
# ============================================================

def estimate_baseline(
    group,
    specification,
    factors
):

    ticker = group["ticker"].iloc[0]

    x = group[factors].to_numpy(dtype=float)

    y = group[
        "stock_excess_ff3"
    ].to_numpy(dtype=float)

    design, transform = (
        standardized_design(x)
    )

    model = sm.OLS(
        y,
        design,
        missing="raise"
    ).fit()

    independent = np.linalg.lstsq(
        design,
        y,
        rcond=None
    )[0]

    verify_numeric(
        model.params,
        independent,
        f"{ticker}/{specification}: baseline OLS"
    )

    verify_numeric(
        model.fittedvalues,
        design @ independent,
        f"{ticker}/{specification}: fitted values"
    )

    require(
        int(model.nobs) == 57,
        "Invalid common-sample baseline"
    )

    return dict(
        model_id=(
            f"monthly_{ticker}_{specification}_57"
        ),

        ticker=ticker,
        specification=specification,
        frequency="monthly",

        observations=int(model.nobs),
        parameters=design.shape[1],

        first_date=group["session_date"].iloc[0],
        last_date=group["session_date"].iloc[-1],

        r_squared=float(model.rsquared),

        adjusted_r_squared=float(
            model.rsquared_adj
        ),

        aic=float(model.aic),
        bic=float(model.bic),

        rmse=float(
            np.sqrt(
                np.mean(model.resid ** 2)
            )
        ),

        common_sample_only=1
    )


# ============================================================
# MULTIPLE TESTING CORRECTION
# ============================================================

def apply_fdr(models, coefficients):

    coefficients = coefficients.copy()

    coefficients["hac_p_fdr_bh"] = np.nan

    coefficients["significant_fdr_bh"] = 0

    families = 0

    for key, group in coefficients.groupby(
        ["specification", "parameter"]
    ):

        require(
            len(group) == 10,
            "Incorrect FDR hypothesis family"
        )

        reject, adjusted, _, _ = (
            multipletests(
                group["hac_p"].to_numpy(dtype=float),
                alpha=SIGNIFICANCE,
                method="fdr_bh"
            )
        )

        coefficients.loc[
            group.index,
            "hac_p_fdr_bh"
        ] = adjusted

        coefficients.loc[
            group.index,
            "significant_fdr_bh"
        ] = reject.astype(int)

        families += 1

    require(
        families == 19,
        "Expected 19 FDR families"
    )

    alpha = coefficients.loc[
        coefficients["parameter"] == "alpha",
        [
            "model_id",
            "hac_p_fdr_bh",
            "significant_fdr_bh"
        ]
    ].rename(
        columns=dict(
            hac_p_fdr_bh="alpha_hac_p_fdr_bh",
            significant_fdr_bh=(
                "alpha_significant_fdr_bh"
            )
        )
    )

    models = models.merge(
        alpha,
        on="model_id",
        validate="one_to_one"
    )

    return models, coefficients, families


# ============================================================
# COMPARE MODELS ON COMMON SAMPLES
# ============================================================

def build_comparisons(models, baselines):

    records = []

    baseline_lookup = baselines.set_index(
        ["ticker", "specification"]
    )

    model_lookup = models.set_index(
        ["ticker", "specification"]
    )

    def compare(
        current,
        baseline,
        baseline_name,
        nested
    ):

        require(
            current["observations"]
            == baseline["observations"]
            == 57,
            "Comparison sample mismatch"
        )

        require(
            current["first_date"]
            == baseline["first_date"]
            and current["last_date"]
            == baseline["last_date"],
            "Comparison date mismatch"
        )

        return dict(
            ticker=current["ticker"],
            frequency="monthly",

            new_model=current["specification"],
            baseline_model=baseline_name,

            observations=57,

            nested_comparison=int(nested),

            r_squared_difference=float(
                current["r_squared"]
                - baseline["r_squared"]
            ),

            adjusted_r_squared_difference=float(
                current["adjusted_r_squared"]
                - baseline["adjusted_r_squared"]
            ),

            aic_difference=float(
                current["aic"] - baseline["aic"]
            ),

            bic_difference=float(
                current["bic"] - baseline["bic"]
            ),

            rmse_difference=float(
                current["rmse"] - baseline["rmse"]
            ),

            preferred_by_adjusted_r2=int(
                current["adjusted_r_squared"]
                > baseline["adjusted_r_squared"]
            ),

            preferred_by_aic=int(
                current["aic"] < baseline["aic"]
            ),

            preferred_by_bic=int(
                current["bic"] < baseline["bic"]
            )
        )

    for current in models.to_dict("records"):

        ticker = current["ticker"]

        specification = current["specification"]

        for baseline_name in BASELINE_SPECIFICATIONS:

            baseline = baseline_lookup.loc[
                ticker,
                baseline_name
            ]

            nested = (
                specification == "APT_C"
                and baseline_name == "CAPM"
            )

            comparison = compare(
                current,
                baseline,
                baseline_name,
                nested
            )

            if nested:

                require(
                    comparison["r_squared_difference"]
                    >= -TOLERANCE,
                    "Nested APT/CAPM R2 decreased"
                )

            records.append(comparison)

        if specification in (
            "APT_B",
            "APT_C"
        ):

            baseline = model_lookup.loc[
                ticker,
                "APT_A"
            ]

            comparison = compare(
                current,
                baseline,
                "APT_A",
                specification == "APT_C"
            )

            if specification == "APT_C":

                require(
                    comparison["r_squared_difference"]
                    >= -TOLERANCE,
                    "Nested APT R2 decreased"
                )

            records.append(comparison)

    comparisons = pd.DataFrame(records)

    require(
        len(comparisons) == 110,
        "Expected 110 comparisons"
    )

    return comparisons


# ============================================================
# FINAL STRUCTURAL VALIDATION
# ============================================================

def validate_outputs(
    models,
    coefficients,
    residuals,
    vif,
    baselines,
    comparisons,
    nested
):

    specifications = [
        (
            models,
            30,
            ["model_id"]
        ),
        (
            coefficients,
            190,
            ["model_id", "parameter"]
        ),
        (
            residuals,
            1710,
            ["model_id", "month"]
        ),
        (
            vif,
            160,
            ["model_id", "factor"]
        ),
        (
            baselines,
            30,
            ["model_id"]
        ),
        (
            comparisons,
            110,
            [
                "ticker",
                "new_model",
                "baseline_model"
            ]
        ),
        (
            nested,
            10,
            ["ticker"]
        )
    ]

    for frame, expected, keys in specifications:

        require(
            len(frame) == expected,
            f"Output count mismatch: {keys}"
        )

        require(
            not frame.duplicated(keys).any(),
            f"Duplicate output keys: {keys}"
        )

        require(
            not frame.isna().any().any(),
            f"Missing output values: {keys}"
        )

        numeric = frame.select_dtypes(
            include=np.number
        ).to_numpy(dtype=float)

        require(
            np.isfinite(numeric).all(),
            f"Nonfinite output: {keys}"
        )

    for specification in SPECIFICATIONS:

        group = models.loc[
            models["specification"].eq(
                specification
            )
        ]

        require(
            len(group) == 10,
            "Incorrect specification coverage"
        )

        require(
            set(group["ticker"]) == set(TICKERS),
            "Missing companies"
        )

        require(
            group["observations"].eq(57).all(),
            "Invalid APT sample size"
        )

    for model_id, group in residuals.groupby(
        "model_id"
    ):

        require(
            group["month"].tolist()
            == MODEL_MONTHS,
            f"{model_id}: calendar mismatch"
        )

    for frame in [
        models,
        coefficients,
        nested
    ]:

        p_columns = [
            column for column in frame.columns
            if column.endswith("_p")
            or column.endswith("_p_fdr_bh")
        ]

        for column in p_columns:

            require(
                frame[column].between(0, 1).all(),
                f"Invalid probability: {column}"
            )

    require(
        (
            coefficients["hac_p_fdr_bh"]
            >= coefficients["hac_p"] - TOLERANCE
        ).all(),
        "Invalid FDR adjustment"
    )

    verify_numeric(
        models["explained_risk_share"]
        + models["unexplained_risk_share"],
        np.ones(len(models)),
        "APT risk variance identity"
    )

    require(
        models["r_squared"].between(
            -TOLERANCE,
            1.0 + TOLERANCE
        ).all(),
        "Invalid R-squared"
    )

    require(
        (vif["vif"] >= 1.0 - TOLERANCE).all(),
        "Invalid VIF values"
    )

    require(
        len(RAW_COVARIANCE_ERRORS)
        == len(SCALED_COVARIANCE_ERRORS)
        == len(STANDARDIZED_COVARIANCE_ERRORS)
        == 30,
        "Incomplete original-unit covariance checks"
    )

    require(
        max(SCALED_COVARIANCE_ERRORS)
        <= TOLERANCE,
        "Original-unit scaled tolerance exceeded"
    )

    require(
        max(STANDARDIZED_COVARIANCE_ERRORS)
        <= TOLERANCE,
        "Standardized HAC tolerance exceeded"
    )

    print("Final APT output structure: PASS")


# ============================================================
# METHODOLOGICAL LIMITATIONS
# ============================================================

def collect_warnings():

    messages = [
        "APT uses 57 complete monthly observations per company.",

        "October and November 2025 are excluded because CPI changes are missing.",

        "October 2026 is excluded because the risk-free return is unavailable.",

        "FRED observations may contain historical revisions.",

        "Contemporaneous macroeconomic changes are explanatory factors, not real-time forecasts.",

        "Macroeconomic innovations use historical expectation proxies rather than actual surprises.",

        "Primary HAC uses actual monthly spacing with zero contributions from missing scores.",

        "Standard HAC and residual autocorrelation diagnostics use compressed observation spacing.",

        "HAC inference is approximate in small samples.",

        "CAPM, FF3 and FF5 are refitted on the common 57-month sample.",

        "APT A and B are non-nested specifications.",

        "Joint Wald tests retain unadjusted p-values.",

        "FDR adjustment is applied within specification-specific coefficient families.",

        "The models estimate time-series exposures, not cross-sectional APT risk prices.",

        "In-sample model fit does not establish predictive superiority."
    ]

    for message in messages:

        warn(message)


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

    print("ARBITRAGE PRICING THEORY - APT")

    print("VERSION 2.0 - QR-BASED HAC VERIFICATION")

    print("=" * 75, flush=True)

    # --------------------------------------------------------
    # 01. Verify sources
    # --------------------------------------------------------

    print("\n01 | VERIFY SOURCE AUDITS")

    verify_sources()

    # --------------------------------------------------------
    # 02. Load common sample
    # --------------------------------------------------------

    print("\n02 | LOAD COMMON APT SAMPLE")

    sample = load_apt_sample()

    # --------------------------------------------------------
    # 03. Estimate all models
    # --------------------------------------------------------

    print("\n03 | ESTIMATE APT MODELS")

    all_models = []
    all_coefficients = []
    all_residuals = []
    all_vif = []
    all_baselines = []
    all_nested_tests = []

    for ticker, group in sample.groupby("ticker"):

        group = group.sort_values(
            "month"
        ).reset_index(drop=True)

        for specification, factors in (
            SPECIFICATIONS.items()
        ):

            (
                model,
                coefficients,
                residuals,
                vif,
                nested
            ) = estimate_apt(
                group,
                specification,
                factors
            )

            all_models.append(model)

            all_coefficients.extend(
                coefficients
            )

            all_residuals.append(
                residuals
            )

            all_vif.extend(vif)

            if nested is not None:

                all_nested_tests.append(
                    dict(
                        ticker=ticker,
                        model_id=model["model_id"],
                        **nested
                    )
                )

        for specification, factors in (
            BASELINE_SPECIFICATIONS.items()
        ):

            all_baselines.append(
                estimate_baseline(
                    group,
                    specification,
                    factors
                )
            )

    models = pd.DataFrame(all_models)

    coefficients = pd.DataFrame(
        all_coefficients
    )

    residuals = pd.concat(
        all_residuals,
        ignore_index=True
    )

    vif = pd.DataFrame(all_vif)

    baselines = pd.DataFrame(all_baselines)

    nested = pd.DataFrame(all_nested_tests)

    # --------------------------------------------------------
    # 04. Multiple testing
    # --------------------------------------------------------

    print("\n04 | MULTIPLE TESTING CORRECTION")

    models, coefficients, families = apply_fdr(
        models,
        coefficients
    )

    print(
        f"Coefficient test families: {families}/19"
    )

    # --------------------------------------------------------
    # 05. Model comparison and validation
    # --------------------------------------------------------

    print("\n05 | COMPARE MODELS ON COMMON SAMPLE")

    comparisons = build_comparisons(
        models,
        baselines
    )

    validate_outputs(
        models,
        coefficients,
        residuals,
        vif,
        baselines,
        comparisons,
        nested
    )

    collect_warnings()

    # --------------------------------------------------------
    # 06. Save and verify outputs
    # --------------------------------------------------------

    print("\n06 | SAVE AND VERIFY RESULTS")

    datasets = [
        (MODEL_OUTPUT, models),
        (COEFFICIENT_OUTPUT, coefficients),
        (RESIDUAL_OUTPUT, residuals),
        (VIF_OUTPUT, vif),
        (BASELINE_OUTPUT, baselines),
        (COMPARISON_OUTPUT, comparisons),
        (NESTED_OUTPUT, nested)
    ]

    saved_errors = []

    for path, frame in datasets:

        saved_errors.append(
            save_verified_csv(frame, path)
        )

    maximum_error = max(
        NUMERICAL_ERRORS,
        default=0.0
    )

    require(
        maximum_error <= TOLERANCE,
        "Final numerical tolerance exceeded"
    )

    require(
        len(SOURCE_HASHES) == 4,
        "Verified source count mismatch"
    )

    # --------------------------------------------------------
    # 07. Statistical summary
    # --------------------------------------------------------

    summary = dict(
        significant_alphas=int(
            models["alpha_significant"].sum()
        ),

        significant_alphas_fdr=int(
            models["alpha_significant_fdr_bh"].sum()
        ),

        significant_coefficients=int(
            coefficients["significant"].sum()
        ),

        significant_coefficients_fdr=int(
            coefficients["significant_fdr_bh"].sum()
        ),

        significant_joint_factor_models=int(
            (
                models["joint_hac_p"]
                < SIGNIFICANCE
            ).sum()
        ),

        significant_market_additions=int(
            (
                nested["market_added_hac_p"]
                < SIGNIFICANCE
            ).sum()
        ),

        significant_macro_additions=int(
            (
                nested["macro_added_hac_p"]
                < SIGNIFICANCE
            ).sum()
        ),

        hac_significance_changes=int(
            coefficients["hac_significance_changed"].sum()
        ),

        models_with_vif_above_5=int(
            (models["max_vif"] > 5).sum()
        ),

        models_with_vif_above_10=int(
            (models["max_vif"] > 10).sum()
        ),

        heteroskedasticity_models=int(
            models["heteroskedasticity_detected"].sum()
        ),

        autocorrelation_models=int(
            models["autocorrelation_detected"].sum()
        ),

        normality_rejected_models=int(
            models["normality_rejected"].sum()
        )
    )

    comparison_summary = []

    for (
        new_model,
        baseline
    ), group in comparisons.groupby(
        ["new_model", "baseline_model"]
    ):

        comparison_summary.append(
            dict(
                new_model=new_model,
                baseline_model=baseline,
                companies=len(group),

                improved_adjusted_r2=int(
                    group["preferred_by_adjusted_r2"].sum()
                ),

                improved_aic=int(
                    group["preferred_by_aic"].sum()
                ),

                improved_bic=int(
                    group["preferred_by_bic"].sum()
                ),

                mean_adjusted_r2_difference=float(
                    group[
                        "adjusted_r_squared_difference"
                    ].mean()
                )
            )
        )

    # --------------------------------------------------------
    # 08. Central APT audit
    # --------------------------------------------------------

    report = dict(
        created_utc=datetime.now(
            timezone.utc
        ).isoformat(),

        script_version="2.0",

        status="PASS_WITH_WARNINGS",

        analysis_cutoff=CUTOFF,

        numerical_tolerance=TOLERANCE,

        significance_level=SIGNIFICANCE,

        parent_audit_sha256=sha256(FINAL_AUDIT),

        capm_audit_sha256=sha256(CAPM_AUDIT),

        fama_french_audit_sha256=sha256(FF_AUDIT),

        macro_audit_sha256=sha256(MACRO_AUDIT),

        companies=10,

        total_models=len(models),

        apt_a_models=10,
        apt_b_models=10,
        apt_c_models=10,

        observations_per_model=57,

        excluded_months=EXCLUDED_MONTHS,

        common_sample_months=MODEL_MONTHS,

        specifications=SPECIFICATIONS,

        coefficient_rows=len(coefficients),

        residual_rows=len(residuals),

        vif_rows=len(vif),

        auxiliary_baseline_models=len(baselines),

        comparison_rows=len(comparisons),

        nested_test_rows=len(nested),

        covariance_estimator=(
            "QR-based calendar-aware Bartlett HAC"
        ),

        sensitivity_covariance_estimator=(
            "Standard compressed-sequence HAC"
        ),

        hac_lags=HAC_LAGS,

        hac_small_sample_correction=True,

        hac_use_t_distribution=True,

        multiple_testing_method=(
            "Benjamini-Hochberg"
        ),

        multiple_testing_families=families,

        statistical_summary=summary,

        comparison_summary=comparison_summary,

        numerical_checks=len(NUMERICAL_ERRORS),

        numerical_error_definition=(
            "Absolute error for standardized checks; "
            "elementwise magnitude-scaled error "
            "for original-unit transformations."
        ),

        max_absolute_numerical_error=maximum_error,

        original_hac_covariance_checks=len(
            RAW_COVARIANCE_ERRORS
        ),

        max_original_hac_raw_absolute_error=max(
            RAW_COVARIANCE_ERRORS
        ),

        max_original_hac_scaled_error=max(
            SCALED_COVARIANCE_ERRORS
        ),

        max_original_hac_standardized_error=max(
            STANDARDIZED_COVARIANCE_ERRORS
        ),

        csv_readback_checks=len(saved_errors),

        max_csv_roundtrip_error=max(saved_errors),

        duplicate_keys=0,

        error_count=0,

        warning_count=len(WARNINGS),

        warnings=WARNINGS,

        source_sha256=SOURCE_HASHES,

        output_sha256=dict(
            (relative(path), sha256(path))
            for path, frame in datasets
        ),

        methodological_notes=[
            "All APT models use identical observations.",

            "All regressions include an intercept.",

            "Standardized factors improve numerical conditioning.",

            "Final coefficients retain original economic units.",

            "QR decomposition avoids direct inversion of X'X in calendar HAC.",

            "Calendar HAC is reconstructed using lagged grid products and pairwise distances.",

            "Original-unit covariance is independently reconstructed using raw-design QR.",

            "Raw absolute covariance errors are retained separately in the audit.",

            "Original-unit covariance is verified using scale-aware errors.",

            "Back-transformed standardized covariance must satisfy absolute tolerance 1e-12.",

            "Slope t-statistics and p-values are checked for scaling invariance.",

            "No missing returns or factors were imputed.",

            "CAPM, FF3 and FF5 are refitted on identical APT samples.",

            "Original CAPM and Fama-French outputs remain unchanged.",

            "APT A and C are nested.",

            "APT B and A are non-nested.",

            "APT C and FF-market CAPM are nested.",

            "Factor variance includes covariance between factors.",

            "Annualized alpha uses arithmetic scaling.",

            "No cross-sectional price-of-risk estimation is performed.",

            "Results are retrospective explanatory estimates."
        ],

        software=dict(
            pandas=pd.__version__,
            numpy=np.__version__,
            scipy=scipy.__version__,
            statsmodels=statsmodels.__version__
        )
    )

    write_json(
        AUDIT_OUTPUT,
        report
    )

    # --------------------------------------------------------
    # 09. Terminal model previews
    # --------------------------------------------------------

    for specification in SPECIFICATIONS:

        print(
            f"\n{specification} - MONTHLY RESULTS"
        )

        selected = models.loc[
            models["specification"].eq(
                specification
            ),
            [
                "ticker",
                "annualized_alpha_arithmetic",
                "r_squared",
                "adjusted_r_squared",
                "alpha_hac_p_fdr_bh",
                "joint_hac_p",
                "max_vif"
            ]
        ].copy()

        selected = selected.sort_values(
            "adjusted_r_squared",
            ascending=False
        )

        selected[
            "annualized_alpha_arithmetic"
        ] = selected[
            "annualized_alpha_arithmetic"
        ].map(
            lambda value: format(
                value,
                ".2%"
            )
        )

        selected.columns = [
            "Ticker",
            "Ann. Alpha",
            "R2",
            "Adj.R2",
            "Alpha FDR",
            "Joint p",
            "Max VIF"
        ]

        print(
            selected.to_string(
                index=False,
                float_format=lambda x: (
                    format(x, ".4f")
                )
            )
        )

    print("\nAPT COMMON SAMPLE COMPARISON SUMMARY")

    for item in comparison_summary:

        print(
            f"{item['new_model']} "
            f"vs {item['baseline_model']}"
        )

        print(
            "  Improved adjusted R2: "
            f"{item['improved_adjusted_r2']}/10"
        )

        print(
            "  Improved AIC: "
            f"{item['improved_aic']}/10"
        )

        print(
            "  Improved BIC: "
            f"{item['improved_bic']}/10"
        )

    # --------------------------------------------------------
    # 10. Final terminal summary
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("APT ESTIMATION SUMMARY")

    print("=" * 75)

    print("Companies: 10/10")

    print(
        f"Verified source files: "
        f"{len(SOURCE_HASHES)}/4"
    )

    print("APT A models: 10/10")
    print("APT B models: 10/10")
    print("APT C models: 10/10")

    print(
        f"Total APT models: {len(models)}/30"
    )

    print("Monthly observations per model: 57")

    print(
        f"Common-sample baseline models: "
        f"{len(baselines)}/30"
    )

    print(
        f"Coefficient records: "
        f"{len(coefficients)}/190"
    )

    print(
        f"Regression observation records: "
        f"{len(residuals)}/1710"
    )

    print(
        f"VIF records: {len(vif)}/160"
    )

    print(
        f"Model comparison records: "
        f"{len(comparisons)}/110"
    )

    print(
        f"Nested hypothesis test rows: "
        f"{len(nested)}/10"
    )

    print("-" * 75)

    print("Independent OLS verification: PASS")
    print("Standard HAC verification: PASS")
    print("QR calendar-aware HAC verification: PASS")
    print("Original coefficient verification: PASS")
    print("Original-unit covariance verification: PASS")
    print("Standardized covariance back-transform: PASS")
    print("Slope inference invariance: PASS")
    print("Common-sample consistency: PASS")
    print("Joint Wald test verification: PASS")
    print("Risk variance decomposition: PASS")
    print("Alpha reconstruction: PASS")
    print("VIF verification: PASS")

    print(
        f"Multiple testing families: "
        f"{families}/19"
    )

    print("-" * 75)

    for name, count in summary.items():

        if name in (
            "significant_coefficients",
            "significant_coefficients_fdr",
            "hac_significance_changes"
        ):

            denominator = 190

        elif name in (
            "significant_market_additions",
            "significant_macro_additions"
        ):

            denominator = 10

        else:

            denominator = 30

        print(
            f"{name}: {count}/{denominator}"
        )

    print("-" * 75)

    print(
        "Original HAC covariance checks: "
        f"{len(RAW_COVARIANCE_ERRORS)}/30"
    )

    print(
        "Maximum raw covariance difference: "
        f"{max(RAW_COVARIANCE_ERRORS):.3e}"
    )

    print(
        "Maximum scaled covariance error: "
        f"{max(SCALED_COVARIANCE_ERRORS):.3e}"
    )

    print(
        "Maximum standardized covariance error: "
        f"{max(STANDARDIZED_COVARIANCE_ERRORS):.3e}"
    )

    print(
        f"Numerical checks: "
        f"{len(NUMERICAL_ERRORS)}"
    )

    print(
        f"CSV read-back checks: "
        f"{len(saved_errors)}/7"
    )

    print(
        f"Maximum CSV round-trip error: "
        f"{max(saved_errors):.3e}"
    )

    print(
        f"Maximum numerical check error: "
        f"{maximum_error:.3e}"
    )

    print(
        f"Accepted tolerance: {TOLERANCE:.1e}"
    )

    print("Duplicate keys: 0")
    print("Errors: 0")

    print(
        f"Warnings: {len(WARNINGS)}"
    )

    print(
        f"Audit status: {report['status']}"
    )

    print("\nGenerated files:")

    for path, frame in datasets:

        print(relative(path))

    print(relative(AUDIT_OUTPUT))

    print("=" * 75)

    return 0


if __name__ == "__main__":

    try:

        raise SystemExit(main())

    except Exception as error:

        failure = dict(
            created_utc=datetime.now(
                timezone.utc
            ).isoformat(),

            script_version="2.0",

            status="FAIL",

            error_count=1,

            error_type=type(error).__name__,

            error_message=str(error)
        )

        RESULTS.mkdir(
            parents=True,
            exist_ok=True
        )

        write_json(
            AUDIT_OUTPUT,
            failure
        )

        print(
            f"\nAPT ESTIMATION FAILED: {error}",
            flush=True
        )

        raise
