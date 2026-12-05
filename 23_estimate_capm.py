
import csv
import hashlib
import json
import math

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
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

CUTOFF = "2026-10-31"

TOLERANCE = 1e-12
SIGNIFICANCE = 0.05

TICKERS = sorted([
    "AAPL", "JPM", "XOM", "JNJ", "WMT",
    "AMZN", "CAT", "GOOGL", "NEE", "NEM"
])

BENCHMARKS = dict(
    SP500="sp500_excess_ff3",
    SPY="spy_excess_ff3",
    FF_MARKET="ff3_mkt_rf"
)

CONFIGURATIONS = [
    (
        "daily",
        "market_factors_daily.csv",
        250,
        228,
        252,
        4
    ),
    (
        "monthly",
        "market_factors_monthly.csv",
        60,
        59,
        12,
        3
    )
]

FINAL_AUDIT = (
    RESULTS / "final_analytical_data_audit.json"
)

DESCRIPTIVE_AUDIT = (
    RESULTS / "descriptive_statistics_audit.json"
)

MODEL_OUTPUT = RESULTS / "capm_results.csv"

COEFFICIENT_OUTPUT = (
    RESULTS / "capm_coefficients.csv"
)

RESIDUAL_OUTPUT = (
    RESULTS / "capm_residuals.csv"
)

AUDIT_OUTPUT = RESULTS / "capm_audit.json"

SOURCE_HASHES = dict()

NUMERICAL_ERRORS = []

WARNINGS = []


# ============================================================
# GENERAL HELPERS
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


def warn(message):

    WARNINGS.append(message)

    print(
        f"WARNING: {message}",
        flush=True
    )


def verify_hash(path, expected):

    require(
        path.is_file(),
        f"Missing file: {path}"
    )

    actual = sha256(path)

    require(
        actual == expected,
        f"SHA-256 mismatch: {path}"
    )

    SOURCE_HASHES[relative(path)] = actual


def verify_numeric(first, second, label):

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

    error = (
        float(np.max(np.abs(a - b)))
        if a.size
        else 0.0
    )

    require(
        error <= TOLERANCE,
        f"{label}: numerical error {error:.6e}"
    )

    NUMERICAL_ERRORS.append(error)

    return error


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


# ============================================================
# VERIFY PREVIOUS AUDITS
# ============================================================

def verify_sources():

    final_audit = read_json(FINAL_AUDIT)

    descriptive = read_json(
        DESCRIPTIVE_AUDIT
    )

    accepted = (
        "PASS",
        "PASS_WITH_WARNINGS",
        "PASS_WITH_LIMITATIONS"
    )

    for label, audit in [
        ("Final analytical audit", final_audit),
        ("Descriptive statistics", descriptive)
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
            f"{label}: numerical tolerance exceeded"
        )

    require(
        final_audit["ready_for_model_estimation"]
        is True,
        "Analytical data not approved"
    )

    require(
        descriptive["parent_audit_sha256"]
        == sha256(FINAL_AUDIT),
        "Descriptive audit parent mismatch"
    )

    require(
        descriptive["statistics_rows"] == 44,
        "Descriptive statistics incomplete"
    )

    hashes = final_audit[
        "verified_file_sha256"
    ]

    for configuration in CONFIGURATIONS:

        path = PROCESSED / configuration[1]

        key = relative(path)

        require(
            key in hashes,
            f"Unapproved CAPM input: {key}"
        )

        verify_hash(
            path,
            hashes[key]
        )

    print("Final analytical audit: PASS")
    print("Descriptive statistics audit: PASS")
    print("CAPM source SHA-256: 2/2")

    return final_audit


# ============================================================
# LOAD CAPM DATA
# ============================================================

def load_capm_data(
    path,
    frequency,
    full_count,
    model_count
):

    frame = pd.read_csv(
        path,
        encoding="utf-8-sig"
    )

    required = [
        "ticker",
        "frequency",
        "session_date",
        "month",
        "stock_return",
        "sp500_return",
        "spy_return",
        "ff3_rf",
        "ff3_available",
        "stock_excess_ff3",
        "sp500_excess_ff3",
        "spy_excess_ff3",
        "ff3_mkt_rf"
    ]

    require(
        set(required) <= set(frame.columns),
        f"{frequency}: missing CAPM columns"
    )

    require(
        len(frame) == full_count * 10,
        f"{frequency}: total row count mismatch"
    )

    require(
        set(frame["ticker"]) == set(TICKERS),
        f"{frequency}: incorrect company set"
    )

    require(
        frame["frequency"].eq(frequency).all(),
        "Frequency mismatch"
    )

    require(
        not frame.duplicated(
            ["ticker", "session_date"]
        ).any(),
        "Duplicate CAPM observations"
    )

    dates = pd.to_datetime(
        frame["session_date"],
        format="%Y-%m-%d",
        errors="raise"
    )

    require(
        not dates.isna().any(),
        "Missing CAPM dates"
    )

    require(
        dates.max() <= pd.Timestamp(CUTOFF),
        "CAPM cutoff exceeded"
    )

    frame["session_date"] = (
        dates.dt.strftime("%Y-%m-%d")
    )

    frame = frame.sort_values(
        ["ticker", "session_date"]
    ).reset_index(drop=True)

    model_columns = [
        "stock_excess_ff3",
        "sp500_excess_ff3",
        "spy_excess_ff3",
        "ff3_mkt_rf",
        "ff3_rf"
    ]

    available = frame[
        model_columns
    ].notna().all(axis=1)

    require(
        available.equals(
            frame["ff3_available"].eq(1)
        ),
        "Invalid CAPM availability flags"
    )

    sample = frame.loc[
        available
    ].copy()

    require(
        len(sample) == model_count * 10,
        "Incorrect CAPM sample size"
    )

    excluded = frame.loc[
        ~available
    ]

    require(
        excluded["session_date"]
        .str.startswith("2026-10").all(),
        "Unexpected missing CAPM periods"
    )

    require(
        np.isfinite(
            sample[model_columns]
            .to_numpy(dtype=float)
        ).all(),
        "Invalid CAPM regression values"
    )

    reference = None

    for ticker, group in sample.groupby("ticker"):

        require(
            len(group) == model_count,
            f"{ticker}: incorrect CAPM sample"
        )

        calendar = group[
            "session_date"
        ].tolist()

        if reference is None:

            reference = group.reset_index(
                drop=True
            )

        else:

            require(
                calendar
                == reference["session_date"].tolist(),
                "Inconsistent CAPM calendar"
            )

            for column in [
                "ff3_rf",
                *BENCHMARKS.values()
            ]:

                verify_numeric(
                    group[column],
                    reference[column],
                    f"{ticker}: {column} consistency"
                )

        verify_numeric(
            group["stock_excess_ff3"],
            group["stock_return"]
            - group["ff3_rf"],
            f"{ticker}: stock excess return"
        )

        verify_numeric(
            group["sp500_excess_ff3"],
            group["sp500_return"]
            - group["ff3_rf"],
            f"{ticker}: SP500 excess return"
        )

        verify_numeric(
            group["spy_excess_ff3"],
            group["spy_return"]
            - group["ff3_rf"],
            f"{ticker}: SPY excess return"
        )

    print(
        f"{frequency}: {len(sample)} "
        f"model-ready rows | PASS"
    )

    return sample


# ============================================================
# INDEPENDENT OLS VERIFICATION
# ============================================================

def verify_ols(x, y, fitted_model, label):

    x_mean = math.fsum(x) / len(x)
    y_mean = math.fsum(y) / len(y)

    covariance = math.fsum(
        (float(a) - x_mean)
        * (float(b) - y_mean)
        for a, b in zip(x, y)
    )

    variance = math.fsum(
        (float(value) - x_mean) ** 2
        for value in x
    )

    require(
        variance > 0,
        f"{label}: zero market variance"
    )

    beta = covariance / variance

    alpha = y_mean - beta * x_mean

    independent_params = np.asarray([
        alpha,
        beta
    ])

    verify_numeric(
        fitted_model.params,
        independent_params,
        f"{label}: closed-form OLS coefficients"
    )

    fitted = alpha + beta * x

    residuals = y - fitted

    verify_numeric(
        fitted_model.fittedvalues,
        fitted,
        f"{label}: fitted values"
    )

    verify_numeric(
        fitted_model.resid,
        residuals,
        f"{label}: residuals"
    )

    sse = math.fsum(
        float(value) ** 2
        for value in residuals
    )

    sst = math.fsum(
        (float(value) - y_mean) ** 2
        for value in y
    )

    require(
        sst > 0,
        f"{label}: zero stock variance"
    )

    r_squared = 1 - sse / sst

    verify_numeric(
        [fitted_model.rsquared],
        [r_squared],
        f"{label}: R-squared"
    )

    verify_numeric(
        [fitted_model.rsquared],
        [np.corrcoef(x, y)[0, 1] ** 2],
        f"{label}: squared correlation"
    )

    design = np.column_stack([
        np.ones(len(x)),
        x
    ])

    verify_numeric(
        design.T @ residuals,
        np.zeros(2),
        f"{label}: residual orthogonality"
    )

    return alpha, beta


# ============================================================
# INDEPENDENT NEWEY-WEST HAC COVARIANCE
#
# Bartlett weights.
# Small-sample correction: n / (n - k).
# ============================================================

def independent_hac_covariance(
    design,
    residuals,
    lags
):

    n, k = design.shape

    scores = (
        design * residuals[:, None]
    )

    meat = scores.T @ scores

    for lag in range(1, lags + 1):

        weight = (
            1.0 - lag / (lags + 1.0)
        )

        cross = (
            scores[lag:].T
            @ scores[:-lag]
        )

        meat += weight * (
            cross + cross.T
        )

    bread = np.linalg.inv(
        design.T @ design
    )

    covariance = (
        bread @ meat @ bread
    )

    covariance *= n / (n - k)

    return covariance


# ============================================================
# ESTIMATE SINGLE CAPM MODEL
# ============================================================

def estimate_capm(
    group,
    ticker,
    frequency,
    benchmark,
    x_column,
    annualization,
    hac_lags
):

    label = (
        f"{frequency}/{ticker}/{benchmark}"
    )

    model_id = (
        f"{frequency}_{ticker}_{benchmark}"
    )

    x = group[
        x_column
    ].to_numpy(dtype=float)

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

    require(
        n > hac_lags + 2,
        f"{label}: insufficient observations"
    )

    design = np.column_stack([
        np.ones(n),
        x
    ])

    require(
        np.linalg.matrix_rank(design) == 2,
        f"{label}: singular design"
    )

    model = sm.OLS(
        y,
        design,
        missing="raise"
    ).fit()

    robust = model.get_robustcov_results(
        cov_type="HAC",
        maxlags=hac_lags,
        use_correction=True,
        use_t=True
    )

    alpha, beta = verify_ols(
        x,
        y,
        model,
        label
    )

    verify_numeric(
        robust.params,
        model.params,
        f"{label}: OLS-HAC parameter consistency"
    )

    residuals = np.asarray(
        model.resid,
        dtype=float
    )

    independent_cov = (
        independent_hac_covariance(
            design,
            residuals,
            hac_lags
        )
    )

    verify_numeric(
        robust.cov_params(),
        independent_cov,
        f"{label}: HAC covariance"
    )

    classical_cov = (
        np.linalg.inv(
            design.T @ design
        )
        * (
            np.sum(residuals ** 2)
            / (n - 2)
        )
    )

    verify_numeric(
        model.cov_params(),
        classical_cov,
        f"{label}: classical covariance"
    )

    verify_numeric(
        robust.bse,
        np.sqrt(
            np.diag(independent_cov)
        ),
        f"{label}: HAC standard errors"
    )

    require(
        (robust.bse > 0).all(),
        f"{label}: invalid HAC standard errors"
    )

    df_resid = n - 2

    robust_t = (
        model.params / robust.bse
    )

    independent_p = (
        2 * stats.t.sf(
            np.abs(robust_t),
            df=df_resid
        )
    )

    verify_numeric(
        robust.pvalues,
        independent_p,
        f"{label}: HAC p-values"
    )

    critical_t = stats.t.ppf(
        1 - SIGNIFICANCE / 2,
        df_resid
    )

    independent_ci = np.column_stack([
        model.params
        - critical_t * robust.bse,

        model.params
        + critical_t * robust.bse
    ])

    confidence = robust.conf_int(
        alpha=SIGNIFICANCE
    )

    verify_numeric(
        confidence,
        independent_ci,
        f"{label}: confidence intervals"
    )

    # --------------------------------------------------------
    # Test H0: beta = 1.
    # --------------------------------------------------------

    beta_one_t = (
        (beta - 1.0)
        / robust.bse[1]
    )

    beta_one_p = float(
        2 * stats.t.sf(
            abs(beta_one_t),
            df=df_resid
        )
    )

    restriction = robust.t_test(
        (np.asarray([[0.0, 1.0]]),
         np.asarray([1.0]))
    )

    verify_numeric(
        [beta_one_p],
        [
            float(
                np.asarray(
                    restriction.pvalue
                ).item()
            )
        ],
        f"{label}: beta equals one test"
    )

    # --------------------------------------------------------
    # Residual diagnostics.
    # --------------------------------------------------------

    bp_lm, bp_p, bp_f, bp_f_p = (
        het_breuschpagan(
            residuals,
            design
        )
    )

    ljung_box = acorr_ljungbox(
        residuals,
        lags=[hac_lags],
        return_df=True
    )

    ljung_stat = float(
        ljung_box["lb_stat"].iloc[-1]
    )

    ljung_p = float(
        ljung_box["lb_pvalue"].iloc[-1]
    )

    jb_stat, jb_p, skew, kurtosis = (
        jarque_bera(residuals)
    )

    dw = float(
        durbin_watson(residuals)
    )

    # --------------------------------------------------------
    # Systematic and idiosyncratic risk.
    #
    # Decomposition refers to excess-return variance.
    # --------------------------------------------------------

    total_variance = float(
        np.var(y, ddof=1)
    )

    systematic_variance = float(
        beta ** 2 * np.var(x, ddof=1)
    )

    specific_variance = float(
        np.var(residuals, ddof=1)
    )

    verify_numeric(
        [total_variance],
        [
            systematic_variance
            + specific_variance
        ],
        f"{label}: variance decomposition"
    )

    systematic_share = (
        systematic_variance
        / total_variance
    )

    specific_share = (
        specific_variance
        / total_variance
    )

    verify_numeric(
        [systematic_share],
        [model.rsquared],
        f"{label}: systematic risk share"
    )

    verify_numeric(
        [systematic_share + specific_share],
        [1.0],
        f"{label}: total risk share"
    )

    # --------------------------------------------------------
    # Historical CAPM-implied mean return.
    #
    # Excludes alpha. This is not a forecast.
    # --------------------------------------------------------

    mean_rf = float(np.mean(rf))

    mean_market_premium = float(
        np.mean(x)
    )

    implied_return = (
        mean_rf
        + beta * mean_market_premium
    )

    observed_return = float(
        np.mean(stock)
    )

    verify_numeric(
        [observed_return - implied_return],
        [alpha],
        f"{label}: Jensen alpha reconstruction"
    )

    if beta_one_p < SIGNIFICANCE:

        beta_classification = (
            "SIGNIFICANTLY_ABOVE_ONE"
            if beta > 1
            else "SIGNIFICANTLY_BELOW_ONE"
        )

    else:

        beta_classification = (
            "NOT_SIGNIFICANTLY_DIFFERENT_FROM_ONE"
        )

    # --------------------------------------------------------
    # Model-level results.
    # --------------------------------------------------------

    result = dict(
        model_id=model_id,

        ticker=ticker,

        frequency=frequency,

        benchmark=benchmark,

        observations=n,

        first_date=group[
            "session_date"
        ].iloc[0],

        last_date=group[
            "session_date"
        ].iloc[-1],

        annualization_factor=annualization,

        hac_lags=hac_lags,

        alpha=float(alpha),

        annualized_alpha_arithmetic=float(
            alpha * annualization
        ),

        beta=float(beta),

        alpha_classical_se=float(
            model.bse[0]
        ),

        beta_classical_se=float(
            model.bse[1]
        ),

        alpha_hac_se=float(
            robust.bse[0]
        ),

        beta_hac_se=float(
            robust.bse[1]
        ),

        alpha_hac_t=float(
            robust.tvalues[0]
        ),

        beta_hac_t=float(
            robust.tvalues[1]
        ),

        alpha_hac_p=float(
            robust.pvalues[0]
        ),

        beta_hac_p=float(
            robust.pvalues[1]
        ),

        alpha_ci_low=float(
            confidence[0, 0]
        ),

        alpha_ci_high=float(
            confidence[0, 1]
        ),

        beta_ci_low=float(
            confidence[1, 0]
        ),

        beta_ci_high=float(
            confidence[1, 1]
        ),

        beta_equals_one_t=float(
            beta_one_t
        ),

        beta_equals_one_p=beta_one_p,

        beta_classification=(
            beta_classification
        ),

        r_squared=float(
            model.rsquared
        ),

        adjusted_r_squared=float(
            model.rsquared_adj
        ),

        classical_f_statistic=float(
            model.fvalue
        ),

        classical_f_pvalue=float(
            model.f_pvalue
        ),

        residual_standard_error=float(
            math.sqrt(model.mse_resid)
        ),

        rmse=float(
            np.sqrt(
                np.mean(residuals ** 2)
            )
        ),

        aic=float(model.aic),

        bic=float(model.bic),

        log_likelihood=float(
            model.llf
        ),

        total_excess_variance=(
            total_variance
        ),

        systematic_variance=(
            systematic_variance
        ),

        idiosyncratic_variance=(
            specific_variance
        ),

        systematic_risk_share=(
            systematic_share
        ),

        idiosyncratic_risk_share=(
            specific_share
        ),

        annualized_systematic_volatility=(
            math.sqrt(
                systematic_variance
                * annualization
            )
        ),

        annualized_idiosyncratic_volatility=(
            math.sqrt(
                specific_variance
                * annualization
            )
        ),

        mean_risk_free_return=mean_rf,

        mean_market_risk_premium=(
            mean_market_premium
        ),

        observed_mean_return=observed_return,

        capm_implied_mean_return=implied_return,

        annualized_implied_return_arithmetic=(
            implied_return * annualization
        ),

        breusch_pagan_lm=float(bp_lm),

        breusch_pagan_p=float(bp_p),

        ljung_box_stat=ljung_stat,

        ljung_box_p=ljung_p,

        durbin_watson=dw,

        jarque_bera_stat=float(jb_stat),

        jarque_bera_p=float(jb_p),

        residual_skewness=float(skew),

        residual_kurtosis=float(kurtosis),

        alpha_significant=int(
            robust.pvalues[0] < SIGNIFICANCE
        ),

        beta_significant=int(
            robust.pvalues[1] < SIGNIFICANCE
        ),

        heteroskedasticity_detected=int(
            bp_p < SIGNIFICANCE
        ),

        autocorrelation_detected=int(
            ljung_p < SIGNIFICANCE
        ),

        normality_rejected=int(
            jb_p < SIGNIFICANCE
        )
    )

    # --------------------------------------------------------
    # Coefficient-level results.
    # --------------------------------------------------------

    coefficients = []

    for index, parameter in enumerate([
        "alpha",
        "beta"
    ]):

        coefficients.append(
            dict(
                model_id=model_id,

                ticker=ticker,

                frequency=frequency,

                benchmark=benchmark,

                parameter=parameter,

                estimate=float(
                    model.params[index]
                ),

                classical_se=float(
                    model.bse[index]
                ),

                classical_t=float(
                    model.tvalues[index]
                ),

                classical_p=float(
                    model.pvalues[index]
                ),

                hac_se=float(
                    robust.bse[index]
                ),

                hac_t=float(
                    robust.tvalues[index]
                ),

                hac_p=float(
                    robust.pvalues[index]
                ),

                hac_ci_low=float(
                    confidence[index, 0]
                ),

                hac_ci_high=float(
                    confidence[index, 1]
                )
            )
        )

    # --------------------------------------------------------
    # Observation-level regression results.
    # --------------------------------------------------------

    residual_frame = pd.DataFrame(
        dict(
            model_id=model_id,

            ticker=ticker,

            frequency=frequency,

            benchmark=benchmark,

            session_date=group[
                "session_date"
            ].to_numpy(),

            stock_return=stock,

            risk_free_return=rf,

            market_excess_return=x,

            observed_stock_excess=y,

            fitted_stock_excess=np.asarray(
                model.fittedvalues
            ),

            fitted_stock_return=(
                np.asarray(
                    model.fittedvalues
                ) + rf
            ),

            capm_implied_return_without_alpha=(
                rf + beta * x
            ),

            residual=residuals
        )
    )

    verify_numeric(
        residual_frame["fitted_stock_excess"]
        + residual_frame["residual"],
        residual_frame["observed_stock_excess"],
        f"{label}: residual reconstruction"
    )

    print(
        f"  {ticker:5s} | "
        f"{benchmark:9s} | "
        f"Beta={beta:8.4f} | "
        f"R2={model.rsquared:.4f} | PASS"
    )

    return (
        result,
        coefficients,
        residual_frame
    )


# ============================================================
# MULTIPLE TESTING CORRECTION
#
# Benjamini-Hochberg within each frequency
# and benchmark family of ten alpha tests.
# ============================================================

def correct_alpha_pvalues(models):

    models = models.copy()

    models["alpha_hac_p_fdr_bh"] = np.nan

    models["alpha_significant_fdr_bh"] = 0

    groups = models.groupby(
        ["frequency", "benchmark"]
    )

    families = 0

    for key, group in groups:

        require(
            len(group) == 10,
            "Incorrect alpha hypothesis family size"
        )

        reject, adjusted, _, _ = (
            multipletests(
                group["alpha_hac_p"]
                .to_numpy(dtype=float),

                alpha=SIGNIFICANCE,

                method="fdr_bh"
            )
        )

        models.loc[
            group.index,
            "alpha_hac_p_fdr_bh"
        ] = adjusted

        models.loc[
            group.index,
            "alpha_significant_fdr_bh"
        ] = reject.astype(int)

        families += 1

    require(
        families == 6,
        "Incorrect multiple testing family count"
    )

    require(
        models["alpha_hac_p_fdr_bh"]
        .between(0, 1).all(),
        "Invalid adjusted p-values"
    )

    require(
        (
            models["alpha_hac_p_fdr_bh"]
            >= models["alpha_hac_p"] - TOLERANCE
        ).all(),
        "Invalid FDR adjustment"
    )

    return models, families


# ============================================================
# VALIDATE CAPM RESULTS
# ============================================================

def validate_outputs(
    models,
    coefficients,
    residuals
):

    require(
        len(models) == 60,
        "Expected 60 CAPM models"
    )

    require(
        len(coefficients) == 120,
        "Expected 120 coefficient records"
    )

    require(
        len(residuals) == 8610,
        "Expected 8610 regression observations"
    )

    for frame, keys in [
        (
            models,
            ["model_id"]
        ),
        (
            coefficients,
            ["model_id", "parameter"]
        ),
        (
            residuals,
            ["model_id", "session_date"]
        )
    ]:

        require(
            not frame.duplicated(keys).any(),
            "Duplicate result keys"
        )

        require(
            not frame.isna().any().any(),
            "Missing CAPM output values"
        )

        numeric = frame.select_dtypes(
            include=np.number
        ).to_numpy(dtype=float)

        require(
            np.isfinite(numeric).all(),
            "Nonfinite CAPM output"
        )

    require(
        set(models["ticker"]) == set(TICKERS),
        "Incomplete CAPM company coverage"
    )

    require(
        models["r_squared"]
        .between(-TOLERANCE, 1 + TOLERANCE)
        .all(),
        "Invalid R-squared"
    )

    for column in [
        "alpha_hac_p",
        "beta_hac_p",
        "beta_equals_one_p",
        "alpha_hac_p_fdr_bh",
        "breusch_pagan_p",
        "ljung_box_p",
        "jarque_bera_p"
    ]:

        require(
            models[column].between(0, 1).all(),
            f"Invalid probability: {column}"
        )

    for frequency, count in [
        ("daily", 228),
        ("monthly", 59)
    ]:

        selected = models.loc[
            models["frequency"] == frequency
        ]

        require(
            len(selected) == 30,
            f"{frequency}: model count mismatch"
        )

        require(
            selected["observations"].eq(count).all(),
            f"{frequency}: observation mismatch"
        )

    counts = (
        residuals.groupby("model_id")
        .size()
        .to_dict()
    )

    for row in models.itertuples(index=False):

        require(
            counts[row.model_id]
            == row.observations,
            "Regression residual count mismatch"
        )

    print("Final CAPM output structure: PASS")


# ============================================================
# INDEPENDENT CSV READ-BACK VALIDATION
# ============================================================

def save_verified_csv(frame, path):

    frame = frame.reset_index(drop=True)

    temporary = path.with_suffix(
        ".csv.tmp"
    )

    frame.to_csv(
        temporary,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g"
    )

    with temporary.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        columns = reader.fieldnames

        rows = list(reader)

    require(
        columns == frame.columns.tolist(),
        f"{path.name}: column mismatch"
    )

    require(
        len(rows) == len(frame),
        f"{path.name}: row count mismatch"
    )

    errors = [0.0]

    for column in frame.columns:

        expected = frame[column]

        saved = [
            row[column]
            for row in rows
        ]

        if pd.api.types.is_numeric_dtype(expected):

            actual = np.asarray(
                [float(value) for value in saved],
                dtype=float
            )

            errors.append(
                verify_numeric(
                    expected.to_numpy(dtype=float),
                    actual,
                    f"{path.name}: {column}"
                )
            )

        else:

            require(
                expected.astype(str).tolist()
                == saved,
                f"{path.name}: text mismatch: {column}"
            )

    temporary.replace(path)

    print(
        f"{path.name}: {len(frame)} rows | PASS"
    )

    return max(errors)


# ============================================================
# TERMINAL PREVIEW
# ============================================================

def print_primary_results(models):

    for frequency in [
        "daily",
        "monthly"
    ]:

        print(
            "\n"
            + frequency.upper()
            + " CAPM - S&P 500"
        )

        preview = models.loc[
            (
                models["frequency"] == frequency
            )
            & (
                models["benchmark"] == "SP500"
            ),

            [
                "ticker",
                "beta",
                "annualized_alpha_arithmetic",
                "r_squared",
                "alpha_hac_p",
                "alpha_hac_p_fdr_bh",
                "beta_equals_one_p"
            ]
        ].copy()

        preview = preview.sort_values(
            "beta",
            ascending=False
        )

        preview[
            "annualized_alpha_arithmetic"
        ] = preview[
            "annualized_alpha_arithmetic"
        ].map(
            lambda value: format(
                value,
                ".2%"
            )
        )

        preview.columns = [
            "Ticker",
            "Beta",
            "Ann. Alpha",
            "R2",
            "Alpha p",
            "Alpha FDR",
            "Beta=1 p"
        ]

        print(
            preview.to_string(
                index=False,
                float_format=lambda x: (
                    format(x, ".4f")
                )
            )
        )


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 75, flush=True)

    print(
        "FINANCIAL ANALYSIS PROJECT",
        flush=True
    )

    print(
        "CAPITAL ASSET PRICING MODEL",
        flush=True
    )

    print("=" * 75, flush=True)

    # --------------------------------------------------------
    # 01. Verify approved data.
    # --------------------------------------------------------

    print("\n01 | VERIFY SOURCE AUDITS")

    verify_sources()

    # --------------------------------------------------------
    # 02. Estimate CAPM models.
    # --------------------------------------------------------

    all_models = []
    all_coefficients = []
    all_residuals = []

    for configuration in CONFIGURATIONS:

        (
            frequency,
            filename,
            full_count,
            model_count,
            annualization,
            hac_lags
        ) = configuration

        print(
            f"\n02 | {frequency.upper()} CAPM ESTIMATION"
        )

        sample = load_capm_data(
            PROCESSED / filename,
            frequency,
            full_count,
            model_count
        )

        for ticker, group in sample.groupby(
            "ticker"
        ):

            group = group.sort_values(
                "session_date"
            ).reset_index(drop=True)

            for benchmark, x_column in (
                BENCHMARKS.items()
            ):

                result, coefficients, residuals = (
                    estimate_capm(
                        group,
                        ticker,
                        frequency,
                        benchmark,
                        x_column,
                        annualization,
                        hac_lags
                    )
                )

                all_models.append(result)

                all_coefficients.extend(
                    coefficients
                )

                all_residuals.append(
                    residuals
                )

    models = pd.DataFrame(
        all_models
    )

    coefficients = pd.DataFrame(
        all_coefficients
    )

    residuals = pd.concat(
        all_residuals,
        ignore_index=True
    )

    # --------------------------------------------------------
    # 03. Correct multiple alpha tests.
    # --------------------------------------------------------

    print("\n03 | MULTIPLE TESTING CORRECTION")

    models, families = (
        correct_alpha_pvalues(models)
    )

    print(
        f"Alpha hypothesis families: "
        f"{families}/6"
    )

    # --------------------------------------------------------
    # 04. Validate all outputs.
    # --------------------------------------------------------

    print("\n04 | VALIDATE MODEL OUTPUTS")

    validate_outputs(
        models,
        coefficients,
        residuals
    )

    # --------------------------------------------------------
    # 05. Methodological limitations.
    # --------------------------------------------------------

    warn(
        "FRED SP500 is a price index. "
        "Return adjustment conventions may differ "
        "from Stooq, SPY and French market returns."
    )

    warn(
        "October 2026 is excluded because "
        "frequency-matched RF is unavailable."
    )

    warn(
        "CAPM estimates are historical "
        "and benchmark dependent."
    )

    warn(
        "Annualized alpha and implied returns "
        "use arithmetic annualization."
    )

    warn(
        "HAC inference uses predefined lags: "
        "four daily and three monthly."
    )

    warn(
        "HAC tests are asymptotic; "
        "the monthly sample is relatively small."
    )

    warn(
        "CAPM-implied mean returns are "
        "in-sample estimates, not forecasts."
    )

    warn(
        "Residual diagnostic rejection is not "
        "a numerical calculation failure."
    )

    warn(
        "Alpha FDR correction is applied "
        "within each benchmark-frequency family."
    )

    warn(
        "Dependence between companies and "
        "benchmark specifications limits "
        "multiple-testing interpretation."
    )

    warn(
        "Daily and monthly beta estimates use "
        "different return horizons and sample periods."
    )

    # --------------------------------------------------------
    # 06. Save results.
    # --------------------------------------------------------

    print("\n05 | SAVE AND VERIFY RESULTS")

    datasets = [
        (MODEL_OUTPUT, models),
        (COEFFICIENT_OUTPUT, coefficients),
        (RESIDUAL_OUTPUT, residuals)
    ]

    saved_errors = []

    for path, frame in datasets:

        saved_errors.append(
            save_verified_csv(frame, path)
        )

    max_error = max(
        NUMERICAL_ERRORS,
        default=0.0
    )

    require(
        max_error <= TOLERANCE,
        "Final CAPM numerical tolerance exceeded"
    )

    # --------------------------------------------------------
    # 07. Statistical diagnostics summary.
    # --------------------------------------------------------

    diagnostic_summary = dict(
        alpha_significant=int(
            models["alpha_significant"].sum()
        ),

        alpha_significant_fdr=int(
            models[
                "alpha_significant_fdr_bh"
            ].sum()
        ),

        beta_significant=int(
            models["beta_significant"].sum()
        ),

        beta_different_from_one=int(
            (
                models["beta_equals_one_p"]
                < SIGNIFICANCE
            ).sum()
        ),

        heteroskedasticity_models=int(
            models[
                "heteroskedasticity_detected"
            ].sum()
        ),

        autocorrelation_models=int(
            models[
                "autocorrelation_detected"
            ].sum()
        ),

        normality_rejected_models=int(
            models["normality_rejected"].sum()
        )
    )

    # --------------------------------------------------------
    # 08. Save central CAPM audit.
    # --------------------------------------------------------

    report = dict(
        created_utc=datetime.now(
            timezone.utc
        ).isoformat(),

        script_version="1.0",

        status="PASS_WITH_WARNINGS",

        analysis_cutoff=CUTOFF,

        numerical_tolerance=TOLERANCE,

        significance_level=SIGNIFICANCE,

        parent_audit_sha256=sha256(
            FINAL_AUDIT
        ),

        descriptive_audit_sha256=sha256(
            DESCRIPTIVE_AUDIT
        ),

        companies=10,

        benchmarks=list(BENCHMARKS),

        total_models=len(models),

        daily_models=int(
            models["frequency"].eq("daily").sum()
        ),

        monthly_models=int(
            models["frequency"].eq("monthly").sum()
        ),

        daily_observations_per_model=228,

        monthly_observations_per_model=59,

        coefficient_rows=len(coefficients),

        residual_rows=len(residuals),

        primary_benchmark="SP500",

        covariance_estimator="HAC Newey-West",

        hac_kernel="Bartlett",

        hac_small_sample_correction=True,

        hac_use_t_distribution=True,

        hac_lags=dict(
            daily=4,
            monthly=3
        ),

        alpha_multiple_testing_method=(
            "Benjamini-Hochberg"
        ),

        multiple_testing_families=families,

        diagnostic_summary=diagnostic_summary,

        numerical_checks=len(NUMERICAL_ERRORS),

        max_absolute_numerical_error=max_error,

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
            "CAPM estimated separately for each company.",
            "All benchmark comparisons use identical samples.",
            "OLS coefficients verified using closed-form formulas.",
            "HAC covariance independently reconstructed with NumPy.",
            "Classical covariance and HAC standard errors verified.",
            "P-values independently verified using SciPy.",
            "Confidence intervals independently reconstructed.",
            "Risk decomposition applies to excess-return variance.",
            "Jensen alpha verified using observed and implied mean returns.",
            "No missing risk-free rates were imputed.",
            "Market excess returns are not reduced by RF twice.",
            "Alpha and expected returns are arithmetic annualizations.",
            "Statistical rejection does not imply a computational error.",
            "CAPM results are historical and not investment forecasts."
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
    # 09. Preview actual CAPM results.
    # --------------------------------------------------------

    print_primary_results(models)

    # --------------------------------------------------------
    # 10. Final terminal summary.
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("CAPM ESTIMATION SUMMARY")

    print("=" * 75)

    print("Companies: 10/10")

    print("Market benchmarks: 3/3")

    print(
        f"Verified source files: "
        f"{len(SOURCE_HASHES)}/2"
    )

    print(
        f"Daily CAPM models: "
        f"{report['daily_models']}/30"
    )

    print(
        f"Monthly CAPM models: "
        f"{report['monthly_models']}/30"
    )

    print(
        f"Total CAPM models: "
        f"{len(models)}/60"
    )

    print("Daily observations per model: 228")

    print("Monthly observations per model: 59")

    print(
        f"Coefficient records: "
        f"{len(coefficients)}/120"
    )

    print(
        f"Regression observation records: "
        f"{len(residuals)}/8610"
    )

    print("-" * 75)

    print("Independent OLS verification: PASS")

    print("Independent HAC verification: PASS")

    print("Risk variance decomposition: PASS")

    print("Jensen alpha reconstruction: PASS")

    print(
        f"Multiple testing families: "
        f"{families}/6"
    )

    print("-" * 75)

    for name, count in diagnostic_summary.items():

        print(
            f"{name}: {count}/60"
        )

    print("-" * 75)

    print(
        f"Numerical checks: "
        f"{len(NUMERICAL_ERRORS)}"
    )

    print(
        f"CSV read-back checks: "
        f"{len(saved_errors)}/3"
    )

    print(
        f"Maximum CSV round-trip error: "
        f"{max(saved_errors):.3e}"
    )

    print(
        f"Maximum numerical error: "
        f"{max_error:.3e}"
    )

    print(
        f"Accepted tolerance: "
        f"{TOLERANCE:.1e}"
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
            f"\nCAPM ESTIMATION FAILED: {error}",
            flush=True
        )

        raise
