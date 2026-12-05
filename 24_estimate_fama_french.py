
import hashlib
import json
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

FINAL_AUDIT = (
    RESULTS / "final_analytical_data_audit.json"
)

CAPM_AUDIT = RESULTS / "capm_audit.json"

CAPM_RESULTS = RESULTS / "capm_results.csv"

CAPM_RESIDUALS = RESULTS / "capm_residuals.csv"

DAILY_INPUT = (
    PROCESSED / "market_factors_daily.csv"
)

MONTHLY_INPUT = (
    PROCESSED / "market_factors_monthly.csv"
)

MODEL_OUTPUT = (
    RESULTS / "fama_french_results.csv"
)

COEFFICIENT_OUTPUT = (
    RESULTS / "fama_french_coefficients.csv"
)

RESIDUAL_OUTPUT = (
    RESULTS / "fama_french_residuals.csv"
)

VIF_OUTPUT = (
    RESULTS / "fama_french_vif.csv"
)

COMPARISON_OUTPUT = (
    RESULTS / "factor_model_comparison.csv"
)

AUDIT_OUTPUT = (
    RESULTS / "fama_french_audit.json"
)

CONFIGURATIONS = [
    dict(
        frequency="daily",
        specification="FF3",
        prefix="ff3",
        path=DAILY_INPUT,
        full_count=250,
        model_count=228,
        annualization=252,
        hac_lags=4,
        factors=["mkt_rf", "smb", "hml"]
    ),
    dict(
        frequency="monthly",
        specification="FF3",
        prefix="ff3",
        path=MONTHLY_INPUT,
        full_count=60,
        model_count=59,
        annualization=12,
        hac_lags=3,
        factors=["mkt_rf", "smb", "hml"]
    ),
    dict(
        frequency="monthly",
        specification="FF5",
        prefix="ff5",
        path=MONTHLY_INPUT,
        full_count=60,
        model_count=59,
        annualization=12,
        hac_lags=3,
        factors=[
            "mkt_rf", "smb", "hml",
            "rmw", "cma"
        ]
    )
]

WARNINGS = []


# ============================================================
# REUSE VERIFIED NUMERICAL UTILITIES FROM SCRIPT 23
#
# runpy does not execute the previous main program.
# ============================================================

previous = runpy.run_path(
    str(
        ROOT / "scripts/23_estimate_capm.py"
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

independent_hac_covariance = previous[
    "independent_hac_covariance"
]

SOURCE_HASHES = previous["SOURCE_HASHES"]

NUMERICAL_ERRORS = previous["NUMERICAL_ERRORS"]


def warn(message):

    WARNINGS.append(message)

    print(
        f"WARNING: {message}",
        flush=True
    )


# ============================================================
# VERIFY PREVIOUS AUDITS AND APPROVED INPUTS
# ============================================================

def verify_sources():

    final = read_json(FINAL_AUDIT)
    capm = read_json(CAPM_AUDIT)

    accepted = (
        "PASS",
        "PASS_WITH_WARNINGS",
        "PASS_WITH_LIMITATIONS"
    )

    for label, audit in [
        ("Final analytical audit", final),
        ("CAPM audit", capm)
    ]:

        require(
            audit["status"] in accepted,
            f"{label}: previous audit failed"
        )

        require(
            audit["analysis_cutoff"] == CUTOFF,
            f"{label}: cutoff mismatch"
        )

        require(
            audit["error_count"] == 0,
            f"{label}: previous errors"
        )

        require(
            audit["max_absolute_numerical_error"]
            <= TOLERANCE,
            f"{label}: numerical tolerance exceeded"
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
        capm["total_models"] == 60
        and capm["coefficient_rows"] == 120
        and capm["residual_rows"] == 8610,
        "Previous CAPM coverage mismatch"
    )

    for path in [
        DAILY_INPUT,
        MONTHLY_INPUT
    ]:

        verify_hash(
            path,
            final["verified_file_sha256"][
                relative(path)
            ]
        )

        require(
            SOURCE_HASHES[relative(path)]
            == capm["source_sha256"][relative(path)],
            "CAPM source consistency failure"
        )

    for path in [
        CAPM_RESULTS,
        CAPM_RESIDUALS
    ]:

        verify_hash(
            path,
            capm["output_sha256"][
                relative(path)
            ]
        )

    capm_models = pd.read_csv(
        CAPM_RESULTS,
        encoding="utf-8-sig"
    )

    capm_residuals = pd.read_csv(
        CAPM_RESIDUALS,
        encoding="utf-8-sig"
    )

    require(
        len(capm_models) == 60,
        "CAPM result count mismatch"
    )

    require(
        len(capm_residuals) == 8610,
        "CAPM residual count mismatch"
    )

    require(
        not capm_models["model_id"]
        .duplicated().any(),
        "Duplicate CAPM model IDs"
    )

    require(
        not capm_residuals.duplicated(
            ["model_id", "session_date"]
        ).any(),
        "Duplicate CAPM residual keys"
    )

    print("Final analytical audit: PASS")
    print("CAPM audit: PASS")
    print("Verified source files: 4/4")

    return capm_models, capm_residuals


# ============================================================
# LOAD AND VALIDATE FAMA-FRENCH SAMPLES
# ============================================================

def load_sample(config):

    prefix = config["prefix"]

    frame = pd.read_csv(
        config["path"],
        encoding="utf-8-sig"
    )

    factor_columns = [
        prefix + "_" + name
        for name in config["factors"]
    ]

    required = [
        "ticker",
        "frequency",
        "session_date",
        "month",
        "stock_return",
        prefix + "_rf",
        prefix + "_available",
        "stock_excess_" + prefix,
        *factor_columns
    ]

    require(
        set(required) <= set(frame.columns),
        "Missing Fama-French columns"
    )

    require(
        len(frame) == config["full_count"] * 10,
        "Unexpected full sample count"
    )

    require(
        set(frame["ticker"]) == set(TICKERS),
        "Company set mismatch"
    )

    require(
        frame["frequency"]
        .eq(config["frequency"]).all(),
        "Frequency mismatch"
    )

    require(
        not frame.duplicated(
            ["ticker", "session_date"]
        ).any(),
        "Duplicate analytical keys"
    )

    dates = pd.to_datetime(
        frame["session_date"],
        format="%Y-%m-%d",
        errors="raise"
    )

    require(
        not dates.isna().any(),
        "Missing regression dates"
    )

    require(
        dates.max() <= pd.Timestamp(CUTOFF),
        "Analysis cutoff exceeded"
    )

    require(
        (
            dates.dt.strftime("%Y-%m")
            == frame["month"]
        ).all(),
        "Month/date mismatch"
    )

    model_columns = [
        prefix + "_rf",
        "stock_excess_" + prefix,
        *factor_columns
    ]

    complete = frame[
        model_columns
    ].notna().all(axis=1)

    require(
        frame[prefix + "_available"]
        .isin([0, 1]).all(),
        "Invalid availability flags"
    )

    require(
        complete.equals(
            frame[prefix + "_available"].eq(1)
        ),
        "Invalid factor availability"
    )

    missing = frame.loc[
        ~complete,
        "session_date"
    ]

    require(
        missing.str.startswith(
            "2026-10"
        ).all(),
        "Unexpected factor exclusions"
    )

    sample = frame.loc[
        complete
    ].sort_values(
        ["ticker", "session_date"]
    ).reset_index(drop=True)

    require(
        len(sample)
        == config["model_count"] * 10,
        "Incorrect complete sample count"
    )

    require(
        np.isfinite(
            sample[
                model_columns
            ].to_numpy(dtype=float)
        ).all(),
        "Nonfinite regression values"
    )

    reference = None

    for ticker, group in sample.groupby("ticker"):

        require(
            len(group) == config["model_count"],
            f"{ticker}: sample count mismatch"
        )

        verify_numeric(
            group["stock_excess_" + prefix],
            group["stock_return"]
            - group[prefix + "_rf"],
            f"{ticker}: excess-return identity"
        )

        calendar = group[
            "session_date"
        ].tolist()

        if reference is None:

            reference = group.copy()

        else:

            require(
                calendar
                == reference["session_date"].tolist(),
                "Inconsistent company calendars"
            )

            for column in [
                prefix + "_rf",
                *factor_columns
            ]:

                verify_numeric(
                    group[column],
                    reference[column],
                    f"{ticker}: common factor {column}"
                )

    return sample


# ============================================================
# INDEPENDENT OLS AND HAC VERIFICATION
# ============================================================

def verify_regression(
    design,
    y,
    model,
    robust,
    hac_lags,
    label
):

    n, k = design.shape

    coefficients, _, rank, _ = (
        np.linalg.lstsq(
            design,
            y,
            rcond=None
        )
    )

    require(
        rank == k,
        f"{label}: singular regression design"
    )

    verify_numeric(
        model.params,
        coefficients,
        f"{label}: independent OLS"
    )

    fitted = design @ coefficients

    residuals = y - fitted

    verify_numeric(
        model.fittedvalues,
        fitted,
        f"{label}: fitted values"
    )

    verify_numeric(
        model.resid,
        residuals,
        f"{label}: residuals"
    )

    verify_numeric(
        design.T @ residuals,
        np.zeros(k),
        f"{label}: residual orthogonality"
    )

    sse = math.fsum(
        float(value) ** 2
        for value in residuals
    )

    mean = math.fsum(y) / n

    sst = math.fsum(
        (float(value) - mean) ** 2
        for value in y
    )

    require(
        sst > 0,
        f"{label}: zero response variance"
    )

    r2 = 1.0 - sse / sst

    adjusted_r2 = (
        1.0
        - (1.0 - r2)
        * (n - 1)
        / (n - k)
    )

    verify_numeric(
        [model.rsquared],
        [r2],
        f"{label}: R-squared"
    )

    verify_numeric(
        [model.rsquared_adj],
        [adjusted_r2],
        f"{label}: adjusted R-squared"
    )

    independent_hac = (
        independent_hac_covariance(
            design,
            residuals,
            hac_lags
        )
    )

    verify_numeric(
        robust.cov_params(),
        independent_hac,
        f"{label}: HAC covariance"
    )

    classical_cov = (
        np.linalg.inv(
            design.T @ design
        ) * sse / (n - k)
    )

    verify_numeric(
        model.cov_params(),
        classical_cov,
        f"{label}: classical covariance"
    )

    independent_se = np.sqrt(
        np.diag(independent_hac)
    )

    verify_numeric(
        robust.bse,
        independent_se,
        f"{label}: HAC standard errors"
    )

    require(
        (independent_se > 0).all(),
        f"{label}: nonpositive standard errors"
    )

    verify_numeric(
        model.params,
        robust.params,
        f"{label}: OLS-HAC parameter agreement"
    )

    t_values = (
        coefficients
        / independent_se
    )

    p_values = (
        2.0 * stats.t.sf(
            np.abs(t_values),
            df=n - k
        )
    )

    verify_numeric(
        robust.pvalues,
        p_values,
        f"{label}: HAC p-values"
    )

    critical = stats.t.ppf(
        1.0 - SIGNIFICANCE / 2.0,
        df=n - k
    )

    confidence = np.column_stack([
        coefficients - critical * independent_se,
        coefficients + critical * independent_se
    ])

    verify_numeric(
        robust.conf_int(
            alpha=SIGNIFICANCE
        ),
        confidence,
        f"{label}: HAC confidence intervals"
    )

    return residuals


# ============================================================
# JOINT HAC HYPOTHESIS TEST
#
# H0: selected regression coefficients equal zero.
# ============================================================

def joint_test(robust, indices, label):

    params = np.asarray(
        robust.params,
        dtype=float
    )

    covariance = np.asarray(
        robust.cov_params(),
        dtype=float
    )

    restrictions = np.eye(
        len(params)
    )[indices]

    difference = restrictions @ params

    restricted_covariance = (
        restrictions
        @ covariance
        @ restrictions.T
    )

    q = len(indices)

    require(
        np.linalg.matrix_rank(
            restricted_covariance
        ) == q,
        f"{label}: singular restriction covariance"
    )

    independent_f = float(
        difference
        @ np.linalg.solve(
            restricted_covariance,
            difference
        )
        / q
    )

    reference = robust.f_test(
        restrictions
    )

    f_statistic = float(
        np.asarray(
            reference.fvalue
        ).item()
    )

    p_value = float(
        np.asarray(
            reference.pvalue
        ).item()
    )

    independent_p = float(
        stats.f.sf(
            independent_f,
            q,
            robust.df_resid
        )
    )

    # Scale the F-statistic comparison because
    # large F values may have larger absolute roundoff.

    scale = max(
        1.0,
        abs(f_statistic)
    )

    verify_numeric(
        [f_statistic / scale],
        [independent_f / scale],
        f"{label}: normalized joint F"
    )

    verify_numeric(
        [p_value],
        [independent_p],
        f"{label}: joint test p-value"
    )

    require(
        0 <= p_value <= 1,
        f"{label}: invalid joint p-value"
    )

    return f_statistic, p_value


# ============================================================
# MULTICOLLINEARITY DIAGNOSTICS
# ============================================================

def calculate_vif(x, names, model_id):

    n, k = x.shape

    centered = x - x.mean(axis=0)

    std = x.std(
        axis=0,
        ddof=1
    )

    require(
        (std > 0).all(),
        f"{model_id}: constant factor"
    )

    standardized = centered / std

    correlation = (
        standardized.T
        @ standardized
        / (n - 1)
    )

    require(
        np.linalg.matrix_rank(correlation) == k,
        f"{model_id}: singular factor correlation"
    )

    vif_values = np.diag(
        np.linalg.inv(correlation)
    )

    records = []

    for i, factor in enumerate(names):

        target = standardized[:, i]

        others = np.delete(
            standardized,
            i,
            axis=1
        )

        coefficients = np.linalg.lstsq(
            others,
            target,
            rcond=None
        )[0]

        residual = (
            target
            - others @ coefficients
        )

        independent_vif = (
            np.sum(target ** 2)
            / np.sum(residual ** 2)
        )

        verify_numeric(
            [vif_values[i]],
            [independent_vif],
            f"{model_id}: VIF {factor}"
        )

        records.append(
            dict(
                model_id=model_id,
                factor=factor,
                vif=float(vif_values[i]),
                vif_above_5=int(
                    vif_values[i] > 5
                ),
                vif_above_10=int(
                    vif_values[i] > 10
                )
            )
        )

    condition = float(
        np.linalg.cond(standardized)
    )

    return (
        records,
        float(vif_values.max()),
        condition
    )


# ============================================================
# VERIFY IDENTICAL CAPM COMPARISON SAMPLE
# ============================================================

def match_capm(
    group,
    y,
    config,
    capm_models,
    capm_residuals
):

    ticker = group["ticker"].iloc[0]

    frequency = config["frequency"]

    capm_id = (
        f"{frequency}_{ticker}_FF_MARKET"
    )

    selected = capm_models.loc[
        capm_models["model_id"] == capm_id
    ]

    require(
        len(selected) == 1,
        f"Missing CAPM comparison: {capm_id}"
    )

    observations = capm_residuals.loc[
        capm_residuals["model_id"] == capm_id
    ].sort_values(
        "session_date"
    )

    require(
        observations["session_date"].tolist()
        == group["session_date"].tolist(),
        "CAPM and factor model sample dates differ"
    )

    verify_numeric(
        observations["observed_stock_excess"],
        y,
        f"{capm_id}: identical dependent variable"
    )

    if config["specification"] == "FF3":

        verify_numeric(
            observations["market_excess_return"],
            group["ff3_mkt_rf"],
            f"{capm_id}: identical market factor"
        )

    return selected.iloc[0]


# ============================================================
# ESTIMATE SINGLE FAMA-FRENCH MODEL
# ============================================================

def estimate_model(
    group,
    config,
    capm_models,
    capm_residuals
):

    ticker = group["ticker"].iloc[0]

    frequency = config["frequency"]

    specification = config["specification"]

    prefix = config["prefix"]

    annualization = config["annualization"]

    hac_lags = config["hac_lags"]

    factors = config["factors"]

    model_id = (
        f"{frequency}_{ticker}_{specification}"
    )

    factor_columns = [
        prefix + "_" + name
        for name in factors
    ]

    x = group[
        factor_columns
    ].to_numpy(dtype=float)

    y = group[
        "stock_excess_" + prefix
    ].to_numpy(dtype=float)

    rf = group[
        prefix + "_rf"
    ].to_numpy(dtype=float)

    n = len(y)

    design = np.column_stack([
        np.ones(n),
        x
    ])

    k = design.shape[1]

    require(
        np.linalg.matrix_rank(design) == k,
        f"{model_id}: rank deficiency"
    )

    require(
        n > k + hac_lags,
        "Insufficient regression observations"
    )

    # --------------------------------------------------------
    # OLS and Newey-West robust covariance.
    # --------------------------------------------------------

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

    residuals = verify_regression(
        design,
        y,
        model,
        robust,
        hac_lags,
        model_id
    )

    params = np.asarray(
        model.params,
        dtype=float
    )

    confidence = robust.conf_int(
        alpha=SIGNIFICANCE
    )

    # --------------------------------------------------------
    # Confirm comparison sample equals CAPM sample.
    # --------------------------------------------------------

    capm = match_capm(
        group,
        y,
        config,
        capm_models,
        capm_residuals
    )

    # --------------------------------------------------------
    # Joint significance of all slope coefficients.
    # --------------------------------------------------------

    joint_f, joint_p = joint_test(
        robust,
        list(range(1, k)),
        model_id + ": all factors"
    )

    # --------------------------------------------------------
    # Correctly nested additional-factor tests.
    #
    # FF3:
    #     H0: SMB = HML = 0
    #
    # FF5:
    #     H0: RMW = CMA = 0
    #     Restricted model uses FF5 source factors.
    # --------------------------------------------------------

    if specification == "FF3":

        restricted_design = design[:, :2]

        additional_indices = [2, 3]

        additional_names = "SMB,HML"

    else:

        restricted_design = design[:, :4]

        additional_indices = [4, 5]

        additional_names = "RMW,CMA"

    restricted = sm.OLS(
        y,
        restricted_design,
        missing="raise"
    ).fit()

    additional_f, additional_p = (
        joint_test(
            robust,
            additional_indices,
            model_id + ": additional factors"
        )
    )

    require(
        model.rsquared
        >= restricted.rsquared - TOLERANCE,
        "Nested-model R-squared decreased"
    )

    if specification == "FF3":

        verify_numeric(
            restricted.params,
            [
                capm["alpha"],
                capm["beta"]
            ],
            model_id + ": CAPM restricted coefficients"
        )

        verify_numeric(
            [restricted.rsquared],
            [capm["r_squared"]],
            model_id + ": CAPM restricted R2"
        )

    # --------------------------------------------------------
    # Residual diagnostics.
    # --------------------------------------------------------

    bp_lm, bp_p, bp_f, bp_fp = (
        het_breuschpagan(
            model.resid,
            design
        )
    )

    ljung_box = acorr_ljungbox(
        model.resid,
        lags=[hac_lags],
        return_df=True
    )

    ljung_stat = float(
        ljung_box["lb_stat"].iloc[-1]
    )

    ljung_p = float(
        ljung_box["lb_pvalue"].iloc[-1]
    )

    jb, jb_p, skew, kurtosis = (
        jarque_bera(model.resid)
    )

    dw = float(
        durbin_watson(model.resid)
    )

    vif_records, max_vif, condition = (
        calculate_vif(
            x,
            factors,
            model_id
        )
    )

    # --------------------------------------------------------
    # Explained and unexplained return variance.
    #
    # Factors may be correlated. We do not add
    # standalone factor variances without covariances.
    # --------------------------------------------------------

    factor_cov = np.cov(
        x,
        rowvar=False,
        ddof=1
    )

    betas = params[1:]

    systematic_variance = float(
        betas @ factor_cov @ betas
    )

    residual_variance = float(
        np.var(residuals, ddof=1)
    )

    total_variance = float(
        np.var(y, ddof=1)
    )

    verify_numeric(
        [total_variance],
        [
            systematic_variance
            + residual_variance
        ],
        model_id + ": variance decomposition"
    )

    explained_share = (
        systematic_variance
        / total_variance
    )

    verify_numeric(
        [explained_share],
        [model.rsquared],
        model_id + ": explained risk share"
    )

    # --------------------------------------------------------
    # Historical model-implied mean return.
    # --------------------------------------------------------

    mean_rf = float(np.mean(rf))

    mean_factors = x.mean(axis=0)

    implied = float(
        mean_rf
        + betas @ mean_factors
    )

    observed = float(
        group["stock_return"].mean()
    )

    verify_numeric(
        [observed - implied],
        [params[0]],
        model_id + ": alpha reconstruction"
    )

    # --------------------------------------------------------
    # Model-level results.
    # --------------------------------------------------------

    result = dict(
        model_id=model_id,

        ticker=ticker,

        frequency=frequency,

        specification=specification,

        observations=n,

        parameters=k,

        first_date=group["session_date"].iloc[0],

        last_date=group["session_date"].iloc[-1],

        annualization_factor=annualization,

        hac_lags=hac_lags,

        alpha=float(params[0]),

        annualized_alpha_arithmetic=float(
            params[0] * annualization
        ),

        alpha_hac_p=float(
            robust.pvalues[0]
        ),

        alpha_significant=int(
            robust.pvalues[0] < SIGNIFICANCE
        ),

        market_beta=float(params[1]),

        market_beta_hac_p=float(
            robust.pvalues[1]
        ),

        r_squared=float(model.rsquared),

        adjusted_r_squared=float(
            model.rsquared_adj
        ),

        rmse=float(
            np.sqrt(
                np.mean(residuals ** 2)
            )
        ),

        residual_standard_error=float(
            math.sqrt(model.mse_resid)
        ),

        aic=float(model.aic),

        bic=float(model.bic),

        log_likelihood=float(model.llf),

        joint_hac_f=joint_f,

        joint_hac_p=joint_p,

        additional_factors=additional_names,

        additional_factors_hac_f=additional_f,

        additional_factors_hac_p=additional_p,

        restricted_r_squared=float(
            restricted.rsquared
        ),

        nested_r_squared_gain=float(
            model.rsquared
            - restricted.rsquared
        ),

        max_vif=max_vif,

        standardized_condition_number=condition,

        total_excess_variance=total_variance,

        explained_variance=systematic_variance,

        residual_variance=residual_variance,

        explained_risk_share=explained_share,

        unexplained_risk_share=(
            residual_variance
            / total_variance
        ),

        annualized_explained_volatility=(
            math.sqrt(
                systematic_variance
                * annualization
            )
        ),

        annualized_residual_volatility=(
            math.sqrt(
                residual_variance
                * annualization
            )
        ),

        observed_mean_return=observed,

        model_implied_mean_return=implied,

        mean_risk_free_return=mean_rf,

        breusch_pagan_lm=float(bp_lm),

        breusch_pagan_p=float(bp_p),

        ljung_box_stat=ljung_stat,

        ljung_box_p=ljung_p,

        durbin_watson=dw,

        jarque_bera_stat=float(jb),

        jarque_bera_p=float(jb_p),

        residual_skewness=float(skew),

        residual_kurtosis=float(kurtosis),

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

    coefficient_records = []

    names = ["alpha"] + factors

    for j, name in enumerate(names):

        coefficient_records.append(
            dict(
                model_id=model_id,

                ticker=ticker,

                frequency=frequency,

                specification=specification,

                parameter=name,

                estimate=float(params[j]),

                classical_se=float(
                    model.bse[j]
                ),

                classical_t=float(
                    model.tvalues[j]
                ),

                classical_p=float(
                    model.pvalues[j]
                ),

                hac_se=float(
                    robust.bse[j]
                ),

                hac_t=float(
                    robust.tvalues[j]
                ),

                hac_p=float(
                    robust.pvalues[j]
                ),

                hac_ci_low=float(
                    confidence[j, 0]
                ),

                hac_ci_high=float(
                    confidence[j, 1]
                ),

                significant=int(
                    robust.pvalues[j]
                    < SIGNIFICANCE
                )
            )
        )

    # --------------------------------------------------------
    # Observation-level results.
    # --------------------------------------------------------

    residual_frame = pd.DataFrame(
        dict(
            model_id=model_id,

            ticker=ticker,

            frequency=frequency,

            specification=specification,

            session_date=group[
                "session_date"
            ].to_numpy(),

            stock_return=group[
                "stock_return"
            ].to_numpy(dtype=float),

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

    print(
        f"  {ticker:5s} | "
        f"{frequency:7s} | "
        f"{specification} | "
        f"R2={model.rsquared:.4f} | "
        f"Adj.R2={model.rsquared_adj:.4f} | PASS"
    )

    return (
        result,
        coefficient_records,
        residual_frame,
        vif_records
    )


# ============================================================
# MULTIPLE TESTING CORRECTION
#
# Separate families by frequency, specification
# and individual coefficient.
# ============================================================

def apply_fdr(models, coefficients):

    coefficients = coefficients.copy()

    coefficients["hac_p_fdr_bh"] = np.nan

    coefficients["significant_fdr_bh"] = 0

    families = 0

    groups = coefficients.groupby(
        [
            "frequency",
            "specification",
            "parameter"
        ]
    )

    for key, group in groups:

        require(
            len(group) == 10,
            "Incorrect FDR family size"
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
        families == 14,
        "Incorrect coefficient test family count"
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
            significant_fdr_bh="alpha_significant_fdr_bh"
        )
    )

    models = models.merge(
        alpha,
        on="model_id",
        validate="one_to_one"
    )

    return models, coefficients, families


# ============================================================
# MODEL COMPARISON
#
# All comparisons use identical response observations.
# Positive adjusted R2 difference favours the new model.
# Negative AIC/BIC differences favour the new model.
# ============================================================

def build_comparisons(
    models,
    capm_models,
    residuals
):

    records = []

    capm_lookup = capm_models.set_index(
        "model_id"
    )

    ff_lookup = models.set_index(
        "model_id"
    )

    def compare(current, baseline, comparison):

        require(
            current["observations"]
            == baseline["observations"],
            "Comparison sample size mismatch"
        )

        return dict(
            ticker=current["ticker"],

            frequency=current["frequency"],

            comparison=comparison,

            new_model=current["specification"],

            observations=int(
                current["observations"]
            ),

            baseline_r_squared=float(
                baseline["r_squared"]
            ),

            new_r_squared=float(
                current["r_squared"]
            ),

            r_squared_difference=float(
                current["r_squared"]
                - baseline["r_squared"]
            ),

            adjusted_r_squared_difference=float(
                current["adjusted_r_squared"]
                - baseline["adjusted_r_squared"]
            ),

            aic_difference=float(
                current["aic"]
                - baseline["aic"]
            ),

            bic_difference=float(
                current["bic"]
                - baseline["bic"]
            ),

            rmse_difference=float(
                current["rmse"]
                - baseline["rmse"]
            ),

            preferred_by_adjusted_r2=int(
                current["adjusted_r_squared"]
                > baseline["adjusted_r_squared"]
            ),

            preferred_by_aic=int(
                current["aic"]
                < baseline["aic"]
            ),

            preferred_by_bic=int(
                current["bic"]
                < baseline["bic"]
            )
        )

    for current in models.to_dict("records"):

        ticker = current["ticker"]

        frequency = current["frequency"]

        capm_id = (
            f"{frequency}_{ticker}_FF_MARKET"
        )

        capm = capm_lookup.loc[
            capm_id
        ]

        records.append(
            compare(
                current,
                capm,
                "FF_VS_CAPM_FF_MARKET"
            )
        )

        if current["specification"] == "FF5":

            ff3_id = (
                f"{frequency}_{ticker}_FF3"
            )

            ff3 = ff_lookup.loc[ff3_id]

            left = residuals.loc[
                residuals["model_id"] == ff3_id
            ].sort_values("session_date")

            right = residuals.loc[
                residuals["model_id"]
                == current["model_id"]
            ].sort_values("session_date")

            require(
                left["session_date"].tolist()
                == right["session_date"].tolist(),
                "FF3 and FF5 calendar mismatch"
            )

            verify_numeric(
                left["observed_stock_excess"],
                right["observed_stock_excess"],
                "FF3/FF5 response consistency"
            )

            records.append(
                compare(
                    current,
                    ff3,
                    "FF5_VS_FF3_NON_NESTED"
                )
            )

    return pd.DataFrame(records)


# ============================================================
# FINAL STRUCTURAL VALIDATION
# ============================================================

def validate_outputs(
    models,
    coefficients,
    residuals,
    vif,
    comparisons
):

    specifications = [
        (
            models,
            30,
            ["model_id"]
        ),
        (
            coefficients,
            140,
            ["model_id", "parameter"]
        ),
        (
            residuals,
            3460,
            ["model_id", "session_date"]
        ),
        (
            vif,
            110,
            ["model_id", "factor"]
        ),
        (
            comparisons,
            40,
            [
                "ticker",
                "frequency",
                "comparison",
                "new_model"
            ]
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
            f"Invalid numerical output: {keys}"
        )

    for config in CONFIGURATIONS:

        group = models.loc[
            models["frequency"].eq(
                config["frequency"]
            )
            & models["specification"].eq(
                config["specification"]
            )
        ]

        require(
            len(group) == 10,
            "Incorrect configuration count"
        )

        require(
            set(group["ticker"]) == set(TICKERS),
            "Missing companies"
        )

        require(
            group["observations"]
            .eq(config["model_count"]).all(),
            "Incorrect model sample count"
        )

    counts = residuals.groupby(
        "model_id"
    ).size().to_dict()

    for row in models.itertuples(index=False):

        require(
            counts[row.model_id]
            == row.observations,
            "Residual observation mismatch"
        )

    for column in [
        "alpha_hac_p",
        "alpha_hac_p_fdr_bh",
        "joint_hac_p",
        "additional_factors_hac_p",
        "breusch_pagan_p",
        "ljung_box_p",
        "jarque_bera_p"
    ]:

        require(
            models[column].between(0, 1).all(),
            f"Invalid p-value: {column}"
        )

    require(
        coefficients["hac_p"]
        .between(0, 1).all(),
        "Invalid coefficient p-values"
    )

    require(
        coefficients["hac_p_fdr_bh"]
        .between(0, 1).all(),
        "Invalid adjusted p-values"
    )

    require(
        (
            coefficients["hac_p_fdr_bh"]
            >= coefficients["hac_p"] - TOLERANCE
        ).all(),
        "Invalid FDR correction"
    )

    require(
        models["r_squared"]
        .between(-TOLERANCE, 1 + TOLERANCE)
        .all(),
        "Invalid R-squared"
    )

    verify_numeric(
        models["explained_risk_share"]
        + models["unexplained_risk_share"],
        np.ones(len(models)),
        "Risk variance share identity"
    )

    require(
        (vif["vif"] >= 1.0 - TOLERANCE).all(),
        "Invalid VIF values"
    )

    print("Final factor model structure: PASS")


# ============================================================
# TERMINAL PREVIEWS
# ============================================================

def print_model_preview(
    models,
    coefficients,
    frequency,
    specification
):

    print(
        f"\n{frequency.upper()} "
        f"FAMA-FRENCH {specification}"
    )

    selected = models.loc[
        models["frequency"].eq(frequency)
        & models["specification"].eq(specification)
    ].copy()

    parameters = coefficients.loc[
        coefficients["frequency"].eq(frequency)
        & coefficients["specification"].eq(
            specification
        )
    ]

    pivot = parameters.pivot(
        index="model_id",
        columns="parameter",
        values="estimate"
    )

    factors = [
        "mkt_rf",
        "smb",
        "hml"
    ]

    if specification == "FF5":

        factors += [
            "rmw",
            "cma"
        ]

    preview = selected.merge(
        pivot[factors],
        left_on="model_id",
        right_index=True,
        validate="one_to_one"
    )

    preview = preview[
        [
            "ticker",
            *factors,
            "adjusted_r_squared",
            "alpha_hac_p_fdr_bh",
            "additional_factors_hac_p"
        ]
    ].sort_values(
        "adjusted_r_squared",
        ascending=False
    )

    preview.columns = [
        "Ticker",
        *[name.upper() for name in factors],
        "Adj.R2",
        "Alpha FDR",
        "Extra factors p"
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
        "FAMA-FRENCH FACTOR MODEL ESTIMATION",
        flush=True
    )

    print("=" * 75, flush=True)

    # --------------------------------------------------------
    # 01. Verify approved sources.
    # --------------------------------------------------------

    print("\n01 | VERIFY SOURCE AUDITS")

    capm_models, capm_residuals = (
        verify_sources()
    )

    # --------------------------------------------------------
    # 02. Estimate models.
    # --------------------------------------------------------

    all_models = []

    all_coefficients = []

    all_residuals = []

    all_vif = []

    for config in CONFIGURATIONS:

        print(
            "\n02 | ESTIMATE "
            + config["frequency"].upper()
            + " "
            + config["specification"]
        )

        sample = load_sample(config)

        for ticker, group in sample.groupby(
            "ticker"
        ):

            group = group.sort_values(
                "session_date"
            ).reset_index(drop=True)

            result, coefficients, residuals, vif = (
                estimate_model(
                    group,
                    config,
                    capm_models,
                    capm_residuals
                )
            )

            all_models.append(result)

            all_coefficients.extend(
                coefficients
            )

            all_residuals.append(
                residuals
            )

            all_vif.extend(vif)

    models = pd.DataFrame(all_models)

    coefficients = pd.DataFrame(
        all_coefficients
    )

    residuals = pd.concat(
        all_residuals,
        ignore_index=True
    )

    vif = pd.DataFrame(all_vif)

    # --------------------------------------------------------
    # 03. Multiple testing correction.
    # --------------------------------------------------------

    print("\n03 | MULTIPLE TESTING CORRECTION")

    models, coefficients, families = (
        apply_fdr(
            models,
            coefficients
        )
    )

    print(
        f"Coefficient test families: {families}/14"
    )

    # --------------------------------------------------------
    # 04. Compare factor specifications.
    # --------------------------------------------------------

    print("\n04 | COMPARE FACTOR MODELS")

    comparisons = build_comparisons(
        models,
        capm_models,
        residuals
    )

    validate_outputs(
        models,
        coefficients,
        residuals,
        vif,
        comparisons
    )

    # --------------------------------------------------------
    # 05. Methodological limitations.
    # --------------------------------------------------------

    warn(
        "October 2026 factors are unavailable "
        "in the frozen source dataset."
    )

    warn(
        "Monthly factor models use only "
        "59 observations per company."
    )

    warn(
        "Daily and monthly coefficients are "
        "estimated over different horizons."
    )

    warn(
        "FF3 and FF5 source factors have "
        "different constructions."
    )

    warn(
        "Original FF3 and FF5 are compared "
        "as non-nested specifications."
    )

    warn(
        "The FF5 additional-factor test uses "
        "a restricted model constructed "
        "from FF5 source factors."
    )

    warn(
        "HAC inference uses predefined "
        "daily and monthly lag lengths."
    )

    warn(
        "HAC inference is approximate "
        "in finite samples."
    )

    warn(
        "FDR corrections are applied within "
        "coefficient-specific hypothesis families."
    )

    warn(
        "Cross-company and cross-model dependence "
        "limits multiple-testing interpretation."
    )

    warn(
        "VIF thresholds of 5 and 10 "
        "are diagnostic conventions."
    )

    warn(
        "Model comparison is in-sample, "
        "not out-of-sample predictive validation."
    )

    warn(
        "Additional-factor joint tests and "
        "residual diagnostic tests retain raw p-values."
    )

    # --------------------------------------------------------
    # 06. Save and verify results.
    # --------------------------------------------------------

    print("\n05 | SAVE AND VERIFY RESULTS")

    datasets = [
        (MODEL_OUTPUT, models),
        (COEFFICIENT_OUTPUT, coefficients),
        (RESIDUAL_OUTPUT, residuals),
        (VIF_OUTPUT, vif),
        (COMPARISON_OUTPUT, comparisons)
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
    # 07. Statistical summary.
    # --------------------------------------------------------

    summary = dict(
        significant_alphas=int(
            models["alpha_significant"].sum()
        ),

        significant_alphas_fdr=int(
            models[
                "alpha_significant_fdr_bh"
            ].sum()
        ),

        significant_coefficients=int(
            coefficients["significant"].sum()
        ),

        significant_coefficients_fdr=int(
            coefficients[
                "significant_fdr_bh"
            ].sum()
        ),

        significant_joint_factor_models=int(
            (
                models["joint_hac_p"]
                < SIGNIFICANCE
            ).sum()
        ),

        significant_additional_factor_models=int(
            (
                models["additional_factors_hac_p"]
                < SIGNIFICANCE
            ).sum()
        ),

        models_with_vif_above_5=int(
            (models["max_vif"] > 5).sum()
        ),

        models_with_vif_above_10=int(
            (models["max_vif"] > 10).sum()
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
            models[
                "normality_rejected"
            ].sum()
        )
    )

    comparison_summary = []

    for (
        frequency,
        new_model,
        comparison
    ), group in comparisons.groupby(
        [
            "frequency",
            "new_model",
            "comparison"
        ]
    ):

        comparison_summary.append(
            dict(
                frequency=frequency,

                new_model=new_model,

                comparison=comparison,

                companies=len(group),

                improved_adjusted_r2=int(
                    group[
                        "preferred_by_adjusted_r2"
                    ].sum()
                ),

                improved_aic=int(
                    group[
                        "preferred_by_aic"
                    ].sum()
                ),

                improved_bic=int(
                    group[
                        "preferred_by_bic"
                    ].sum()
                ),

                mean_adjusted_r2_difference=float(
                    group[
                        "adjusted_r_squared_difference"
                    ].mean()
                )
            )
        )

    # --------------------------------------------------------
    # 08. Save central audit.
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

        capm_audit_sha256=sha256(
            CAPM_AUDIT
        ),

        companies=10,

        total_models=len(models),

        daily_ff3_models=10,

        monthly_ff3_models=10,

        monthly_ff5_models=10,

        auxiliary_restricted_models=30,

        daily_observations_per_model=228,

        monthly_observations_per_model=59,

        coefficient_rows=len(coefficients),

        residual_rows=len(residuals),

        vif_rows=len(vif),

        comparison_rows=len(comparisons),

        covariance_estimator="HAC Newey-West",

        hac_kernel="Bartlett",

        hac_small_sample_correction=True,

        hac_use_t_distribution=True,

        hac_lags=dict(
            daily=4,
            monthly=3
        ),

        multiple_testing_method=(
            "Benjamini-Hochberg"
        ),

        multiple_testing_families=families,

        statistical_summary=summary,

        comparison_summary=comparison_summary,

        numerical_checks=len(NUMERICAL_ERRORS),

        max_absolute_numerical_error=(
            maximum_error
        ),

        csv_readback_checks=len(saved_errors),

        max_csv_roundtrip_error=max(saved_errors),

        duplicate_keys=0,

        error_count=0,

        warning_count=len(WARNINGS),

        warnings=WARNINGS,

        source_sha256=SOURCE_HASHES,

        output_sha256=dict(
            (
                relative(path),
                sha256(path)
            )
            for path, frame in datasets
        ),

        methodological_notes=[
            "FF3 and FF5 estimated separately for each company.",
            "Daily FF3 is a supplementary robustness specification.",
            "All regressions include an intercept.",
            "OLS independently verified using least squares.",
            "HAC covariance independently reconstructed.",
            "Joint hypothesis p-values independently checked.",
            "Joint F-statistic errors are normalized by magnitude.",
            "FF3 and FF5 retain their original source factor definitions.",
            "Original FF3 and FF5 are not treated as nested.",
            "FF5 additional-factor testing uses its own restricted design.",
            "CAPM comparisons use identical dependent observations.",
            "FF3 and FF5 comparison responses are independently checked.",
            "VIF is verified using auxiliary regressions.",
            "Explained variance includes covariance between factors.",
            "Annualized alpha uses arithmetic scaling.",
            "FDR correction covers individual coefficient tests.",
            "Joint additional-factor tests remain unadjusted.",
            "No missing observations were imputed.",
            "Results are historical explanatory estimates."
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
    # 09. Display actual estimation results.
    # --------------------------------------------------------

    print_model_preview(
        models,
        coefficients,
        "daily",
        "FF3"
    )

    print_model_preview(
        models,
        coefficients,
        "monthly",
        "FF3"
    )

    print_model_preview(
        models,
        coefficients,
        "monthly",
        "FF5"
    )

    print("\nFACTOR MODEL COMPARISON SUMMARY")

    for item in comparison_summary:

        print(
            f"{item['frequency']} | "
            f"{item['new_model']} | "
            f"{item['comparison']}"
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
    # 10. Final terminal summary.
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("FAMA-FRENCH ESTIMATION SUMMARY")

    print("=" * 75)

    print("Companies: 10/10")

    print(
        f"Verified source files: "
        f"{len(SOURCE_HASHES)}/4"
    )

    print("Daily FF3 models: 10/10")
    print("Monthly FF3 models: 10/10")
    print("Monthly FF5 models: 10/10")

    print(
        f"Total factor models: {len(models)}/30"
    )

    print("Auxiliary restricted regressions: 30")

    print("Daily observations per model: 228")
    print("Monthly observations per model: 59")

    print(
        f"Coefficient records: "
        f"{len(coefficients)}/140"
    )

    print(
        f"Regression observation records: "
        f"{len(residuals)}/3460"
    )

    print(
        f"VIF records: {len(vif)}/110"
    )

    print(
        f"Model comparison records: "
        f"{len(comparisons)}/40"
    )

    print("-" * 75)

    print("Independent OLS verification: PASS")
    print("Independent HAC verification: PASS")
    print("Joint hypothesis verification: PASS")
    print("CAPM sample consistency: PASS")
    print("Risk variance decomposition: PASS")
    print("Alpha reconstruction: PASS")
    print("VIF verification: PASS")

    print(
        f"Multiple testing families: "
        f"{families}/14"
    )

    print("-" * 75)

    for name, count in summary.items():

        denominator = (
            140
            if name in (
                "significant_coefficients",
                "significant_coefficients_fdr"
            )
            else 30
        )

        print(
            f"{name}: {count}/{denominator}"
        )

    print("-" * 75)

    print(
        f"Numerical checks: "
        f"{len(NUMERICAL_ERRORS)}"
    )

    print(
        f"CSV read-back checks: "
        f"{len(saved_errors)}/5"
    )

    print(
        f"Maximum CSV round-trip error: "
        f"{max(saved_errors):.3e}"
    )

    print(
        f"Maximum numerical error: "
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
            f"\nFAMA-FRENCH ESTIMATION FAILED: {error}",
            flush=True
        )

        raise
