
import math
import runpy
import itertools

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels
import statsmodels.api as sm

from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

CUTOFF = "2026-10-31"
TOLERANCE = 1e-12
SIGNIFICANCE = 0.05

PERMUTATION_BATCH = 32768
PERMUTATION_TOLERANCE = 1e-12

TICKERS = sorted([
    "AAPL", "JPM", "XOM", "JNJ", "WMT",
    "AMZN", "CAT", "GOOGL", "NEE", "NEM"
])

MONTHS = pd.period_range(
    "2021-11",
    "2026-10",
    freq="M"
).astype(str).tolist()

FINAL_AUDIT = (
    RESULTS / "final_analytical_data_audit.json"
)

EVENT_AUDIT = RESULTS / "event_study_audit.json"

ESG_INPUT = PROCESSED / "esg_cross_section.csv"

MARKET_INPUT = (
    PROCESSED / "market_returns_monthly.csv"
)

COMPANY_OUTPUT = RESULTS / "esg_company_results.csv"

CORRELATION_OUTPUT = RESULTS / "esg_correlation_results.csv"

REGRESSION_OUTPUT = RESULTS / "esg_regression_results.csv"

COEFFICIENT_OUTPUT = RESULTS / "esg_regression_coefficients.csv"

INFLUENCE_OUTPUT = RESULTS / "esg_influence_diagnostics.csv"

LOO_OUTPUT = RESULTS / "esg_leave_one_out.csv"

AUDIT_OUTPUT = RESULTS / "esg_analysis_audit.json"

WARNINGS = []
SOURCE_HASHES = dict()


# ============================================================
# REUSE VERIFIED NUMERICAL UTILITIES
# ============================================================

previous = runpy.run_path(
    str(
        ROOT / "scripts/26_estimate_var_es.py"
    )
)

require = previous["require"]
sha256 = previous["sha256"]
relative = previous["relative"]
read_json = previous["read_json"]
write_json = previous["write_json"]

verify_numeric = previous["verify_numeric"]
compare_scaled = previous["compare_scaled"]
save_verified_csv = previous["save_verified_csv"]

NUMERICAL_ERRORS = previous["NUMERICAL_ERRORS"]


def warn(message):

    WARNINGS.append(message)

    print(
        f"WARNING: {message}",
        flush=True
    )


# ============================================================
# VERIFY APPROVED DATA SOURCES
# ============================================================

def verify_sources():

    final = read_json(FINAL_AUDIT)
    event = read_json(EVENT_AUDIT)

    accepted = (
        "PASS",
        "PASS_WITH_WARNINGS",
        "PASS_WITH_LIMITATIONS"
    )

    for label, audit in [
        ("Final analytical audit", final),
        ("Event Study audit", event)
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
        final["ready_for_model_estimation"] is True,
        "Analytical data not approved"
    )

    require(
        event["parent_audit_sha256"]
        == sha256(FINAL_AUDIT),
        "Event Study parent audit mismatch"
    )

    require(
        event["total_models"] == 20
        and event["car_rows"] == 80,
        "Event Study coverage mismatch"
    )

    hashes = final["verified_file_sha256"]

    for path in [ESG_INPUT, MARKET_INPUT]:

        key = relative(path)

        require(
            path.is_file(),
            f"Missing analytical source: {key}"
        )

        require(
            key in hashes,
            f"Unapproved analytical source: {key}"
        )

        actual = sha256(path)

        require(
            actual == hashes[key],
            f"Source SHA-256 mismatch: {key}"
        )

        SOURCE_HASHES[key] = actual

    print("Final analytical audit: PASS")
    print("Event Study audit: PASS")
    print("ESG and market source SHA-256: 2/2")


# ============================================================
# LOAD AND VALIDATE ESG CROSS-SECTION
# ============================================================

def load_esg_data():

    frame = pd.read_csv(
        ESG_INPUT,
        encoding="utf-8-sig"
    )

    required = [
        "ticker",
        "esg_risk_score",
        "mean_monthly_return"
    ]

    require(
        set(required) <= set(frame.columns),
        "Required ESG columns missing"
    )

    require(
        len(frame) == 10,
        "Expected ten ESG observations"
    )

    require(
        set(frame["ticker"]) == set(TICKERS),
        "ESG company coverage mismatch"
    )

    require(
        not frame["ticker"].duplicated().any(),
        "Duplicate ESG company"
    )

    require(
        not frame[required].isna().any().any(),
        "Missing required ESG values"
    )

    for column in [
        "esg_risk_score",
        "mean_monthly_return"
    ]:

        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise"
        )

        require(
            np.isfinite(frame[column]).all(),
            f"Nonfinite ESG value: {column}"
        )

    require(
        (frame["esg_risk_score"] >= 0).all(),
        "Negative ESG risk score"
    )

    require(
        frame["esg_risk_score"].nunique() > 1,
        "Constant ESG risk scores"
    )

    if "monthly_observations" in frame.columns:

        require(
            frame["monthly_observations"].eq(60).all(),
            "Invalid ESG monthly coverage"
        )

    frame = frame.sort_values(
        "ticker"
    ).reset_index(drop=True)

    print("ESG companies: 10/10")
    print("Cross-sectional statistical sample: 10")

    return frame


# ============================================================
# INDEPENDENT MONTHLY RETURN RECONSTRUCTION
# ============================================================

def reconstruct_company_returns(esg):

    market = pd.read_csv(
        MARKET_INPUT,
        encoding="utf-8-sig"
    )

    required = [
        "ticker",
        "month",
        "stock_return"
    ]

    require(
        set(required) <= set(market.columns),
        "Required monthly market columns missing"
    )

    require(
        len(market) == 600,
        "Expected 600 monthly observations"
    )

    require(
        set(market["ticker"]) == set(TICKERS),
        "Market company coverage mismatch"
    )

    require(
        not market.duplicated(
            ["ticker", "month"]
        ).any(),
        "Duplicate company-month observations"
    )

    require(
        not market[required].isna().any().any(),
        "Missing monthly market observations"
    )

    market["stock_return"] = pd.to_numeric(
        market["stock_return"],
        errors="raise"
    )

    require(
        np.isfinite(
            market["stock_return"]
        ).all(),
        "Nonfinite monthly returns"
    )

    require(
        (market["stock_return"] > -1).all(),
        "Invalid monthly return"
    )

    market = market.sort_values(
        ["ticker", "month"]
    ).reset_index(drop=True)

    esg_lookup = esg.set_index("ticker")

    records = []

    for ticker, group in market.groupby("ticker"):

        require(
            len(group) == 60,
            f"{ticker}: monthly count mismatch"
        )

        require(
            group["month"].tolist() == MONTHS,
            f"{ticker}: monthly calendar mismatch"
        )

        r = group["stock_return"].to_numpy(
            dtype=float
        )

        arithmetic = float(np.mean(r))

        independent_mean = math.fsum(r) / 60

        verify_numeric(
            [arithmetic],
            [independent_mean],
            ticker + ": arithmetic mean"
        )

        verify_numeric(
            [arithmetic],
            [
                esg_lookup.loc[
                    ticker,
                    "mean_monthly_return"
                ]
            ],
            ticker + ": approved ESG mean return"
        )

        cumulative = float(
            np.prod(1.0 + r) - 1.0
        )

        log_total = math.fsum(
            np.log1p(r)
        )

        independent_cumulative = math.expm1(
            log_total
        )

        verify_numeric(
            [cumulative],
            [independent_cumulative],
            ticker + ": cumulative return"
        )

        geometric = math.expm1(
            log_total / 60
        )

        verify_numeric(
            [geometric],
            [
                (1.0 + cumulative)
                ** (1.0 / 60.0) - 1.0
            ],
            ticker + ": geometric mean"
        )

        for source_column, value in [
            ("geometric_monthly_return", geometric),
            ("cumulative_60_month_return", cumulative)
        ]:

            if source_column in esg.columns:

                verify_numeric(
                    [value],
                    [
                        esg_lookup.loc[
                            ticker,
                            source_column
                        ]
                    ],
                    ticker + ": " + source_column
                )

        volatility = float(
            np.std(r, ddof=1)
        )

        require(
            volatility > 0,
            f"{ticker}: invalid volatility"
        )

        records.append(
            dict(
                ticker=ticker,

                esg_risk_score=float(
                    esg_lookup.loc[
                        ticker,
                        "esg_risk_score"
                    ]
                ),

                monthly_observations=60,

                first_month=MONTHS[0],

                last_month=MONTHS[-1],

                mean_monthly_return=arithmetic,

                geometric_monthly_return=geometric,

                cumulative_60_month_return=cumulative,

                monthly_volatility=volatility,

                annualized_volatility=(
                    volatility * math.sqrt(12.0)
                ),

                annualized_geometric_return=(
                    math.expm1(log_total / 5.0)
                ),

                positive_month_share=float(
                    np.mean(r > 0)
                ),

                retrospective_esg_analysis=1,

                historical_rating_date_verified=0
            )
        )

    companies = pd.DataFrame(records)

    companies["esg_quality_rank"] = (
        companies["esg_risk_score"]
        .rank(
            method="average",
            ascending=True
        )
    )

    companies["return_performance_rank"] = (
        companies["mean_monthly_return"]
        .rank(
            method="average",
            ascending=False
        )
    )

    require(
        len(companies) == 10,
        "Incomplete ESG cross-section"
    )

    require(
        companies["monthly_observations"].sum() == 600,
        "Incorrect underlying return count"
    )

    print("Underlying monthly returns: 600/600")
    print("Independent company mean returns: 10/10")
    print("Geometric and cumulative returns: PASS")

    return companies


# ============================================================
# NORMALIZED CORRELATION VECTORS
# ============================================================

def normalized_vector(values):

    values = np.asarray(
        values,
        dtype=float
    )

    centered = values - values.mean()

    norm = np.linalg.norm(centered)

    require(
        norm > 0,
        "Correlation requires nonconstant observations"
    )

    return centered / norm


# ============================================================
# INDEPENDENT CORRELATION VERIFICATION
# ============================================================

def calculate_correlations(x, y, label):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    require(
        len(x) == len(y) and len(x) >= 3,
        "Invalid correlation sample"
    )

    pearson = stats.pearsonr(x, y)

    spearman = stats.spearmanr(x, y)

    kendall = stats.kendalltau(
        x,
        y,
        variant="b",
        method="auto"
    )

    independent_pearson = float(
        normalized_vector(x)
        @ normalized_vector(y)
    )

    x_rank = stats.rankdata(
        x,
        method="average"
    )

    y_rank = stats.rankdata(
        y,
        method="average"
    )

    independent_spearman = float(
        normalized_vector(x_rank)
        @ normalized_vector(y_rank)
    )

    verify_numeric(
        [pearson.statistic],
        [independent_pearson],
        label + ": Pearson correlation"
    )

    verify_numeric(
        [spearman.statistic],
        [independent_spearman],
        label + ": Spearman correlation"
    )

    # Independent Kendall tau-b using all observation pairs.

    first, second = np.triu_indices(
        len(x),
        k=1
    )

    sx = np.sign(
        x[first] - x[second]
    )

    sy = np.sign(
        y[first] - y[second]
    )

    concordance = float(
        np.sum(sx * sy)
    )

    denominator = math.sqrt(
        np.count_nonzero(sx)
        * np.count_nonzero(sy)
    )

    require(
        denominator > 0,
        "Invalid Kendall denominator"
    )

    independent_kendall = (
        concordance / denominator
    )

    verify_numeric(
        [kendall.statistic],
        [independent_kendall],
        label + ": Kendall tau-b"
    )

    return dict(
        pearson=float(pearson.statistic),
        pearson_standard_p=float(pearson.pvalue),

        spearman=float(spearman.statistic),
        spearman_standard_p=float(spearman.pvalue),

        kendall=float(kendall.statistic),
        kendall_standard_p=float(kendall.pvalue)
    )


# ============================================================
# EXACT PERMUTATION TEST
#
# Permute company-return assignments.
# ESG values remain fixed.
#
# Pearson and Spearman are tested simultaneously.
# Every one of n! permutations is evaluated.
# No Monte Carlo approximation is used.
# ============================================================

def exact_permutation_test(x, y, label):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    n = len(x)

    require(
        len(y) == n and 3 <= n <= 10,
        "Unsupported exact permutation sample"
    )

    xp = normalized_vector(x)
    yp = normalized_vector(y)

    xs = normalized_vector(
        stats.rankdata(x, method="average")
    )

    ys = normalized_vector(
        stats.rankdata(y, method="average")
    )

    observed_pearson = float(xp @ yp)
    observed_spearman = float(xs @ ys)

    counts = dict(
        pearson_two_sided=0,
        pearson_less=0,

        spearman_two_sided=0,
        spearman_less=0
    )

    total = 0

    pearson_sum = 0.0
    spearman_sum = 0.0

    iterator = itertools.permutations(
        range(n)
    )

    while True:

        block = list(
            itertools.islice(
                iterator,
                PERMUTATION_BATCH
            )
        )

        if not block:
            break

        indices = np.asarray(
            block,
            dtype=np.intp
        )

        pearson_values = np.einsum(
            "ij,j->i",
            yp[indices],
            xp
        )

        spearman_values = np.einsum(
            "ij,j->i",
            ys[indices],
            xs
        )

        eps = PERMUTATION_TOLERANCE

        counts["pearson_two_sided"] += int(
            np.count_nonzero(
                np.abs(pearson_values)
                >= abs(observed_pearson) - eps
            )
        )

        counts["pearson_less"] += int(
            np.count_nonzero(
                pearson_values
                <= observed_pearson + eps
            )
        )

        counts["spearman_two_sided"] += int(
            np.count_nonzero(
                np.abs(spearman_values)
                >= abs(observed_spearman) - eps
            )
        )

        counts["spearman_less"] += int(
            np.count_nonzero(
                spearman_values
                <= observed_spearman + eps
            )
        )

        pearson_sum += float(
            pearson_values.sum()
        )

        spearman_sum += float(
            spearman_values.sum()
        )

        total += len(block)

    expected = math.factorial(n)

    require(
        total == expected,
        "Incomplete exact permutation enumeration"
    )

    # Across all permutations, the mean correlation
    # must equal zero under the permutation distribution.

    verify_numeric(
        [pearson_sum / total],
        [0.0],
        label + ": Pearson permutation mean"
    )

    verify_numeric(
        [spearman_sum / total],
        [0.0],
        label + ": Spearman permutation mean"
    )

    probabilities = dict(
        (key, value / total)
        for key, value in counts.items()
    )

    require(
        all(
            0 < value <= 1
            for value in probabilities.values()
        ),
        "Invalid exact permutation probability"
    )

    print(
        f"{label}: {total:,}/{expected:,} "
        "exact permutations | PASS",
        flush=True
    )

    return dict(
        permutations=total,

        observed_pearson=observed_pearson,

        observed_spearman=observed_spearman,

        **probabilities
    )


# ============================================================
# EXACT PERMUTATION ALGORITHM SELF-TEST
# ============================================================

def permutation_self_test():

    x = np.arange(
        5,
        dtype=float
    )

    y = x[::-1]

    result = exact_permutation_test(
        x,
        y,
        "Permutation self-test"
    )

    expected_two_sided = (
        2.0 / math.factorial(5)
    )

    expected_one_sided = (
        1.0 / math.factorial(5)
    )

    verify_numeric(
        [
            result["pearson_two_sided"],
            result["spearman_two_sided"]
        ],
        [
            expected_two_sided,
            expected_two_sided
        ],
        "Exact perfect-correlation two-sided test"
    )

    verify_numeric(
        [
            result["pearson_less"],
            result["spearman_less"]
        ],
        [
            expected_one_sided,
            expected_one_sided
        ],
        "Exact perfect-correlation one-sided test"
    )


# ============================================================
# CORRELATION SPECIFICATIONS
#
# Primary:
#   All companies, arithmetic mean monthly return.
#
# Sensitivity 1:
#   All companies, geometric monthly return.
#
# Sensitivity 2:
#   Exclude XOM, arithmetic mean monthly return.
#
# Sensitivity 3:
#   Exclude XOM, geometric monthly return.
# ============================================================

def build_samples(companies):

    without_xom = companies.loc[
        companies["ticker"].ne("XOM")
    ].copy().reset_index(drop=True)

    return [
        (
            "PRIMARY_ALL_ARITHMETIC",
            companies,
            "mean_monthly_return"
        ),
        (
            "ALL_GEOMETRIC",
            companies,
            "geometric_monthly_return"
        ),
        (
            "EXCLUDE_XOM_ARITHMETIC",
            without_xom,
            "mean_monthly_return"
        ),
        (
            "EXCLUDE_XOM_GEOMETRIC",
            without_xom,
            "geometric_monthly_return"
        )
    ]


def build_correlation_results(samples):

    records = []

    permutation_counts = dict()

    for specification, frame, response in samples:

        x = frame["esg_risk_score"].to_numpy(
            dtype=float
        )

        y = frame[response].to_numpy(
            dtype=float
        )

        correlations = calculate_correlations(
            x,
            y,
            specification
        )

        exact = exact_permutation_test(
            x,
            y,
            specification
        )

        permutation_counts[specification] = (
            exact["permutations"]
        )

        for method in [
            "pearson",
            "spearman"
        ]:

            verify_numeric(
                [correlations[method]],
                [
                    exact[
                        "observed_" + method
                    ]
                ],
                specification + ": observed correlation"
            )

        for method in [
            "pearson",
            "spearman",
            "kendall"
        ]:

            estimate = correlations[method]

            if method == "kendall":

                exact_available = 0

                exact_two_sided = np.nan

                exact_less = np.nan

                primary_p = correlations[
                    method + "_standard_p"
                ]

                inference_method = (
                    "SCIPY_KENDALL_AUTO"
                )

            else:

                exact_available = 1

                exact_two_sided = exact[
                    method + "_two_sided"
                ]

                exact_less = exact[
                    method + "_less"
                ]

                primary_p = exact_two_sided

                inference_method = (
                    "EXACT_PERMUTATION"
                )

            records.append(
                dict(
                    specification=specification,

                    response=response,

                    method=method.upper(),

                    observations=len(frame),

                    correlation=estimate,

                    standard_p_value=(
                        correlations[
                            method + "_standard_p"
                        ]
                    ),

                    exact_permutation_available=(
                        exact_available
                    ),

                    permutations=(
                        exact["permutations"]
                        if exact_available
                        else 0
                    ),

                    exact_two_sided_p=exact_two_sided,

                    exact_negative_alternative_p=(
                        exact_less
                    ),

                    reported_p_value=primary_p,

                    inference_method=inference_method,

                    primary_hypothesis=int(
                        specification
                        == "PRIMARY_ALL_ARITHMETIC"
                        and method == "spearman"
                    ),

                    significant_two_sided=int(
                        primary_p < SIGNIFICANCE
                    ),

                    negative_relationship=int(
                        estimate < 0
                    ),

                    significant_negative_relationship=int(
                        estimate < 0
                        and primary_p < SIGNIFICANCE
                    )
                )
            )

    return (
        pd.DataFrame(records),
        permutation_counts
    )


# ============================================================
# OLS WITH HC3 ROBUST COVARIANCE
#
# Independent closed-form slope and intercept.
# Independent HC3 sandwich covariance.
# ============================================================

def fit_esg_regression(
    frame,
    response,
    specification
):

    x = frame["esg_risk_score"].to_numpy(
        dtype=float
    )

    y = frame[response].to_numpy(
        dtype=float
    )

    n = len(y)

    design = np.column_stack([
        np.ones(n),
        x
    ])

    require(
        np.linalg.matrix_rank(design) == 2,
        "Singular ESG regression design"
    )

    model = sm.OLS(
        y,
        design,
        missing="raise"
    ).fit()

    robust = model.get_robustcov_results(
        cov_type="HC3",
        use_t=True
    )

    x_mean = math.fsum(x) / n
    y_mean = math.fsum(y) / n

    beta = (
        math.fsum(
            (float(a) - x_mean)
            * (float(b) - y_mean)
            for a, b in zip(x, y)
        )
        / math.fsum(
            (float(a) - x_mean) ** 2
            for a in x
        )
    )

    alpha = y_mean - beta * x_mean

    parameters = np.asarray([
        alpha,
        beta
    ])

    verify_numeric(
        model.params,
        parameters,
        specification + ": closed-form OLS"
    )

    fitted = design @ parameters

    residuals = y - fitted

    verify_numeric(
        model.fittedvalues,
        fitted,
        specification + ": fitted values"
    )

    verify_numeric(
        model.resid,
        residuals,
        specification + ": residuals"
    )

    # QR decomposition avoids inversion of X'X.

    q, r = np.linalg.qr(
        design,
        mode="reduced"
    )

    influence_matrix = np.linalg.solve(
        r,
        q.T
    )

    leverage = np.sum(
        q ** 2,
        axis=1
    )

    require(
        (leverage < 1.0).all(),
        "Invalid regression leverage"
    )

    adjusted_residuals = (
        residuals / (1.0 - leverage)
    )

    weighted_influence = (
        influence_matrix
        * adjusted_residuals[None, :]
    )

    independent_hc3 = (
        weighted_influence
        @ weighted_influence.T
    )

    verify_numeric(
        robust.cov_params(),
        independent_hc3,
        specification + ": independent HC3"
    )

    se = np.sqrt(
        np.diag(independent_hc3)
    )

    require(
        (se > 0).all(),
        "Invalid HC3 standard errors"
    )

    verify_numeric(
        robust.bse,
        se,
        specification + ": HC3 standard errors"
    )

    t_values = parameters / se

    p_values = 2.0 * stats.t.sf(
        np.abs(t_values),
        df=n - 2
    )

    verify_numeric(
        robust.pvalues,
        p_values,
        specification + ": HC3 p-values"
    )

    critical = stats.t.ppf(
        1.0 - SIGNIFICANCE / 2.0,
        df=n - 2
    )

    confidence = np.column_stack([
        parameters - critical * se,

        parameters + critical * se
    ])

    verify_numeric(
        robust.conf_int(
            alpha=SIGNIFICANCE
        ),
        confidence,
        specification + ": HC3 confidence intervals"
    )

    correlation = float(
        stats.pearsonr(x, y).statistic
    )

    verify_numeric(
        [model.rsquared],
        [correlation ** 2],
        specification + ": R-squared identity"
    )

    # --------------------------------------------------------
    # Influence diagnostics.
    # --------------------------------------------------------

    influence = model.get_influence()

    cooks_distance = (
        influence.cooks_distance[0]
    )

    verify_numeric(
        influence.hat_matrix_diag,
        leverage,
        specification + ": leverage verification"
    )

    mse = float(model.mse_resid)

    require(
        mse > 0,
        "Invalid regression residual variance"
    )

    independent_cooks = (
        residuals ** 2
        / (2.0 * mse)
        * leverage
        / (1.0 - leverage) ** 2
    )

    compare_scaled(
        cooks_distance,
        independent_cooks,
        specification + ": Cook distance"
    )

    bp_lm, bp_p, _, _ = (
        het_breuschpagan(
            residuals,
            design
        )
    )

    row = dict(
        specification=specification,

        response=response,

        observations=n,

        residual_degrees_of_freedom=n - 2,

        intercept=float(alpha),

        esg_risk_beta=float(beta),

        esg_beta_hc3_se=float(se[1]),

        esg_beta_hc3_t=float(t_values[1]),

        esg_beta_hc3_p=float(p_values[1]),

        esg_beta_hc3_ci_low=float(
            confidence[1, 0]
        ),

        esg_beta_hc3_ci_high=float(
            confidence[1, 1]
        ),

        esg_beta_negative=int(beta < 0),

        esg_beta_significant=int(
            p_values[1] < SIGNIFICANCE
        ),

        monthly_return_pp_per_10_risk_points=(
            float(beta * 10.0 * 100.0)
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

        breusch_pagan_lm=float(bp_lm),

        breusch_pagan_p=float(bp_p),

        maximum_cooks_distance=float(
            np.max(cooks_distance)
        ),

        influential_observations=int(
            np.sum(cooks_distance > 4.0 / n)
        )
    )

    coefficients = []

    for j, parameter in enumerate([
        "intercept",
        "esg_risk_score"
    ]):

        coefficients.append(
            dict(
                specification=specification,

                parameter=parameter,

                observations=n,

                estimate=float(parameters[j]),

                classical_se=float(
                    model.bse[j]
                ),

                classical_p=float(
                    model.pvalues[j]
                ),

                hc3_se=float(se[j]),

                hc3_t=float(t_values[j]),

                hc3_p=float(p_values[j]),

                hc3_ci_low=float(
                    confidence[j, 0]
                ),

                hc3_ci_high=float(
                    confidence[j, 1]
                )
            )
        )

    diagnostics = pd.DataFrame(
        dict(
            specification=specification,

            ticker=frame["ticker"].to_numpy(),

            observations=n,

            esg_risk_score=x,

            observed_return=y,

            fitted_return=fitted,

            residual=residuals,

            leverage=leverage,

            internally_studentized_residual=(
                influence.resid_studentized_internal
            ),

            cooks_distance=cooks_distance,

            cook_threshold=4.0 / n,

            influential_cook_heuristic=(
                cooks_distance > 4.0 / n
            ).astype(int)
        )
    )

    print(
        f"{specification}: "
        f"OLS beta={beta:.8f} | "
        f"HC3 p={p_values[1]:.6f} | PASS"
    )

    return row, coefficients, diagnostics


# ============================================================
# LEAVE-ONE-OUT SENSITIVITY ANALYSIS
#
# Each company is removed exactly once.
# Results are exploratory, not ten independent studies.
# ============================================================

def leave_one_out(companies, correlations):

    primary = correlations.loc[
        correlations["primary_hypothesis"].eq(1)
    ].iloc[0]

    full_spearman = float(
        primary["correlation"]
    )

    full_pearson = float(
        correlations.loc[
            correlations["specification"].eq(
                "PRIMARY_ALL_ARITHMETIC"
            )
            & correlations["method"].eq("PEARSON"),
            "correlation"
        ].iloc[0]
    )

    records = []

    for ticker in TICKERS:

        sample = companies.loc[
            companies["ticker"].ne(ticker)
        ].reset_index(drop=True)

        require(
            len(sample) == 9,
            "Invalid leave-one-out sample"
        )

        x = sample["esg_risk_score"].to_numpy(
            dtype=float
        )

        y = sample["mean_monthly_return"].to_numpy(
            dtype=float
        )

        result = calculate_correlations(
            x,
            y,
            "LOO_" + ticker
        )

        design = np.column_stack([
            np.ones(len(x)),
            x
        ])

        coefficients = np.linalg.lstsq(
            design,
            y,
            rcond=None
        )[0]

        independent_beta = (
            np.cov(x, y, ddof=1)[0, 1]
            / np.var(x, ddof=1)
        )

        verify_numeric(
            [coefficients[1]],
            [independent_beta],
            ticker + ": LOO regression slope"
        )

        records.append(
            dict(
                excluded_ticker=ticker,

                observations=len(sample),

                pearson=result["pearson"],

                spearman=result["spearman"],

                kendall=result["kendall"],

                esg_risk_beta=float(
                    coefficients[1]
                ),

                pearson_change=(
                    result["pearson"]
                    - full_pearson
                ),

                spearman_change=(
                    result["spearman"]
                    - full_spearman
                ),

                spearman_sign_changed=int(
                    np.sign(result["spearman"])
                    != np.sign(full_spearman)
                ),

                pearson_sign_changed=int(
                    np.sign(result["pearson"])
                    != np.sign(full_pearson)
                )
            )
        )

    return pd.DataFrame(records)


# ============================================================
# OUTPUT VALIDATION
# ============================================================

def validate_outputs(
    companies,
    correlations,
    regressions,
    coefficients,
    diagnostics,
    loo,
    permutation_counts
):

    checks = [
        (
            companies,
            10,
            ["ticker"]
        ),
        (
            correlations,
            12,
            ["specification", "method"]
        ),
        (
            regressions,
            4,
            ["specification"]
        ),
        (
            coefficients,
            8,
            ["specification", "parameter"]
        ),
        (
            diagnostics,
            38,
            ["specification", "ticker"]
        ),
        (
            loo,
            10,
            ["excluded_ticker"]
        )
    ]

    for frame, expected, keys in checks:

        require(
            len(frame) == expected,
            f"Output count mismatch: {keys}"
        )

        require(
            not frame.duplicated(keys).any(),
            f"Duplicate output keys: {keys}"
        )

        require(
            not frame[keys].isna().any().any(),
            f"Missing output keys: {keys}"
        )

        numeric = frame.select_dtypes(
            include=np.number
        ).to_numpy(dtype=float)

        require(
            not np.isinf(numeric).any(),
            f"Infinite output: {keys}"
        )

    for frame in [
        companies,
        regressions,
        coefficients,
        diagnostics,
        loo
    ]:

        require(
            not frame.isna().any().any(),
            "Unexpected missing ESG result"
        )

    require(
        correlations["correlation"].between(
            -1.0 - TOLERANCE,
            1.0 + TOLERANCE
        ).all(),
        "Invalid correlation coefficient"
    )

    for column in [
        "standard_p_value",
        "reported_p_value",
        "exact_two_sided_p",
        "exact_negative_alternative_p"
    ]:

        require(
            correlations[column]
            .dropna().between(0, 1).all(),
            f"Invalid probability: {column}"
        )

    unavailable = correlations[
        "exact_permutation_available"
    ].eq(0)

    require(
        correlations["exact_two_sided_p"]
        .isna().equals(unavailable),
        "Exact test availability mismatch"
    )

    require(
        correlations["exact_negative_alternative_p"]
        .isna().equals(unavailable),
        "Directional test availability mismatch"
    )

    require(
        correlations["primary_hypothesis"].sum() == 1,
        "Incorrect primary hypothesis count"
    )

    require(
        regressions["r_squared"].between(
            -TOLERANCE,
            1.0 + TOLERANCE
        ).all(),
        "Invalid regression R-squared"
    )

    require(
        coefficients["hc3_p"].between(0, 1).all(),
        "Invalid regression p-value"
    )

    require(
        (diagnostics["cooks_distance"] >= 0).all(),
        "Invalid Cook distance"
    )

    verify_numeric(
        diagnostics["fitted_return"]
        + diagnostics["residual"],
        diagnostics["observed_return"],
        "All ESG regression residual identities"
    )

    expected_permutations = (
        2 * math.factorial(10)
        + 2 * math.factorial(9)
    )

    require(
        len(permutation_counts) == 4,
        "Incomplete permutation specifications"
    )

    require(
        sum(permutation_counts.values())
        == expected_permutations,
        "Incorrect total permutation count"
    )

    print("Final ESG analytical structure: PASS")


# ============================================================
# METHODOLOGICAL LIMITATIONS
# ============================================================

def collect_warnings():

    messages = [
        "The ESG statistical sample contains only ten companies.",

        "The 600 underlying monthly returns are not 600 independent ESG observations.",

        "ESG risk scores were collected after the analysis cutoff.",

        "Historical ESG rating dates have not been independently established.",

        "The analysis is retrospective and must not be interpreted as predictive.",

        "Lower ESG Risk Scores represent lower unmanaged ESG risk.",

        "XOM uses an alternative ESG data platform; exclusion is a sensitivity test.",

        "Sector differences may confound ESG-return associations.",

        "Only one company represents each selected sector.",

        "Exact permutation inference assumes exchangeability under the null hypothesis.",

        "Company returns may be cross-sectionally dependent.",

        "HC3 inference is approximate in such a small cross-section.",

        "Secondary correlation tests are exploratory and unadjusted.",

        "The primary hypothesis uses the two-sided exact Spearman permutation test.",

        "The negative one-sided alternative is supplementary.",

        "Kendall inference uses SciPy automatic method selection.",

        "Cook distance thresholds are diagnostic heuristics, not automatic exclusion rules.",

        "Leave-one-out results are dependent sensitivity analyses.",

        "No causal or forward-looking investment conclusion is established."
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
    print("ESG AND STOCK RETURN ANALYSIS")
    print("=" * 75, flush=True)

    # --------------------------------------------------------
    # 01. Verify approved sources.
    # --------------------------------------------------------

    print("\n01 | VERIFY SOURCE AUDITS")

    verify_sources()

    # --------------------------------------------------------
    # 02. Reconstruct ESG cross-section.
    # --------------------------------------------------------

    print("\n02 | LOAD ESG DATA")

    esg = load_esg_data()

    companies = reconstruct_company_returns(
        esg
    )

    samples = build_samples(companies)

    # --------------------------------------------------------
    # 03. Exact permutation tests.
    # --------------------------------------------------------

    print("\n03 | VERIFY PERMUTATION ALGORITHM")

    permutation_self_test()

    print("\n04 | ESTIMATE ESG CORRELATIONS")

    correlations, permutation_counts = (
        build_correlation_results(samples)
    )

    # --------------------------------------------------------
    # 04. Robust ESG regressions.
    # --------------------------------------------------------

    print("\n05 | ESTIMATE ESG REGRESSIONS")

    all_models = []
    all_coefficients = []
    all_diagnostics = []

    for specification, sample, response in samples:

        model, coefficients, diagnostics = (
            fit_esg_regression(
                sample,
                response,
                specification
            )
        )

        all_models.append(model)

        all_coefficients.extend(
            coefficients
        )

        all_diagnostics.append(
            diagnostics
        )

    regressions = pd.DataFrame(
        all_models
    )

    coefficients = pd.DataFrame(
        all_coefficients
    )

    diagnostics = pd.concat(
        all_diagnostics,
        ignore_index=True
    )

    # --------------------------------------------------------
    # 05. Leave-one-out robustness.
    # --------------------------------------------------------

    print("\n06 | LEAVE-ONE-OUT ANALYSIS")

    loo = leave_one_out(
        companies,
        correlations
    )

    print("Leave-one-out samples: 10/10")

    # --------------------------------------------------------
    # 06. Final validation.
    # --------------------------------------------------------

    validate_outputs(
        companies,
        correlations,
        regressions,
        coefficients,
        diagnostics,
        loo,
        permutation_counts
    )

    collect_warnings()

    # --------------------------------------------------------
    # 07. Save verified datasets.
    # --------------------------------------------------------

    print("\n07 | SAVE AND VERIFY RESULTS")

    datasets = [
        (COMPANY_OUTPUT, companies),

        (CORRELATION_OUTPUT, correlations),

        (REGRESSION_OUTPUT, regressions),

        (COEFFICIENT_OUTPUT, coefficients),

        (INFLUENCE_OUTPUT, diagnostics),

        (LOO_OUTPUT, loo)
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

    # --------------------------------------------------------
    # 08. Primary statistical conclusion.
    # --------------------------------------------------------

    primary = correlations.loc[
        correlations["primary_hypothesis"].eq(1)
    ].iloc[0]

    primary_regression = regressions.loc[
        regressions["specification"].eq(
            "PRIMARY_ALL_ARITHMETIC"
        )
    ].iloc[0]

    without_xom = correlations.loc[
        correlations["specification"].eq(
            "EXCLUDE_XOM_ARITHMETIC"
        )
        & correlations["method"].eq("SPEARMAN")
    ].iloc[0]

    geometric = correlations.loc[
        correlations["specification"].eq(
            "ALL_GEOMETRIC"
        )
        & correlations["method"].eq("SPEARMAN")
    ].iloc[0]

    rho = float(
        primary["correlation"]
    )

    exact_p = float(
        primary["exact_two_sided_p"]
    )

    directional_p = float(
        primary["exact_negative_alternative_p"]
    )

    if exact_p < SIGNIFICANCE:

        if rho < 0:

            conclusion = (
                "SIGNIFICANT_NEGATIVE_ASSOCIATION"
            )

        else:

            conclusion = (
                "SIGNIFICANT_POSITIVE_ASSOCIATION"
            )

    else:

        conclusion = (
            "NO_STATISTICALLY_SIGNIFICANT_ASSOCIATION"
        )

    primary_diagnostics = diagnostics.loc[
        diagnostics["specification"].eq(
            "PRIMARY_ALL_ARITHMETIC"
        )
    ]

    largest_cook = primary_diagnostics.loc[
        primary_diagnostics["cooks_distance"].idxmax()
    ]

    summary = dict(
        primary_spearman_rho=rho,

        primary_exact_two_sided_p=exact_p,

        primary_exact_negative_alternative_p=(
            directional_p
        ),

        primary_conclusion=conclusion,

        primary_ols_beta=float(
            primary_regression["esg_risk_beta"]
        ),

        primary_ols_hc3_p=float(
            primary_regression["esg_beta_hc3_p"]
        ),

        primary_ols_r_squared=float(
            primary_regression["r_squared"]
        ),

        exclude_xom_spearman_rho=float(
            without_xom["correlation"]
        ),

        exclude_xom_exact_p=float(
            without_xom["exact_two_sided_p"]
        ),

        geometric_spearman_rho=float(
            geometric["correlation"]
        ),

        geometric_exact_p=float(
            geometric["exact_two_sided_p"]
        ),

        loo_minimum_spearman=float(
            loo["spearman"].min()
        ),

        loo_maximum_spearman=float(
            loo["spearman"].max()
        ),

        loo_spearman_sign_changes=int(
            loo["spearman_sign_changed"].sum()
        ),

        largest_cook_ticker=str(
            largest_cook["ticker"]
        ),

        largest_cook_distance=float(
            largest_cook["cooks_distance"]
        ),

        primary_influential_observations=int(
            primary_regression[
                "influential_observations"
            ]
        )
    )

    # --------------------------------------------------------
    # 09. Central audit.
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

        event_study_audit_sha256=sha256(
            EVENT_AUDIT
        ),

        companies=10,

        underlying_monthly_returns=600,

        monthly_observations_per_company=60,

        statistical_sample_size=10,

        historical_esg_rating_dates_verified=0,

        retrospective_analysis=True,

        predictive_interpretation_allowed=False,

        causal_interpretation_allowed=False,

        lower_esg_score_is_better=True,

        company_rows=len(companies),

        correlation_rows=len(correlations),

        regression_rows=len(regressions),

        coefficient_rows=len(coefficients),

        influence_rows=len(diagnostics),

        leave_one_out_rows=len(loo),

        primary_response="mean_monthly_return",

        primary_test="Exact two-sided Spearman",

        primary_alternative=(
            "Nonzero monotonic association"
        ),

        supplementary_directional_alternative=(
            "Negative monotonic association"
        ),

        exact_permutation_specifications=(
            permutation_counts
        ),

        total_permutation_assignments=sum(
            permutation_counts.values()
        ),

        total_permutation_statistic_evaluations=(
            2 * sum(permutation_counts.values())
        ),

        permutation_comparison_tolerance=(
            PERMUTATION_TOLERANCE
        ),

        regression_covariance="HC3",

        statistical_summary=summary,

        numerical_checks=len(NUMERICAL_ERRORS),

        max_absolute_numerical_error=(
            maximum_error
        ),

        csv_readback_checks=len(saved_errors),

        max_csv_roundtrip_error=max(
            saved_errors
        ),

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
            "The primary analysis uses ten company-level observations.",

            "Monthly arithmetic returns are reconstructed independently.",

            "All companies use the same 60-month return period.",

            "Pearson and Spearman correlations are independently verified.",

            "Kendall tau-b is independently reconstructed using observation pairs.",

            "Exact permutation tests enumerate every company-return assignment.",

            "Two-sided permutation p-values use absolute correlation magnitude.",

            "The directional alternative tests negative ESG risk-return association.",

            "Permutation inference requires exchangeability under the null.",

            "OLS estimates are independently verified using closed-form formulas.",

            "HC3 covariance is independently reconstructed using QR decomposition.",

            "Cook distance is independently verified.",

            "All ten leave-one-out configurations are retained.",

            "XOM exclusion is a sensitivity analysis, not a primary sample adjustment.",

            "Geometric monthly return is a supplementary response.",

            "The primary test is distinguished from exploratory analyses.",

            "Historical ESG scores were not imputed.",

            "No predictive or causal ESG conclusion is supported by this design."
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
    # 10. Actual results preview.
    # --------------------------------------------------------

    print("\nESG COMPANY RESULTS")

    preview = companies[
        [
            "ticker",
            "esg_risk_score",
            "mean_monthly_return",
            "geometric_monthly_return",
            "cumulative_60_month_return",
            "esg_quality_rank",
            "return_performance_rank"
        ]
    ].copy()

    preview = preview.sort_values(
        "esg_risk_score"
    )

    for column in [
        "mean_monthly_return",
        "geometric_monthly_return",
        "cumulative_60_month_return"
    ]:

        preview[column] = preview[column].map(
            lambda x: format(x, ".4%")
        )

    print(
        preview.to_string(
            index=False
        )
    )

    print("\nESG CORRELATION SUMMARY")

    print(
        correlations[
            [
                "specification",
                "method",
                "observations",
                "correlation",
                "reported_p_value",
                "exact_negative_alternative_p"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: format(
                x,
                ".6f"
            )
        )
    )

    print("\nESG REGRESSION SUMMARY")

    print(
        regressions[
            [
                "specification",
                "observations",
                "esg_risk_beta",
                "esg_beta_hc3_p",
                "r_squared",
                "maximum_cooks_distance"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: format(
                x,
                ".6f"
            )
        )
    )

    print("\nESG LEAVE-ONE-OUT SUMMARY")

    print(
        loo[
            [
                "excluded_ticker",
                "pearson",
                "spearman",
                "spearman_change",
                "spearman_sign_changed"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: format(
                x,
                ".6f"
            )
        )
    )

    # --------------------------------------------------------
    # 11. Final terminal summary.
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("ESG ANALYSIS SUMMARY")

    print("=" * 75)

    print("Companies: 10/10")

    print(
        f"Verified source files: "
        f"{len(SOURCE_HASHES)}/2"
    )

    print("Monthly observations per company: 60/60")

    print("Underlying monthly returns: 600/600")

    print("ESG statistical sample size: 10")

    print("Historical ESG dates verified: 0/10")

    print("Retrospective analysis: YES")

    print("-" * 75)

    print(
        f"Company records: {len(companies)}/10"
    )

    print(
        f"Correlation records: {len(correlations)}/12"
    )

    print(
        f"OLS regression models: {len(regressions)}/4"
    )

    print(
        f"Coefficient records: {len(coefficients)}/8"
    )

    print(
        f"Influence diagnostics: {len(diagnostics)}/38"
    )

    print(
        f"Leave-one-out samples: {len(loo)}/10"
    )

    print("-" * 75)

    print(
        "Exact permutation specifications: "
        f"{len(permutation_counts)}/4"
    )

    print(
        "Exact permutation assignments: "
        f"{sum(permutation_counts.values()):,}/7,983,360"
    )

    print(
        "Permutation statistic evaluations: "
        f"{report['total_permutation_statistic_evaluations']:,}"
    )

    print("-" * 75)

    print("Independent return reconstruction: PASS")

    print("Independent Pearson verification: PASS")

    print("Independent Spearman verification: PASS")

    print("Independent Kendall verification: PASS")

    print("Exact permutation self-test: PASS")

    print("Independent OLS verification: PASS")

    print("Independent HC3 verification: PASS")

    print("Cook distance verification: PASS")

    print("-" * 75)

    print(
        f"Primary Spearman rho: {rho:.6f}"
    )

    print(
        f"Primary exact two-sided p: {exact_p:.6f}"
    )

    print(
        "Primary exact negative alternative p: "
        f"{directional_p:.6f}"
    )

    print(
        "Primary OLS HC3 p: "
        f"{summary['primary_ols_hc3_p']:.6f}"
    )

    print(
        "Primary OLS R-squared: "
        f"{summary['primary_ols_r_squared']:.6f}"
    )

    print(
        "Exclude XOM Spearman rho: "
        f"{summary['exclude_xom_spearman_rho']:.6f}"
    )

    print(
        "Exclude XOM exact p: "
        f"{summary['exclude_xom_exact_p']:.6f}"
    )

    print(
        "Geometric Spearman rho: "
        f"{summary['geometric_spearman_rho']:.6f}"
    )

    print(
        "Geometric exact p: "
        f"{summary['geometric_exact_p']:.6f}"
    )

    print(
        "LOO Spearman sign changes: "
        f"{summary['loo_spearman_sign_changes']}/10"
    )

    print(
        "Largest Cook distance company: "
        f"{summary['largest_cook_ticker']}"
    )

    print(
        f"Primary conclusion: {conclusion}"
    )

    print("-" * 75)

    print(
        f"Numerical checks: {len(NUMERICAL_ERRORS)}"
    )

    print(
        f"CSV read-back checks: {len(saved_errors)}/6"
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

            script_version="1.0",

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
            f"\nESG ANALYSIS FAILED: {error}",
            flush=True
        )

        raise
