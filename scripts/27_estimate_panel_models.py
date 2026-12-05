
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
from statsmodels.stats.sandwich_covariance import cov_cluster


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"

CUTOFF = "2026-10-31"
TOLERANCE = 1e-12
RANK_TOLERANCE = 1e-10
SIGNIFICANCE = 0.05

TICKERS = sorted([
    "AAPL", "JPM", "XOM", "JNJ", "WMT",
    "AMZN", "CAT", "GOOGL", "NEE", "NEM"
])

DEPENDENT = "stock_excess_ff3"

BASE_REGRESSORS = [
    "sp500_excess_ff3",
    "sector_minus_sp500_return"
]

FUNDAMENTAL_REGRESSORS = BASE_REGRESSORS + [
    "financial_log_assets",
    "financial_liabilities_to_assets",
    "financial_net_profit_margin"
]

CONFIGURATIONS = [
    dict(
        specification="BASE",
        filename="panel_model_monthly.csv",
        regressors=BASE_REGRESSORS,
        observations=590
    ),
    dict(
        specification="FUNDAMENTAL",
        filename="panel_fundamental_monthly.csv",
        regressors=FUNDAMENTAL_REGRESSORS,
        observations=552
    )
]

EXPECTED_FUNDAMENTAL_COUNTS = dict(
    AAPL=58,
    AMZN=55,
    CAT=55,
    GOOGL=55,
    JNJ=55,
    JPM=55,
    NEE=55,
    NEM=55,
    WMT=54,
    XOM=55
)

FINAL_AUDIT = RESULTS / "final_analytical_data_audit.json"
VAR_AUDIT = RESULTS / "var_es_audit.json"

MODEL_OUTPUT = RESULTS / "panel_model_results.csv"
COEFFICIENT_OUTPUT = RESULTS / "panel_model_coefficients.csv"
RESIDUAL_OUTPUT = RESULTS / "panel_model_residuals.csv"
TEST_OUTPUT = RESULTS / "panel_specification_tests.csv"
EFFECT_OUTPUT = RESULTS / "panel_individual_effects.csv"
SELECTION_OUTPUT = RESULTS / "panel_model_selection.csv"
AUDIT_OUTPUT = RESULTS / "panel_models_audit.json"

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

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def relative(path):

    return path.relative_to(ROOT).as_posix()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, payload):

    temporary = path.with_suffix(".json.tmp")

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


def warn(message):

    WARNINGS.append(message)
    print(f"WARNING: {message}", flush=True)


def verify_numeric(first, second, label, scaled=False):

    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)

    require(
        a.shape == b.shape,
        f"{label}: shape mismatch"
    )

    require(
        np.array_equal(np.isnan(a), np.isnan(b)),
        f"{label}: missing mask mismatch"
    )

    valid = ~np.isnan(a)

    require(
        np.isfinite(a[valid]).all()
        and np.isfinite(b[valid]).all(),
        f"{label}: nonfinite observations"
    )

    difference = np.abs(a[valid] - b[valid])

    if scaled:

        denominator = np.maximum(
            1.0,
            np.maximum(
                np.abs(a[valid]),
                np.abs(b[valid])
            )
        )

        difference = difference / denominator

    error = (
        float(difference.max())
        if difference.size
        else 0.0
    )

    require(
        error <= TOLERANCE,
        f"{label}: numerical error {error:.6e}"
    )

    NUMERICAL_ERRORS.append(error)

    return error


def matrix_rank(matrix):

    singular = np.linalg.svd(
        matrix,
        compute_uv=False
    )

    if len(singular) == 0:
        return 0

    threshold = (
        RANK_TOLERANCE
        * max(1.0, float(singular[0]))
    )

    return int(np.sum(singular > threshold))


# ============================================================
# VERIFY APPROVED INPUT SOURCES
# ============================================================

def verify_sources():

    final = read_json(FINAL_AUDIT)
    var = read_json(VAR_AUDIT)

    accepted = (
        "PASS",
        "PASS_WITH_WARNINGS",
        "PASS_WITH_LIMITATIONS"
    )

    for label, audit in [
        ("Final analytical audit", final),
        ("VaR and ES audit", var)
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
        var["parent_audit_sha256"]
        == sha256(FINAL_AUDIT),
        "VaR parent audit mismatch"
    )

    require(
        final["base_panel_rows"] == 590
        and final["fundamental_panel_rows"] == 552,
        "Panel readiness mismatch"
    )

    require(
        var["rolling_var_forecasts"] == 15000
        and var["lookahead_violations"] == 0,
        "Previous risk analysis incomplete"
    )

    for config in CONFIGURATIONS:

        path = PROCESSED / config["filename"]
        key = relative(path)

        require(
            path.is_file(),
            f"Missing analytical source: {key}"
        )

        actual = sha256(path)

        require(
            actual
            == final["verified_file_sha256"][key],
            f"Source hash mismatch: {key}"
        )

        SOURCE_HASHES[key] = actual

    print("Final analytical audit: PASS")
    print("VaR and ES audit: PASS")
    print("Panel source SHA-256: 2/2")


# ============================================================
# LOAD AND VALIDATE PANEL DATA
# ============================================================

def load_panel(config):

    frame = pd.read_csv(
        PROCESSED / config["filename"],
        encoding="utf-8-sig"
    )

    required = [
        "ticker",
        "month",
        DEPENDENT,
        *config["regressors"]
    ]

    require(
        set(required) <= set(frame.columns),
        "Missing panel columns"
    )

    require(
        len(frame) == config["observations"],
        "Unexpected panel size"
    )

    require(
        set(frame["ticker"]) == set(TICKERS),
        "Company coverage mismatch"
    )

    require(
        not frame.duplicated(
            ["ticker", "month"]
        ).any(),
        "Duplicate panel keys"
    )

    require(
        not frame[required].isna().any().any(),
        "Missing panel regression values"
    )

    periods = pd.PeriodIndex(
        frame["month"],
        freq="M"
    )

    require(
        not periods.hasnans,
        "Invalid panel periods"
    )

    require(
        periods.min() >= pd.Period("2021-11", freq="M")
        and periods.max() <= pd.Period("2026-09", freq="M"),
        "Unexpected panel dates"
    )

    require(
        np.isfinite(
            frame[
                [DEPENDENT, *config["regressors"]]
            ].to_numpy(dtype=float)
        ).all(),
        "Nonfinite panel regression values"
    )

    require(
        "esg_risk_score" not in frame.columns,
        "Historical ESG leakage"
    )

    require(
        "forward_pe" not in frame.columns,
        "Historical sector valuation leakage"
    )

    frame = frame.sort_values(
        ["ticker", "month"]
    ).reset_index(drop=True)

    counts = frame.groupby("ticker").size().to_dict()

    if config["specification"] == "BASE":

        require(
            all(value == 59 for value in counts.values()),
            "Base panel is not balanced"
        )

        expected_months = pd.period_range(
            "2021-11",
            "2026-09",
            freq="M"
        ).astype(str).tolist()

        for ticker, group in frame.groupby("ticker"):

            require(
                group["month"].tolist() == expected_months,
                f"{ticker}: base calendar mismatch"
            )

    else:

        require(
            counts == EXPECTED_FUNDAMENTAL_COUNTS,
            "Fundamental sample coverage mismatch"
        )

        if {
            "financial_filing_date",
            "previous_session_date"
        } <= set(frame.columns):

            filing = pd.to_datetime(
                frame["financial_filing_date"],
                errors="raise"
            )

            previous = pd.to_datetime(
                frame["previous_session_date"],
                errors="raise"
            )

            require(
                not filing.isna().any()
                and not previous.isna().any()
                and (filing < previous).all(),
                "Financial information timing violation"
            )

    print(
        f"{config['specification']}: "
        f"{len(frame)} observations | PASS"
    )

    return frame


# ============================================================
# PANEL DESIGN
#
# Regressor standardization improves numerical conditioning.
# Final coefficients are transformed into original units.
# ============================================================

def prepare_design(frame, regressors):

    x = frame[regressors].to_numpy(dtype=float)
    y = frame[DEPENDENT].to_numpy(dtype=float)

    n, p = x.shape

    entity = pd.Categorical(
        frame["ticker"],
        categories=TICKERS
    ).codes.astype(int)

    time, time_labels = pd.factorize(
        frame["month"],
        sort=True
    )

    g = len(TICKERS)

    dummies = np.eye(g)[entity]

    counts = dummies.sum(axis=0)

    means = x.mean(axis=0)
    scales = x.std(axis=0, ddof=1)

    require(
        (scales > 0).all(),
        "Constant explanatory variable"
    )

    z = (x - means) / scales

    xbar = (
        dummies.T @ z
    ) / counts[:, None]

    ybar = (
        dummies.T @ y
    ) / counts

    within_x = z - xbar[entity]
    within_y = y - ybar[entity]

    pooled_x = np.column_stack([
        np.ones(n),
        z
    ])

    fe_x = np.column_stack([
        dummies,
        z
    ])

    transform = np.eye(p + 1)

    transform[0, 1:] = -means / scales

    transform[1:, 1:] = np.diag(
        1.0 / scales
    )

    require(
        matrix_rank(pooled_x) == p + 1,
        "Pooled design rank deficiency"
    )

    require(
        matrix_rank(within_x) == p,
        "Within design rank deficiency"
    )

    require(
        matrix_rank(fe_x) == g + p,
        "Fixed effects design rank deficiency"
    )

    verify_numeric(
        np.column_stack([np.ones(n), x]) @ transform,
        pooled_x,
        "Standardized design reconstruction"
    )

    return dict(
        x=x,
        y=y,
        z=z,
        n=n,
        p=p,
        g=g,
        entity=entity,
        time=time,
        time_groups=len(time_labels),
        dummies=dummies,
        counts=counts,
        means=means,
        scales=scales,
        xbar=xbar,
        ybar=ybar,
        within_x=within_x,
        within_y=within_y,
        pooled_x=pooled_x,
        fe_x=fe_x,
        transform=transform
    )


# ============================================================
# OLS AND CLUSTER COVARIANCE VERIFICATION
# ============================================================

def fit_verified(y, design, label):

    require(
        matrix_rank(design) == design.shape[1],
        f"{label}: rank deficiency"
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
        f"{label}: independent OLS",
        scaled=True
    )

    verify_numeric(
        model.fittedvalues,
        design @ independent,
        f"{label}: fitted values"
    )

    verify_numeric(
        model.resid,
        y - design @ independent,
        f"{label}: residuals"
    )

    return model


def cluster_covariance(model, design, groups, label):

    n, k = design.shape

    unique_groups = np.unique(groups)
    cluster_count = len(unique_groups)

    require(
        cluster_count > 1 and n > k,
        "Insufficient cluster degrees of freedom"
    )

    residuals = np.asarray(
        model.resid,
        dtype=float
    )

    scores = design * residuals[:, None]

    aggregate = np.vstack([
        scores[groups == group].sum(axis=0)
        for group in unique_groups
    ])

    q, r = np.linalg.qr(
        design,
        mode="reduced"
    )

    r_inverse = np.linalg.solve(
        r,
        np.eye(k)
    )

    bread = r_inverse @ r_inverse.T

    correction = (
        cluster_count / (cluster_count - 1)
        * (n - 1) / (n - k)
    )

    independent = (
        bread
        @ aggregate.T
        @ aggregate
        @ bread
        * correction
    )

    reference = cov_cluster(
        model,
        groups,
        use_correction=True
    )

    verify_numeric(
        reference,
        independent,
        f"{label}: cluster covariance",
        scaled=True
    )

    return (
        reference + reference.T
    ) / 2.0


def inference(parameters, covariance, df):

    diagonal = np.diag(covariance)

    require(
        (diagonal >= -TOLERANCE).all(),
        "Negative coefficient variance"
    )

    se = np.sqrt(
        np.maximum(diagonal, 0.0)
    )

    require(
        (se > 0).all(),
        "Nonpositive coefficient standard errors"
    )

    t_values = parameters / se

    p_values = 2.0 * stats.t.sf(
        np.abs(t_values),
        df=df
    )

    critical = stats.t.ppf(
        1.0 - SIGNIFICANCE / 2.0,
        df=df
    )

    return dict(
        se=se,
        t=t_values,
        p=p_values,
        ci_low=parameters - critical * se,
        ci_high=parameters + critical * se
    )


# ============================================================
# BETWEEN REGRESSION BASIS
#
# Constant or linearly dependent entity means are removed
# using an orthonormal SVD basis.
# ============================================================

def between_basis(xbar):

    centered = xbar - xbar.mean(axis=0)

    u, singular, _ = np.linalg.svd(
        centered,
        full_matrices=False
    )

    threshold = (
        RANK_TOLERANCE
        * max(1.0, float(singular[0]))
    )

    rank = int(
        np.sum(singular > threshold)
    )

    basis = u[:, :rank]

    return basis, rank


# ============================================================
# RANDOM EFFECTS VARIANCE COMPONENTS
#
# Swamy-Arora-type weighted between moments:
#
# E[SSR_between] =
# sigma_e^2 * df_between
# + sigma_u^2 * trace(M_between * diag(T_i))
# ============================================================

def estimate_variance_components(data, within_beta):

    n = data["n"]
    p = data["p"]
    g = data["g"]
    counts = data["counts"]

    within_residual = (
        data["within_y"]
        - data["within_x"] @ within_beta
    )

    within_sse = float(
        within_residual @ within_residual
    )

    df_within = n - g - p

    require(
        df_within > 0,
        "Invalid within degrees of freedom"
    )

    sigma_e2 = within_sse / df_within

    require(
        sigma_e2 > 0,
        "Nonpositive idiosyncratic variance"
    )

    basis, between_rank = between_basis(
        data["xbar"]
    )

    between_x = np.column_stack([
        np.ones(g),
        basis
    ])

    weighted_x = (
        between_x * np.sqrt(counts[:, None])
    )

    weighted_y = (
        data["ybar"] * np.sqrt(counts)
    )

    q, _ = np.linalg.qr(
        weighted_x,
        mode="reduced"
    )

    between_residual = (
        weighted_y
        - q @ (q.T @ weighted_y)
    )

    between_sse = float(
        between_residual @ between_residual
    )

    df_between = g - between_x.shape[1]

    require(
        df_between > 0,
        "Insufficient between degrees of freedom"
    )

    projection_diagonal = (
        1.0 - np.sum(q ** 2, axis=1)
    )

    trace = float(
        counts @ projection_diagonal
    )

    require(
        trace > 0,
        "Invalid between variance trace"
    )

    raw_sigma_u2 = (
        between_sse
        - sigma_e2 * df_between
    ) / trace

    sigma_u2 = max(
        0.0,
        raw_sigma_u2
    )

    theta = 1.0 - np.sqrt(
        sigma_e2
        / (
            sigma_e2
            + counts * sigma_u2
        )
    )

    require(
        ((theta >= 0) & (theta < 1)).all(),
        "Invalid random effects transformation"
    )

    if np.all(counts == counts[0]):

        balanced_estimate = (
            between_sse / df_between
            - sigma_e2
        ) / counts[0]

        verify_numeric(
            [raw_sigma_u2],
            [balanced_estimate],
            "Balanced variance component identity"
        )

    return dict(
        sigma_e2=float(sigma_e2),
        sigma_u2=float(sigma_u2),
        raw_sigma_u2=float(raw_sigma_u2),
        theta=theta,
        basis=basis,
        between_rank=between_rank,
        df_between=df_between
    )


# ============================================================
# RANDOM EFFECTS FGLS VERIFICATION
#
# Independently solve the GLS normal equations using
# inverse covariance blocks for each company.
# ============================================================

def verify_random_gls(data, components, model):

    x = data["pooled_x"]
    y = data["y"]
    entity = data["entity"]

    sigma_e2 = components["sigma_e2"]
    sigma_u2 = components["sigma_u2"]

    k = x.shape[1]

    normal_matrix = np.zeros((k, k))
    normal_vector = np.zeros(k)

    for i in range(data["g"]):

        selected = entity == i

        xi = x[selected]
        yi = y[selected]

        t = len(yi)

        omega = (
            sigma_e2 * np.eye(t)
            + sigma_u2 * np.ones((t, t))
        )

        normal_matrix += (
            xi.T @ np.linalg.solve(omega, xi)
        )

        normal_vector += (
            xi.T @ np.linalg.solve(omega, yi)
        )

    independent = np.linalg.solve(
        normal_matrix,
        normal_vector
    )

    verify_numeric(
        model.params,
        independent,
        "Independent random effects GLS",
        scaled=True
    )

    return np.linalg.solve(
        normal_matrix,
        np.eye(k)
    )


# ============================================================
# COMPARABLE WITHIN AND ORIGINAL-SCALE FIT
# ============================================================

def calculate_fit(y, fitted, within_y, within_x, beta):

    residual = y - fitted

    sse = float(residual @ residual)

    centered = y - y.mean()

    sst = float(centered @ centered)

    within_residual = (
        within_y - within_x @ beta
    )

    within_sst = float(
        within_y @ within_y
    )

    require(
        sst > 0 and within_sst > 0,
        "Invalid dependent-variable variance"
    )

    return dict(
        original_scale_sse=sse,
        original_scale_r_squared=1.0 - sse / sst,
        original_scale_rmse=float(
            np.sqrt(np.mean(residual ** 2))
        ),
        within_r_squared=(
            1.0
            - float(
                within_residual @ within_residual
            ) / within_sst
        )
    )


# ============================================================
# STANDARDIZED TEST RECORD
# ============================================================

def test_record(
    specification,
    test,
    statistic,
    p_value,
    df1,
    df2,
    note,
    available=True
):

    if available:

        require(
            np.isfinite(statistic),
            f"{test}: invalid statistic"
        )

        require(
            0 <= p_value <= 1,
            f"{test}: invalid p-value"
        )

        decision = (
            "REJECTED"
            if p_value < SIGNIFICANCE
            else "NOT_REJECTED"
        )

    else:

        statistic = np.nan
        p_value = np.nan
        decision = "NOT_AVAILABLE"

    return dict(
        specification=specification,
        test=test,
        statistic=statistic,
        p_value=p_value,
        df1=df1,
        df2=df2,
        available=int(available),
        decision=decision,
        notes=note
    )


# ============================================================
# POOLED OLS VS FIXED EFFECTS
# ============================================================

def pooled_fe_test(specification, data, pooled, fe):

    n = data["n"]
    g = data["g"]
    p = data["p"]

    df1 = g - 1
    df2 = n - g - p

    difference = float(
        pooled.ssr - fe.ssr
    )

    require(
        difference >= -TOLERANCE,
        "Invalid nested model SSE"
    )

    f_stat = (
        max(0.0, difference) / df1
    ) / (fe.ssr / df2)

    p_value = float(
        stats.f.sf(f_stat, df1, df2)
    )

    # Independent Statsmodels nested-model F test.

    reference_f, reference_p, reference_df = (
        fe.compare_f_test(pooled)
    )

    verify_numeric(
        [f_stat],
        [reference_f],
        "Pooled versus FE F-statistic",
        scaled=True
    )

    verify_numeric(
        [p_value],
        [reference_p],
        "Pooled versus FE p-value"
    )

    require(
        int(reference_df) == df1,
        "F-test degrees of freedom mismatch"
    )

    return test_record(
        specification,
        "POOLED_VS_FE_F",
        float(f_stat),
        p_value,
        df1,
        df2,
        "Classical nested-model F test"
    )


# ============================================================
# BREUSCH-PAGAN LM AND HONDA TEST
#
# Supports balanced and unbalanced one-way panels.
# ============================================================

def random_effects_tests(specification, data, pooled):

    residual = np.asarray(
        pooled.resid,
        dtype=float
    )

    counts = data["counts"]
    n = data["n"]

    total_sse = float(
        residual @ residual
    )

    group_sums = (
        data["dummies"].T @ residual
    )

    require(
        total_sse > 0,
        "Invalid pooled residual variance"
    )

    ratio = float(
        group_sums @ group_sums
        / total_sse
    )

    denominator = (
        2.0 * np.sum(
            counts * (counts - 1.0)
        )
    )

    require(
        denominator > 0,
        "Invalid LM normalization"
    )

    honda = float(
        n / math.sqrt(denominator)
        * (ratio - 1.0)
    )

    lm = honda ** 2

    if np.all(counts == counts[0]):

        t = counts[0]
        g = data["g"]

        balanced_lm = (
            g * t
            / (2.0 * (t - 1.0))
            * (ratio - 1.0) ** 2
        )

        verify_numeric(
            [lm],
            [balanced_lm],
            "Balanced LM formula verification",
            scaled=True
        )

    return [
        test_record(
            specification,
            "BREUSCH_PAGAN_LM",
            lm,
            float(stats.chi2.sf(lm, 1)),
            1,
            np.nan,
            "Classical two-sided LM test"
        ),
        test_record(
            specification,
            "HONDA_ONE_SIDED",
            honda,
            float(stats.norm.sf(honda)),
            np.nan,
            np.nan,
            "One-sided positive variance component test"
        )
    ]


# ============================================================
# CLASSICAL HAUSMAN TEST
#
# Uses common idiosyncratic variance and model-based
# covariance matrices. Only identifiable directions
# of covariance difference are tested.
# ============================================================

def hausman_test(
    specification,
    data,
    components,
    fe_beta,
    re_beta,
    re_model_covariance
):

    p = data["p"]

    within_x = data["within_x"]

    fe_covariance = (
        components["sigma_e2"]
        * np.linalg.solve(
            within_x.T @ within_x,
            np.eye(p)
        )
    )

    re_covariance = re_model_covariance[1:, 1:]

    difference = (
        fe_covariance - re_covariance
    )

    difference = (
        difference + difference.T
    ) / 2.0

    eigenvalues, eigenvectors = (
        np.linalg.eigh(difference)
    )

    threshold = max(
        1e-14,
        RANK_TOLERANCE
        * float(np.max(np.abs(eigenvalues)))
    )

    delta = fe_beta - re_beta

    positive = eigenvalues > threshold

    rank = int(positive.sum())

    if eigenvalues.min() < -threshold or rank == 0:

        return test_record(
            specification,
            "HAUSMAN_CLASSICAL",
            np.nan,
            np.nan,
            rank,
            np.nan,
            "Covariance difference indefinite or rank zero",
            available=False
        )

    null_projection = (
        eigenvectors[:, ~positive].T @ delta
    )

    if (
        null_projection.size
        and np.max(np.abs(null_projection)) > RANK_TOLERANCE
    ):

        return test_record(
            specification,
            "HAUSMAN_CLASSICAL",
            np.nan,
            np.nan,
            rank,
            np.nan,
            "Coefficient difference outside estimable covariance space",
            available=False
        )

    projected = (
        eigenvectors[:, positive].T @ delta
    )

    statistic = float(
        np.sum(
            projected ** 2
            / eigenvalues[positive]
        )
    )

    return test_record(
        specification,
        "HAUSMAN_CLASSICAL",
        statistic,
        float(stats.chi2.sf(statistic, rank)),
        rank,
        np.nan,
        "Common-sigma rank-aware classical Hausman test"
    )


# ============================================================
# CLUSTER-ROBUST MUNDLAK TEST
#
# Correlated random effects auxiliary regression.
# Tests all identifiable entity-mean directions.
# ============================================================

def mundlak_test(
    specification,
    data,
    components,
    re_x,
    re_y,
    fe_beta
):

    n = data["n"]
    p = data["p"]
    g = data["g"]

    rank = components["between_rank"]
    basis = components["basis"]

    if rank == 0:

        return test_record(
            specification,
            "MUNDLAK_CLUSTER_ROBUST",
            np.nan,
            np.nan,
            0,
            g - 1,
            "No identifiable between-entity mean variation",
            available=False
        )

    entity = data["entity"]

    theta = components["theta"][entity]

    additional = (
        (1.0 - theta[:, None])
        * basis[entity]
    )

    cre_x = np.column_stack([
        re_x,
        additional
    ])

    cre = fit_verified(
        re_y,
        cre_x,
        specification + ": CRE"
    )

    verify_numeric(
        cre.params[1:p + 1],
        fe_beta,
        specification + ": CRE-FE slope equivalence",
        scaled=True
    )

    covariance = cluster_covariance(
        cre,
        cre_x,
        entity,
        specification + ": CRE entity clusters"
    )

    parameters = np.asarray(
        cre.params[p + 1:]
    )

    restricted_covariance = (
        covariance[p + 1:, p + 1:]
    )

    eigenvalues = np.linalg.eigvalsh(
        restricted_covariance
    )

    threshold = max(
        1e-15,
        RANK_TOLERANCE
        * float(np.max(np.abs(eigenvalues)))
    )

    if np.any(eigenvalues <= threshold):

        return test_record(
            specification,
            "MUNDLAK_CLUSTER_ROBUST",
            np.nan,
            np.nan,
            rank,
            g - 1,
            "Restricted clustered covariance is singular",
            available=False
        )

    wald = float(
        parameters
        @ np.linalg.solve(
            restricted_covariance,
            parameters
        )
    )

    chol = np.linalg.cholesky(
        restricted_covariance
    )

    independent = np.linalg.solve(
        chol,
        parameters
    )

    verify_numeric(
        [wald],
        [independent @ independent],
        specification + ": Mundlak Wald verification",
        scaled=True
    )

    f_statistic = wald / rank

    p_value = float(
        stats.f.sf(
            f_statistic,
            rank,
            g - 1
        )
    )

    return test_record(
        specification,
        "MUNDLAK_CLUSTER_ROBUST",
        float(f_statistic),
        p_value,
        rank,
        g - 1,
        "CRE entity-clustered approximate Wald F test"
    )


# ============================================================
# MODEL AND COEFFICIENT OUTPUT
# ============================================================

def summarize_model(
    specification,
    name,
    data,
    regressors,
    model,
    design,
    transform,
    parameter_names,
    fitted_original,
    standardized_beta,
    model_classical_covariance=None
):

    n = data["n"]
    g = data["g"]

    model_id = specification + "_" + name

    parameters = (
        transform
        @ np.asarray(model.params)
    )

    if model_classical_covariance is None:

        model_classical_covariance = (
            model.cov_params()
        )

    classical_cov = (
        transform
        @ model_classical_covariance
        @ transform.T
    )

    entity_cov = cluster_covariance(
        model,
        design,
        data["entity"],
        model_id + ": entity cluster"
    )

    time_cov = cluster_covariance(
        model,
        design,
        data["time"],
        model_id + ": month cluster"
    )

    entity_cov = (
        transform
        @ entity_cov
        @ transform.T
    )

    time_cov = (
        transform
        @ time_cov
        @ transform.T
    )

    classical = inference(
        parameters,
        classical_cov,
        int(model.df_resid)
    )

    entity_inference = inference(
        parameters,
        entity_cov,
        g - 1
    )

    time_inference = inference(
        parameters,
        time_cov,
        data["time_groups"] - 1
    )

    fit = calculate_fit(
        data["y"],
        fitted_original,
        data["within_y"],
        data["within_x"],
        standardized_beta
    )

    row = dict(
        model_id=model_id,
        specification=specification,
        model=name,
        observations=n,
        companies=g,
        months=data["time_groups"],
        regressors=len(regressors),
        estimated_parameters=design.shape[1],
        residual_degrees_of_freedom=int(
            model.df_resid
        ),
        balanced_panel=int(
            np.all(data["counts"] == data["counts"][0])
            and data["counts"][0] == data["time_groups"]
        ),
        transformed_r_squared=float(
            model.rsquared
        ),
        primary_covariance="ENTITY_CLUSTERED",
        significant_entity_cluster_parameters=int(
            np.sum(entity_inference["p"] < SIGNIFICANCE)
        ),
        **fit
    )

    coefficients = []

    for j, parameter in enumerate(parameter_names):

        coefficients.append(
            dict(
                model_id=model_id,
                specification=specification,
                model=name,
                parameter=parameter,
                estimate=float(parameters[j]),
                classical_se=float(classical["se"][j]),
                classical_p=float(classical["p"][j]),
                entity_cluster_se=float(
                    entity_inference["se"][j]
                ),
                entity_cluster_t=float(
                    entity_inference["t"][j]
                ),
                entity_cluster_p=float(
                    entity_inference["p"][j]
                ),
                entity_cluster_ci_low=float(
                    entity_inference["ci_low"][j]
                ),
                entity_cluster_ci_high=float(
                    entity_inference["ci_high"][j]
                ),
                time_cluster_se=float(
                    time_inference["se"][j]
                ),
                time_cluster_p=float(
                    time_inference["p"][j]
                ),
                significant_entity_cluster=int(
                    entity_inference["p"][j] < SIGNIFICANCE
                ),
                significant_time_cluster=int(
                    time_inference["p"][j] < SIGNIFICANCE
                )
            )
        )

    return row, coefficients


# ============================================================
# ESTIMATE THREE MAIN MODELS
# ============================================================

def estimate_panel(frame, config):

    specification = config["specification"]
    regressors = config["regressors"]

    data = prepare_design(
        frame,
        regressors
    )

    n = data["n"]
    p = data["p"]
    g = data["g"]

    y = data["y"]

    # --------------------------------------------------------
    # 01. Pooled OLS
    # --------------------------------------------------------

    pooled = fit_verified(
        y,
        data["pooled_x"],
        specification + ": Pooled OLS"
    )

    # --------------------------------------------------------
    # 02. Fixed Effects
    #
    # LSDV and within estimators must produce identical slopes.
    # --------------------------------------------------------

    fe = fit_verified(
        y,
        data["fe_x"],
        specification + ": Fixed Effects"
    )

    within_beta = np.linalg.lstsq(
        data["within_x"],
        data["within_y"],
        rcond=None
    )[0]

    verify_numeric(
        fe.params[g:],
        within_beta,
        specification + ": LSDV-within slope equivalence",
        scaled=True
    )

    standardized_intercepts = (
        data["ybar"]
        - data["xbar"] @ within_beta
    )

    verify_numeric(
        fe.params[:g],
        standardized_intercepts,
        specification + ": FE intercept reconstruction"
    )

    fe_fitted = (
        standardized_intercepts[data["entity"]]
        + data["z"] @ within_beta
    )

    verify_numeric(
        fe.fittedvalues,
        fe_fitted,
        specification + ": FE fitted values"
    )

    # --------------------------------------------------------
    # 03. Random Effects
    # --------------------------------------------------------

    components = estimate_variance_components(
        data,
        within_beta
    )

    theta = components["theta"][
        data["entity"]
    ]

    pooled_bar = np.column_stack([
        np.ones(g),
        data["xbar"]
    ])

    re_x = (
        data["pooled_x"]
        - theta[:, None]
        * pooled_bar[data["entity"]]
    )

    re_y = (
        y
        - theta
        * data["ybar"][data["entity"]]
    )

    re = fit_verified(
        re_y,
        re_x,
        specification + ": Random Effects"
    )

    re_model_covariance = verify_random_gls(
        data,
        components,
        re
    )

    re_marginal_fitted = (
        data["pooled_x"] @ re.params
    )

    # Conditional random effects predictions (BLUP).

    marginal_residual = (
        y - re_marginal_fitted
    )

    entity_residual_means = (
        data["dummies"].T @ marginal_residual
    ) / data["counts"]

    sigma_e2 = components["sigma_e2"]
    sigma_u2 = components["sigma_u2"]

    shrinkage = (
        data["counts"] * sigma_u2
        / (
            sigma_e2
            + data["counts"] * sigma_u2
        )
    )

    random_effect = (
        shrinkage * entity_residual_means
    )

    re_conditional_fitted = (
        re_marginal_fitted
        + random_effect[data["entity"]]
    )

    # --------------------------------------------------------
    # Original-unit parameter transformations
    # --------------------------------------------------------

    fe_transform = np.zeros(
        (p, g + p)
    )

    fe_transform[:, g:] = np.diag(
        1.0 / data["scales"]
    )

    rows = []
    coefficients = []

    for name, model, design, transform, names, fitted, beta, covariance in [
        (
            "POOLED_OLS",
            pooled,
            data["pooled_x"],
            data["transform"],
            ["alpha"] + regressors,
            pooled.fittedvalues,
            pooled.params[1:],
            None
        ),
        (
            "FIXED_EFFECTS",
            fe,
            data["fe_x"],
            fe_transform,
            regressors,
            fe_fitted,
            within_beta,
            None
        ),
        (
            "RANDOM_EFFECTS",
            re,
            re_x,
            data["transform"],
            ["alpha"] + regressors,
            re_marginal_fitted,
            re.params[1:],
            re_model_covariance
        )
    ]:

        row, coefficient_rows = summarize_model(
            specification,
            name,
            data,
            regressors,
            model,
            design,
            transform,
            names,
            fitted,
            beta,
            covariance
        )

        row["original_scale_fit_type"] = (
            "CONDITIONAL_ENTITY_EFFECTS"
            if name == "FIXED_EFFECTS"
            else "MARGINAL"
        )

        row["sigma_e2_re"] = (
            sigma_e2
            if name == "RANDOM_EFFECTS"
            else np.nan
        )

        row["sigma_u2_re"] = (
            sigma_u2
            if name == "RANDOM_EFFECTS"
            else np.nan
        )

        row["sigma_u2_raw_re"] = (
            components["raw_sigma_u2"]
            if name == "RANDOM_EFFECTS"
            else np.nan
        )

        row["rho_re"] = (
            sigma_u2 / (sigma_u2 + sigma_e2)
            if name == "RANDOM_EFFECTS"
            else np.nan
        )

        rows.append(row)
        coefficients.extend(coefficient_rows)

    # --------------------------------------------------------
    # Specification tests
    # --------------------------------------------------------

    tests = [
        pooled_fe_test(
            specification,
            data,
            pooled,
            fe
        )
    ]

    tests.extend(
        random_effects_tests(
            specification,
            data,
            pooled
        )
    )

    tests.append(
        hausman_test(
            specification,
            data,
            components,
            within_beta,
            re.params[1:],
            re_model_covariance
        )
    )

    tests.append(
        mundlak_test(
            specification,
            data,
            components,
            re_x,
            re_y,
            within_beta
        )
    )

    # --------------------------------------------------------
    # Individual effects in original units
    # --------------------------------------------------------

    fe_original_beta = (
        within_beta / data["scales"]
    )

    fe_original_intercepts = (
        standardized_intercepts
        - data["means"] @ fe_original_beta
    )

    re_original = (
        data["transform"] @ re.params
    )

    verify_numeric(
        fe_original_intercepts[data["entity"]]
        + data["x"] @ fe_original_beta,
        fe_fitted,
        specification + ": FE original-scale prediction"
    )

    verify_numeric(
        re_original[0]
        + data["x"] @ re_original[1:],
        re_marginal_fitted,
        specification + ": RE original-scale prediction"
    )

    effects = []

    for i, ticker in enumerate(TICKERS):

        effects.append(
            dict(
                specification=specification,
                ticker=ticker,
                observations=int(data["counts"][i]),
                fe_intercept=float(
                    fe_original_intercepts[i]
                ),
                re_common_intercept=float(
                    re_original[0]
                ),
                re_predicted_individual_effect=float(
                    random_effect[i]
                ),
                re_conditional_intercept=float(
                    re_original[0]
                    + random_effect[i]
                ),
                re_theta=float(
                    components["theta"][i]
                ),
                re_shrinkage=float(
                    shrinkage[i]
                )
            )
        )

    # --------------------------------------------------------
    # Observation-level results
    # --------------------------------------------------------

    residual_parts = []

    for name, marginal, conditional, estimation_residual in [
        (
            "POOLED_OLS",
            pooled.fittedvalues,
            pooled.fittedvalues,
            pooled.resid
        ),
        (
            "FIXED_EFFECTS",
            fe_fitted,
            fe_fitted,
            fe.resid
        ),
        (
            "RANDOM_EFFECTS",
            re_marginal_fitted,
            re_conditional_fitted,
            re.resid
        )
    ]:

        residual = y - marginal

        conditional_residual = (
            y - conditional
        )

        verify_numeric(
            marginal + residual,
            y,
            specification + ": " + name + " residual identity"
        )

        residual_parts.append(
            pd.DataFrame(
                dict(
                    model_id=specification + "_" + name,
                    specification=specification,
                    model=name,
                    ticker=frame["ticker"].to_numpy(),
                    month=frame["month"].to_numpy(),
                    observed_excess_return=y,
                    fitted_original=marginal,
                    residual_original=residual,
                    fitted_conditional=conditional,
                    residual_conditional=conditional_residual,
                    residual_estimation_scale=estimation_residual
                )
            )
        )

    print(
        f"{specification}: "
        "Pooled OLS | FE | RE | PASS"
    )

    return (
        rows,
        coefficients,
        pd.concat(
            residual_parts,
            ignore_index=True
        ),
        tests,
        effects
    )


# ============================================================
# MODEL SELECTION DIAGNOSTICS
#
# No automatic declaration of statistical validity.
# Conflicting evidence is retained explicitly.
# ============================================================

def build_selection(tests):

    records = []

    for specification, group in tests.groupby(
        "specification"
    ):

        lookup = group.set_index("test")

        fe = lookup.loc[
            "POOLED_VS_FE_F",
            "decision"
        ]

        lm = lookup.loc[
            "BREUSCH_PAGAN_LM",
            "decision"
        ]

        honda = lookup.loc[
            "HONDA_ONE_SIDED",
            "decision"
        ]

        hausman = lookup.loc[
            "HAUSMAN_CLASSICAL",
            "decision"
        ]

        mundlak = lookup.loc[
            "MUNDLAK_CLUSTER_ROBUST",
            "decision"
        ]

        if mundlak == "REJECTED":

            indication = "FE_OR_CRE"

            note = (
                "Cluster-robust evidence against "
                "random effects orthogonality"
            )

        elif hausman == "REJECTED":

            indication = "FE_OR_CRE_REVIEW"

            note = (
                "Classical Hausman rejects RE; "
                "compare robust Mundlak evidence"
            )

        elif (
            fe == "NOT_REJECTED"
            and honda == "NOT_REJECTED"
            and mundlak == "NOT_REJECTED"
            and hausman == "NOT_REJECTED"
        ):

            indication = "POOLED_OLS_CANDIDATE"

            note = (
                "No rejection in selected tests; "
                "pooled model remains a candidate"
            )

        elif (
            honda == "REJECTED"
            and mundlak == "NOT_REJECTED"
            and hausman == "NOT_REJECTED"
        ):

            indication = "RANDOM_EFFECTS_CANDIDATE"

            note = (
                "Positive effect variance supported; "
                "orthogonality not rejected"
            )

        else:

            indication = "INCONCLUSIVE"

            note = (
                "Conflicting or unavailable tests; "
                "retain all three estimates"
            )

        records.append(
            dict(
                specification=specification,
                pooled_fe_test=fe,
                breusch_pagan_lm=lm,
                honda_test=honda,
                hausman_test=hausman,
                mundlak_test=mundlak,
                model_indication=indication,
                final_selection_confirmed=0,
                notes=note
            )
        )

    return pd.DataFrame(records)


# ============================================================
# OUTPUT VALIDATION
# ============================================================

def validate_outputs(
    models,
    coefficients,
    residuals,
    tests,
    effects,
    selection
):

    configurations = [
        (
            models,
            6,
            ["model_id"]
        ),
        (
            coefficients,
            25,
            ["model_id", "parameter"]
        ),
        (
            residuals,
            3426,
            ["model_id", "ticker", "month"]
        ),
        (
            tests,
            10,
            ["specification", "test"]
        ),
        (
            effects,
            20,
            ["specification", "ticker"]
        ),
        (
            selection,
            2,
            ["specification"]
        )
    ]

    for frame, expected, keys in configurations:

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
            f"Infinite results: {keys}"
        )

    for frame in [
        coefficients,
        residuals,
        effects,
        selection
    ]:

        require(
            not frame.isna().any().any(),
            "Unexpected missing output values"
        )

    counts = (
        residuals.groupby("model_id")
        .size().to_dict()
    )

    for row in models.itertuples(index=False):

        require(
            counts[row.model_id]
            == row.observations,
            "Residual observation count mismatch"
        )

    require(
        tests["p_value"].isna().equals(
            tests["available"].eq(0)
        ),
        "Statistical test availability mismatch"
    )

    require(
        tests["p_value"]
        .dropna().between(0, 1).all(),
        "Invalid specification test p-values"
    )

    for column in [
        "classical_p",
        "entity_cluster_p",
        "time_cluster_p"
    ]:

        require(
            coefficients[column].between(0, 1).all(),
            "Invalid coefficient p-values"
        )

    require(
        effects["re_theta"].between(
            0.0, 1.0
        ).all(),
        "Invalid RE theta values"
    )

    require(
        effects["re_shrinkage"].between(
            0.0, 1.0
        ).all(),
        "Invalid RE shrinkage values"
    )

    verify_numeric(
        residuals["fitted_original"]
        + residuals["residual_original"],
        residuals["observed_excess_return"],
        "All original residual identities"
    )

    verify_numeric(
        residuals["fitted_conditional"]
        + residuals["residual_conditional"],
        residuals["observed_excess_return"],
        "All conditional residual identities"
    )

    print("Final panel output structure: PASS")


# ============================================================
# CSV SAVE AND READ-BACK VALIDATION
# ============================================================

def save_verified_csv(frame, path):

    frame = frame.reset_index(drop=True)

    temporary = path.with_suffix(".csv.tmp")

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
        rows = list(reader)

        require(
            reader.fieldnames == frame.columns.tolist(),
            f"{path.name}: column mismatch"
        )

    require(
        len(rows) == len(frame),
        f"{path.name}: row mismatch"
    )

    errors = [0.0]

    for column in frame.columns:

        expected = frame[column]

        saved = [
            row[column]
            for row in rows
        ]

        missing = expected.isna().to_numpy(
            dtype=bool
        )

        actual_missing = np.asarray([
            value == ""
            for value in saved
        ])

        require(
            np.array_equal(
                missing,
                actual_missing
            ),
            f"{path.name}: missing mask mismatch"
        )

        if pd.api.types.is_numeric_dtype(expected):

            actual = np.asarray([
                float(value)
                if value != ""
                else np.nan
                for value in saved
            ])

            errors.append(
                verify_numeric(
                    expected.to_numpy(dtype=float),
                    actual,
                    path.name + ": " + column
                )
            )

        else:

            require(
                expected.fillna("").astype(str).tolist()
                == saved,
                f"{path.name}: text mismatch"
            )

    temporary.replace(path)

    print(
        f"{path.name}: {len(frame)} rows | PASS"
    )

    return max(errors)


# ============================================================
# METHODOLOGICAL LIMITATIONS
# ============================================================

def collect_warnings():

    messages = [
        "Only ten companies are included in each panel.",

        "Entity-cluster inference has only ten clusters and must be interpreted cautiously.",

        "Month-clustered inference is a sensitivity check, not a simultaneous two-way cluster correction.",

        "Entity clustering does not generally remove cross-sectional dependence.",

        "Month clustering does not generally remove serial dependence across months.",

        "The fundamental panel is unbalanced.",

        "The base and fundamental specifications use different samples.",

        "Fixed effects and company-specific sector effects cannot be separated in this sample.",

        "Unrestricted month fixed effects would absorb the common market regressor.",

        "Classical pooled-F, LM and Hausman tests rely on restrictive covariance assumptions.",

        "The Honda test uses an asymptotic one-sided normal reference distribution.",

        "The Mundlak clustered Wald F test is approximate with ten entities.",

        "The fundamental between regression has few residual degrees of freedom.",

        "Negative estimated random effect variances are truncated at zero and the raw estimates are preserved.",

        "Nonidentifiable or invalid Hausman and Mundlak tests retain missing p-values.",

        "Random effects variance components are estimated by weighted between and within moments.",

        "Fixed effects conditional fit is not directly comparable to random effects marginal fit.",

        "Financial filing chronology does not establish a fully point-in-time dataset.",

        "Repeated annual accounting values reduce the effective information in monthly fundamental regressors.",

        "Regression coefficients measure conditional associations, not causal effects.",

        "Specification test p-values are exploratory and unadjusted.",

        "Model indications are provisional rather than automatic final selections."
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
    print("PANEL DATA ECONOMETRICS")
    print("=" * 75, flush=True)

    print("\n01 | VERIFY SOURCE AUDITS")

    verify_sources()

    print("\n02 | LOAD PANEL DATA")

    frames = dict()

    for config in CONFIGURATIONS:

        frames[config["specification"]] = (
            load_panel(config)
        )

    # Verify that the fundamental sample is a subset
    # of the base panel with identical shared variables.

    keys = ["ticker", "month"]

    base = frames["BASE"].set_index(keys)

    fundamental = frames[
        "FUNDAMENTAL"
    ].set_index(keys)

    require(
        fundamental.index.isin(base.index).all(),
        "Fundamental sample is not a base subset"
    )

    aligned = base.loc[fundamental.index]

    for column in [
        DEPENDENT,
        *BASE_REGRESSORS
    ]:

        verify_numeric(
            aligned[column],
            fundamental[column],
            "Panel sample consistency: " + column
        )

    print("Base-fundamental sample consistency: PASS")

    print("\n03 | ESTIMATE PANEL MODELS")

    all_models = []
    all_coefficients = []
    all_residuals = []
    all_tests = []
    all_effects = []

    for config in CONFIGURATIONS:

        result = estimate_panel(
            frames[config["specification"]],
            config
        )

        models, coefficients, residuals, tests, effects = result

        all_models.extend(models)
        all_coefficients.extend(coefficients)
        all_residuals.append(residuals)
        all_tests.extend(tests)
        all_effects.extend(effects)

    models = pd.DataFrame(all_models)

    coefficients = pd.DataFrame(
        all_coefficients
    )

    residuals = pd.concat(
        all_residuals,
        ignore_index=True
    )

    tests = pd.DataFrame(all_tests)
    effects = pd.DataFrame(all_effects)

    print("\n04 | EVALUATE MODEL SPECIFICATION")

    selection = build_selection(tests)

    validate_outputs(
        models,
        coefficients,
        residuals,
        tests,
        effects,
        selection
    )

    collect_warnings()

    print("\n05 | SAVE AND VERIFY RESULTS")

    datasets = [
        (MODEL_OUTPUT, models),
        (COEFFICIENT_OUTPUT, coefficients),
        (RESIDUAL_OUTPUT, residuals),
        (TEST_OUTPUT, tests),
        (EFFECT_OUTPUT, effects),
        (SELECTION_OUTPUT, selection)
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

    available_tests = int(
        tests["available"].sum()
    )

    unavailable_tests = (
        len(tests) - available_tests
    )

    selection_summary = selection[
        [
            "specification",
            "model_indication"
        ]
    ].to_dict("records")

    report = dict(
        created_utc=datetime.now(
            timezone.utc
        ).isoformat(),

        script_version="1.0",

        status="PASS_WITH_WARNINGS",

        analysis_cutoff=CUTOFF,

        numerical_tolerance=TOLERANCE,

        rank_tolerance=RANK_TOLERANCE,

        significance_level=SIGNIFICANCE,

        parent_audit_sha256=sha256(FINAL_AUDIT),

        var_audit_sha256=sha256(VAR_AUDIT),

        companies=10,

        specifications=2,

        total_models=len(models),

        pooled_models=2,

        fixed_effects_models=2,

        random_effects_models=2,

        base_panel_observations=590,

        fundamental_panel_observations=552,

        coefficient_rows=len(coefficients),

        residual_rows=len(residuals),

        specification_test_rows=len(tests),

        available_specification_tests=available_tests,

        unavailable_specification_tests=unavailable_tests,

        individual_effect_rows=len(effects),

        model_selection_rows=len(selection),

        model_selection_summary=selection_summary,

        final_model_selection_confirmed=False,

        random_effects_estimator=(
            "Weighted within-between moment FGLS"
        ),

        primary_covariance="Entity clustered",

        sensitivity_covariance="Month clustered",

        numerical_error_definition=(
            "Absolute error for standard checks; "
            "magnitude-scaled error for selected "
            "coefficient and covariance checks."
        ),

        numerical_checks=len(NUMERICAL_ERRORS),

        max_absolute_numerical_error=maximum_error,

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
    # Actual model results
    # --------------------------------------------------------

    print("\nPANEL MODEL FIT SUMMARY")

    preview = models[
        [
            "specification",
            "model",
            "observations",
            "within_r_squared",
            "original_scale_r_squared",
            "original_scale_rmse",
            "sigma_u2_re",
            "rho_re"
        ]
    ]

    print(
        preview.to_string(
            index=False,
            float_format=lambda x: format(x, ".6f")
        )
    )

    print("\nPANEL COEFFICIENT SUMMARY")

    preview = coefficients[
        [
            "specification",
            "model",
            "parameter",
            "estimate",
            "entity_cluster_p",
            "time_cluster_p"
        ]
    ]

    print(
        preview.to_string(
            index=False,
            float_format=lambda x: format(x, ".6f")
        )
    )

    print("\nPANEL SPECIFICATION TESTS")

    preview = tests[
        [
            "specification",
            "test",
            "statistic",
            "p_value",
            "df1",
            "df2",
            "decision"
        ]
    ]

    print(
        preview.to_string(
            index=False,
            float_format=lambda x: format(x, ".6f")
        )
    )

    print("\nPANEL MODEL SELECTION SUMMARY")

    print(
        selection[
            [
                "specification",
                "model_indication"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("PANEL DATA ECONOMETRICS SUMMARY")
    print("=" * 75)

    print("Companies: 10/10")
    print("Verified source files: 2/2")
    print("Panel specifications: 2/2")
    print("Base panel observations: 590/590")
    print("Fundamental panel observations: 552/552")

    print("-" * 75)

    print("Pooled OLS models: 2/2")
    print("Fixed Effects models: 2/2")
    print("Random Effects models: 2/2")

    print(
        f"Total main panel models: {len(models)}/6"
    )

    print(
        f"Coefficient records: {len(coefficients)}/25"
    )

    print(
        f"Regression observation records: "
        f"{len(residuals)}/3426"
    )

    print(
        f"Individual effect records: {len(effects)}/20"
    )

    print(
        f"Specification test records: {len(tests)}/10"
    )

    print(
        f"Model selection records: {len(selection)}/2"
    )

    print("-" * 75)

    print("Independent OLS verification: PASS")
    print("LSDV-within equivalence: PASS")
    print("Independent random effects GLS: PASS")
    print("Entity cluster covariance verification: PASS")
    print("Month cluster covariance verification: PASS")
    print("CRE-FE slope verification: PASS")
    print("Original-unit coefficient reconstruction: PASS")
    print("Panel residual reconstruction: PASS")

    print("-" * 75)

    print(
        f"Available specification tests: "
        f"{available_tests}/10"
    )

    print(
        f"Unavailable specification tests: "
        f"{unavailable_tests}"
    )

    print("Entity clusters: 10")
    print("Final model selection confirmed: NO")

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
            f"\nPANEL ESTIMATION FAILED: {error}",
            flush=True
        )

        raise
