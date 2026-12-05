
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

BENCHMARKS = {
    "SP500": "sp500_return",
    "SPY": "spy_return"
}

WINDOWS = [1, 3, 5, 10]

ESTIMATION_DAYS = list(range(-150, -30))
EVENT_DAYS = list(range(-10, 11))

EVENT_DATES = dict(
    AAPL="2026-07-31",
    AMZN="2026-07-31",
    CAT="2026-08-04",
    GOOGL="2026-07-23",
    JNJ="2026-07-15",
    JPM="2026-07-14",
    NEE="2026-07-24",
    NEM="2026-07-24",
    WMT="2026-08-20",
    XOM="2026-07-31"
)

FINAL_AUDIT = (
    RESULTS / "final_analytical_data_audit.json"
)

PANEL_AUDIT = RESULTS / "panel_models_audit.json"

EVENT_DATA_AUDIT = (
    RESULTS / "event_dataset_audit.json"
)

EVENT_INPUT = (
    PROCESSED / "event_study_dataset.csv"
)

MODEL_OUTPUT = RESULTS / "event_study_models.csv"

ESTIMATION_OUTPUT = (
    RESULTS / "event_estimation_residuals.csv"
)

AR_OUTPUT = RESULTS / "event_abnormal_returns.csv"

CAR_OUTPUT = (
    RESULTS / "event_cumulative_abnormal_returns.csv"
)

AAR_OUTPUT = (
    RESULTS / "event_average_abnormal_returns.csv"
)

CAAR_OUTPUT = (
    RESULTS / "event_caar_window_results.csv"
)

COVARIANCE_OUTPUT = (
    RESULTS / "event_residual_covariance.csv"
)

COMPARISON_OUTPUT = (
    RESULTS / "event_benchmark_comparison.csv"
)

AUDIT_OUTPUT = RESULTS / "event_study_audit.json"

SOURCE_HASHES = {}

WARNINGS = []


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
# VERIFY APPROVED SOURCES
# ============================================================

def verify_sources():

    final = read_json(FINAL_AUDIT)
    panel = read_json(PANEL_AUDIT)
    event = read_json(EVENT_DATA_AUDIT)

    accepted = (
        "PASS",
        "PASS_WITH_WARNINGS",
        "PASS_WITH_LIMITATIONS"
    )

    for label, audit in [
        ("Final analytical audit", final),
        ("Panel models", panel),
        ("Event dataset", event)
    ]:

        require(
            audit["status"] in accepted,
            f"{label}: previous audit failed"
        )

        require(
            audit["error_count"] == 0,
            f"{label}: previous errors"
        )

    for audit in [final, panel]:

        require(
            audit["analysis_cutoff"] == CUTOFF,
            "Previous audit cutoff mismatch"
        )

        require(
            audit["max_absolute_numerical_error"]
            <= TOLERANCE,
            "Previous numerical tolerance exceeded"
        )

    require(
        final["ready_for_model_estimation"] is True,
        "Analytical data not approved"
    )

    require(
        panel["parent_audit_sha256"]
        == sha256(FINAL_AUDIT),
        "Panel parent audit mismatch"
    )

    require(
        panel["total_models"] == 6,
        "Panel estimation incomplete"
    )

    require(
        event["total_rows"] == 1410
        and event["estimation_rows"] == 1200
        and event["event_rows"] == 210,
        "Event dataset coverage mismatch"
    )

    require(
        event["accepted_companies"] == 10,
        "Event company coverage mismatch"
    )

    key = relative(EVENT_INPUT)

    require(
        EVENT_INPUT.is_file(),
        "Missing event study dataset"
    )

    actual = sha256(EVENT_INPUT)

    require(
        actual == event["output_sha256"],
        "Event dataset audit SHA-256 mismatch"
    )

    require(
        actual == final["verified_file_sha256"][key],
        "Final analytical audit SHA-256 mismatch"
    )

    SOURCE_HASHES[key] = actual

    print("Final analytical audit: PASS")
    print("Panel models audit: PASS")
    print("Event dataset audit: PASS")
    print("Event dataset SHA-256: PASS")


# ============================================================
# LOAD AND VALIDATE EVENT DATA
# ============================================================

def load_event_data():

    frame = pd.read_csv(
        EVENT_INPUT,
        encoding="utf-8-sig"
    )

    required = [
        "ticker",
        "company",
        "event_type",
        "publication_date",
        "market_phase",
        "event_trading_date",
        "relative_day",
        "session_date",
        "previous_session_date",
        "window_type",
        "main_window",
        "window_3",
        "window_5",
        "window_10",
        "stock_return",
        "sp500_return",
        "spy_return",
        "stock_close",
        "stock_previous_close",
        "sp500_close",
        "sp500_previous_close",
        "spy_close",
        "spy_previous_close",
        "sec_accession_number",
        "sec_release_url",
        "publication_source_url"
    ]

    require(
        set(required) <= set(frame.columns),
        "Required Event Study columns missing"
    )

    require(
        len(frame) == 1410,
        "Expected 1410 event observations"
    )

    require(
        set(frame["ticker"]) == set(TICKERS),
        "Incorrect event company coverage"
    )

    require(
        not frame[required].isna().any().any(),
        "Missing required event values"
    )

    require(
        not frame.duplicated(
            ["ticker", "relative_day"]
        ).any(),
        "Duplicate event-time keys"
    )

    require(
        not frame.duplicated(
            ["ticker", "session_date"]
        ).any(),
        "Duplicate calendar-time keys"
    )

    require(
        frame["event_type"]
        .eq("EARNINGS_ANNOUNCEMENT").all(),
        "Unexpected event type"
    )

    require(
        frame["market_phase"]
        .isin(["BMO", "AMC"]).all(),
        "Invalid event market phase"
    )

    for column in [
        "session_date",
        "previous_session_date",
        "publication_date",
        "event_trading_date"
    ]:

        dates = pd.to_datetime(
            frame[column],
            format="%Y-%m-%d",
            errors="raise"
        )

        require(
            not dates.isna().any(),
            f"Missing dates: {column}"
        )

        require(
            dates.max() <= pd.Timestamp(CUTOFF),
            f"Cutoff exceeded: {column}"
        )

    require(
        (
            frame["previous_session_date"]
            < frame["session_date"]
        ).all(),
        "Invalid return chronology"
    )

    # Reconstruct every stored simple return.

    for prefix in ["stock", "sp500", "spy"]:

        current = frame[
            prefix + "_close"
        ].to_numpy(dtype=float)

        previous_close = frame[
            prefix + "_previous_close"
        ].to_numpy(dtype=float)

        require(
            np.isfinite(current).all()
            and np.isfinite(previous_close).all()
            and (current > 0).all()
            and (previous_close > 0).all(),
            f"{prefix}: invalid price observations"
        )

        reconstructed = (
            current / previous_close - 1.0
        )

        verify_numeric(
            frame[prefix + "_return"],
            reconstructed,
            prefix + ": return reconstruction"
        )

    frame = frame.sort_values(
        ["ticker", "relative_day"]
    ).reset_index(drop=True)

    for ticker, group in frame.groupby("ticker"):

        estimation = group.loc[
            group["window_type"].eq("ESTIMATION")
        ]

        event = group.loc[
            group["window_type"].eq("EVENT")
        ]

        require(
            estimation["relative_day"].tolist()
            == ESTIMATION_DAYS,
            f"{ticker}: estimation window mismatch"
        )

        require(
            event["relative_day"].tolist()
            == EVENT_DAYS,
            f"{ticker}: event window mismatch"
        )

        require(
            len(group) == 141,
            f"{ticker}: total sample mismatch"
        )

        require(
            group["event_trading_date"]
            .eq(EVENT_DATES[ticker]).all(),
            f"{ticker}: event date mismatch"
        )

        require(
            event.loc[
                event["relative_day"].eq(0),
                "session_date"
            ].iloc[0] == EVENT_DATES[ticker],
            f"{ticker}: incorrect day zero"
        )

        require(
            estimation["session_date"].max()
            < event["session_date"].min(),
            f"{ticker}: overlapping estimation and event windows"
        )

        require(
            estimation["session_date"]
            .is_monotonic_increasing
            and event["session_date"]
            .is_monotonic_increasing,
            f"{ticker}: unordered sessions"
        )

        for block in [estimation, event]:

            require(
                block["previous_session_date"]
                .iloc[1:].tolist()
                == block["session_date"]
                .iloc[:-1].tolist(),
                f"{ticker}: discontinuous session sequence"
            )

        require(
            group["publication_date"].nunique() == 1
            and group["market_phase"].nunique() == 1
            and group["sec_accession_number"].nunique() == 1,
            f"{ticker}: inconsistent event metadata"
        )

        publication = group[
            "publication_date"
        ].iloc[0]

        phase = group["market_phase"].iloc[0]

        if phase == "BMO":

            require(
                publication == EVENT_DATES[ticker],
                f"{ticker}: BMO date mismatch"
            )

        else:

            require(
                publication < EVENT_DATES[ticker],
                f"{ticker}: AMC date mismatch"
            )

        for width, flag in [
            (1, "main_window"),
            (3, "window_3"),
            (5, "window_5"),
            (10, "window_10")
        ]:

            expected = (
                group["window_type"].eq("EVENT")
                & group["relative_day"].abs().le(width)
            ).astype(int)

            require(
                np.array_equal(
                    group[flag].to_numpy(),
                    expected.to_numpy()
                ),
                f"{ticker}: invalid {flag}"
            )

    require(
        frame["event_trading_date"].nunique() == 7,
        "Unexpected number of unique event dates"
    )

    print("Companies: 10/10")
    print("Estimation observations: 1200/1200")
    print("Event observations: 210/210")
    print("Price-return reconstruction: PASS")
    print("Unique event dates: 7")

    return frame


# ============================================================
# MARKET MODEL ESTIMATION
#
# R_i = alpha + beta * R_market + epsilon
#
# OLS estimation uses only days -150 to -31.
# ============================================================

def estimate_market_model(group, benchmark, column):

    ticker = group["ticker"].iloc[0]

    model_id = ticker + "_" + benchmark

    estimation = group.loc[
        group["window_type"].eq("ESTIMATION")
    ].reset_index(drop=True)

    event = group.loc[
        group["window_type"].eq("EVENT")
    ].reset_index(drop=True)

    x = estimation[column].to_numpy(dtype=float)
    y = estimation["stock_return"].to_numpy(dtype=float)

    n = len(y)

    design = np.column_stack([
        np.ones(n),
        x
    ])

    require(
        np.linalg.matrix_rank(design) == 2,
        f"{model_id}: singular design"
    )

    model = sm.OLS(
        y,
        design,
        missing="raise"
    ).fit()

    # Independent closed-form coefficients.

    x_mean = math.fsum(x) / n
    y_mean = math.fsum(y) / n

    beta = (
        math.fsum(
            (float(a) - x_mean)
            * (float(b) - y_mean)
            for a, b in zip(x, y)
        )
        / math.fsum(
            (float(value) - x_mean) ** 2
            for value in x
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
        model_id + ": independent OLS"
    )

    residuals = y - design @ parameters

    verify_numeric(
        model.resid,
        residuals,
        model_id + ": estimation residuals"
    )

    sigma2 = float(
        residuals @ residuals / (n - 2)
    )

    require(
        sigma2 > 0,
        f"{model_id}: invalid residual variance"
    )

    verify_numeric(
        [model.mse_resid],
        [sigma2],
        model_id + ": residual variance"
    )

    inverse = np.linalg.solve(
        design.T @ design,
        np.eye(2)
    )

    event_design = np.column_stack([
        np.ones(len(event)),
        event[column].to_numpy(dtype=float)
    ])

    expected = event_design @ parameters

    actual = event[
        "stock_return"
    ].to_numpy(dtype=float)

    abnormal = actual - expected

    verify_numeric(
        expected + abnormal,
        actual,
        model_id + ": abnormal return identity"
    )

    # Prediction-error covariance includes uncertainty
    # in the estimated intercept and market beta.

    event_covariance = sigma2 * (
        np.eye(len(event))
        + event_design @ inverse @ event_design.T
    )

    verify_numeric(
        event_covariance,
        event_covariance.T,
        model_id + ": event covariance symmetry"
    )

    require(
        np.linalg.eigvalsh(
            event_covariance
        ).min() > 0,
        "Invalid event forecast covariance"
    )

    ar_se = np.sqrt(
        np.diag(event_covariance)
    )

    ar_t = abnormal / ar_se

    ar_p = 2.0 * stats.t.sf(
        np.abs(ar_t),
        df=n - 2
    )

    critical = stats.t.ppf(
        1.0 - SIGNIFICANCE / 2.0,
        df=n - 2
    )

    estimation_frame = pd.DataFrame(
        dict(
            model_id=model_id,
            ticker=ticker,
            benchmark=benchmark,
            session_date=estimation[
                "session_date"
            ].to_numpy(),
            relative_day=estimation[
                "relative_day"
            ].to_numpy(),
            stock_return=y,
            market_return=x,
            fitted_return=design @ parameters,
            residual=residuals
        )
    )

    ar_frame = pd.DataFrame(
        dict(
            model_id=model_id,
            ticker=ticker,
            benchmark=benchmark,
            event_trading_date=EVENT_DATES[ticker],
            session_date=event[
                "session_date"
            ].to_numpy(),
            relative_day=event[
                "relative_day"
            ].to_numpy(),
            actual_return=actual,
            market_return=event[
                column
            ].to_numpy(dtype=float),
            expected_return=expected,
            abnormal_return=abnormal,
            abnormal_return_se=ar_se,
            abnormal_return_t=ar_t,
            abnormal_return_p=ar_p,
            abnormal_return_ci_low=(
                abnormal - critical * ar_se
            ),
            abnormal_return_ci_high=(
                abnormal + critical * ar_se
            ),
            car_from_minus_10=np.cumsum(abnormal)
        )
    )

    model_record = dict(
        model_id=model_id,
        ticker=ticker,
        company=group["company"].iloc[0],
        benchmark=benchmark,
        event_type=group["event_type"].iloc[0],
        publication_date=group[
            "publication_date"
        ].iloc[0],
        market_phase=group["market_phase"].iloc[0],
        event_trading_date=EVENT_DATES[ticker],
        estimation_observations=n,
        event_observations=len(event),
        estimation_start=estimation[
            "session_date"
        ].iloc[0],
        estimation_end=estimation[
            "session_date"
        ].iloc[-1],
        alpha=float(alpha),
        beta=float(beta),
        alpha_classical_se=float(model.bse[0]),
        beta_classical_se=float(model.bse[1]),
        alpha_classical_p=float(model.pvalues[0]),
        beta_classical_p=float(model.pvalues[1]),
        r_squared=float(model.rsquared),
        adjusted_r_squared=float(model.rsquared_adj),
        residual_variance=sigma2,
        residual_std=math.sqrt(sigma2),
        sec_accession_number=group[
            "sec_accession_number"
        ].iloc[0],
        sec_release_url=group[
            "sec_release_url"
        ].iloc[0],
        publication_source_url=group[
            "publication_source_url"
        ].iloc[0]
    )

    state = dict(
        ticker=ticker,
        benchmark=benchmark,
        estimation=estimation,
        event=event,
        design=design,
        inverse=inverse,
        event_design=event_design,
        event_covariance=event_covariance,
        abnormal=abnormal,
        residuals=residuals,
        sigma2=sigma2
    )

    print(
        f"  {model_id:15s} | "
        f"Beta={beta:.5f} | "
        f"R2={model.rsquared:.5f} | PASS"
    )

    return (
        model_record,
        estimation_frame,
        ar_frame,
        state
    )


# ============================================================
# INDIVIDUAL CAR ESTIMATION
# ============================================================

def calculate_car(state, width):

    days = state["event"][
        "relative_day"
    ].to_numpy()

    mask = np.abs(days) <= width

    abnormal = state["abnormal"]

    selected = abnormal[mask]

    length = int(mask.sum())

    require(
        length == 2 * width + 1,
        "Invalid CAR window length"
    )

    car = float(np.sum(selected))

    verify_numeric(
        [car],
        [math.fsum(selected)],
        "Independent CAR sum"
    )

    covariance = state["event_covariance"]

    variance = float(
        covariance[np.ix_(mask, mask)].sum()
    )

    summed_design = state[
        "event_design"
    ][mask].sum(axis=0)

    independent_variance = (
        state["sigma2"]
        * (
            length
            + summed_design
            @ state["inverse"]
            @ summed_design
        )
    )

    verify_numeric(
        [variance],
        [independent_variance],
        "CAR forecast-error variance"
    )

    require(
        variance > 0,
        "Invalid CAR variance"
    )

    standard_error = math.sqrt(variance)

    t_value = car / standard_error

    p_value = float(
        2.0 * stats.t.sf(
            abs(t_value),
            df=118
        )
    )

    critical = stats.t.ppf(
        1.0 - SIGNIFICANCE / 2.0,
        df=118
    )

    return dict(
        ticker=state["ticker"],
        benchmark=state["benchmark"],
        event_trading_date=EVENT_DATES[
            state["ticker"]
        ],
        window=f"[-{width},+{width}]",
        window_start=-width,
        window_end=width,
        window_observations=length,
        primary_window=int(width == 1),
        car=car,
        car_variance=variance,
        car_se=standard_error,
        car_t=t_value,
        car_p=p_value,
        car_ci_low=(
            car - critical * standard_error
        ),
        car_ci_high=(
            car + critical * standard_error
        ),
        significant_raw=int(
            p_value < SIGNIFICANCE
        )
    )


# ============================================================
# MULTIPLE TESTING CORRECTION
#
# Separate families:
# benchmark x window, ten companies per family.
# ============================================================

def correct_car_tests(cars):

    cars = cars.copy()

    cars["car_p_holm"] = np.nan
    cars["car_p_fdr_bh"] = np.nan
    cars["significant_holm"] = 0
    cars["significant_fdr_bh"] = 0

    families = 0

    for key, group in cars.groupby(
        ["benchmark", "window"]
    ):

        require(
            len(group) == 10,
            "Incorrect CAR hypothesis family"
        )

        p_values = group[
            "car_p"
        ].to_numpy(dtype=float)

        for method, suffix in [
            ("holm", "holm"),
            ("fdr_bh", "fdr_bh")
        ]:

            reject, adjusted, _, _ = (
                multipletests(
                    p_values,
                    alpha=SIGNIFICANCE,
                    method=method
                )
            )

            cars.loc[
                group.index,
                "car_p_" + suffix
            ] = adjusted

            cars.loc[
                group.index,
                "significant_" + suffix
            ] = reject.astype(int)

        families += 1

    require(
        families == 8,
        "Expected eight CAR hypothesis families"
    )

    return cars, families


# ============================================================
# CROSS-SECTIONAL RESIDUAL COVARIANCE
#
# Correlation is estimated using common calendar dates.
# All ten companies share 93 estimation sessions.
# ============================================================

def estimate_cross_covariance(states, benchmark):

    residual_series = {}

    for ticker in TICKERS:

        state = states[ticker]

        residual_series[ticker] = pd.Series(
            state["residuals"],
            index=state["estimation"][
                "session_date"
            ].tolist()
        )

    aligned = pd.DataFrame(
        residual_series
    )[TICKERS].dropna()

    require(
        len(aligned) == 93,
        "Unexpected common estimation calendar"
    )

    correlations = aligned.corr().to_numpy(
        dtype=float
    )

    independent = np.corrcoef(
        aligned.to_numpy(dtype=float),
        rowvar=False
    )

    verify_numeric(
        correlations,
        independent,
        benchmark + ": residual correlations"
    )

    sigmas = np.asarray([
        math.sqrt(states[ticker]["sigma2"])
        for ticker in TICKERS
    ])

    covariance = (
        correlations * np.outer(sigmas, sigmas)
    )

    verify_numeric(
        np.diag(covariance),
        sigmas ** 2,
        benchmark + ": residual covariance diagonal"
    )

    require(
        np.linalg.eigvalsh(covariance).min()
        >= -TOLERANCE,
        "Residual covariance not PSD"
    )

    records = []

    for i, ticker_i in enumerate(TICKERS):

        for j, ticker_j in enumerate(TICKERS):

            records.append(
                dict(
                    benchmark=benchmark,
                    ticker_i=ticker_i,
                    ticker_j=ticker_j,
                    common_estimation_sessions=len(aligned),
                    residual_correlation=float(
                        correlations[i, j]
                    ),
                    residual_covariance=float(
                        covariance[i, j]
                    )
                )
            )

    return (
        covariance,
        records,
        len(aligned)
    )


# ============================================================
# CALENDAR-TIME LINEAR WEIGHTS
#
# CAR includes event-period disturbances and uncertainty
# from estimation-period disturbances.
#
# The calendar weights permit explicit treatment
# of overlapping event and estimation dates.
# ============================================================

def calendar_weights(state, mask):

    event_design = state["event_design"]

    summed_design = event_design[
        mask
    ].sum(axis=0)

    estimation_weights = -(
        state["design"]
        @ state["inverse"]
        @ summed_design
    )

    weights = {}

    for date, weight in zip(
        state["estimation"]["session_date"],
        estimation_weights
    ):

        weights[date] = float(weight)

    for date in state["event"].loc[
        mask,
        "session_date"
    ]:

        require(
            date not in weights,
            "Estimation-event overlap within company"
        )

        weights[date] = 1.0

    # Verify the variance implied by calendar weights.

    variance = (
        state["sigma2"]
        * math.fsum(
            value ** 2
            for value in weights.values()
        )
    )

    expected_variance = float(
        state["event_covariance"][
            np.ix_(mask, mask)
        ].sum()
    )

    verify_numeric(
        [variance],
        [expected_variance],
        "Calendar-weight variance identity"
    )

    return weights


# ============================================================
# DEPENDENCE-AWARE AGGREGATE VARIANCE
#
# Assumptions:
# - stationary contemporaneous residual covariance
# - zero cross-date residual covariance
# - constant covariance outside the estimation period
#
# This is a supplementary model-based sensitivity test.
# ============================================================

def aggregate_statistics(
    states,
    covariance,
    lower,
    upper
):

    values = []
    variances = []
    all_weights = {}

    for ticker in TICKERS:

        state = states[ticker]

        days = state[
            "event"
        ]["relative_day"].to_numpy()

        mask = (
            (days >= lower)
            & (days <= upper)
        )

        require(
            int(mask.sum()) == upper - lower + 1,
            "Invalid aggregate event window"
        )

        value = float(
            state["abnormal"][mask].sum()
        )

        values.append(value)

        variance = float(
            state["event_covariance"][
                np.ix_(mask, mask)
            ].sum()
        )

        variances.append(variance)

        all_weights[ticker] = (
            calendar_weights(
                state,
                mask
            )
        )

    values = np.asarray(
        values,
        dtype=float
    )

    n = len(values)

    mean = float(values.mean())

    cross_se = float(
        values.std(ddof=1) / math.sqrt(n)
    )

    require(
        cross_se > 0,
        "Zero cross-sectional variation"
    )

    cross_t = mean / cross_se

    cross_p = float(
        2.0 * stats.t.sf(
            abs(cross_t),
            df=n - 1
        )
    )

    # Naive model-based variance assumes
    # independent companies.

    independent_variance = (
        math.fsum(variances) / n ** 2
    )

    independent_se = math.sqrt(
        independent_variance
    )

    independent_z = mean / independent_se

    independent_p = float(
        2.0 * stats.norm.sf(
            abs(independent_z)
        )
    )

    # Calendar-aligned weights across all companies.

    weight_matrix = pd.DataFrame(
        all_weights
    ).fillna(0.0)[TICKERS].to_numpy(
        dtype=float
    )

    overlap_matrix = (
        weight_matrix.T @ weight_matrix
    )

    individual_covariance = (
        covariance * overlap_matrix
    )

    verify_numeric(
        np.diag(individual_covariance),
        variances,
        "Aggregate covariance diagonal"
    )

    dependence_variance = float(
        individual_covariance.sum() / n ** 2
    )

    direct_variance = float(
        np.sum(
            (weight_matrix @ covariance)
            * weight_matrix
        ) / n ** 2
    )

    verify_numeric(
        [dependence_variance],
        [direct_variance],
        "Independent aggregate variance"
    )

    require(
        dependence_variance > 0,
        "Nonpositive aggregate variance"
    )

    dependence_se = math.sqrt(
        dependence_variance
    )

    dependence_z = (
        mean / dependence_se
    )

    dependence_p = float(
        2.0 * stats.norm.sf(
            abs(dependence_z)
        )
    )

    # Two-sided exact sign test.
    # Zero CAR values are excluded.
    # Assumes independent signs.

    nonzero = values[values != 0.0]

    positive = int(
        (nonzero > 0).sum()
    )

    sign_p = (
        float(
            stats.binomtest(
                positive,
                len(nonzero),
                0.5
            ).pvalue
        )
        if len(nonzero)
        else 1.0
    )

    critical = stats.norm.ppf(
        1.0 - SIGNIFICANCE / 2.0
    )

    return dict(
        companies=n,
        mean_abnormal_return=mean,
        median_abnormal_return=float(
            np.median(values)
        ),
        positive_companies=int(
            (values > 0).sum()
        ),
        negative_companies=int(
            (values < 0).sum()
        ),
        zero_companies=int(
            (values == 0).sum()
        ),
        cross_sectional_se=cross_se,
        cross_sectional_t=cross_t,
        cross_sectional_p=cross_p,
        independence_assumed_se=independent_se,
        independence_assumed_z=independent_z,
        independence_assumed_p=independent_p,
        calendar_covariance_se=dependence_se,
        calendar_covariance_z=dependence_z,
        calendar_covariance_p=dependence_p,
        calendar_covariance_ci_low=(
            mean - critical * dependence_se
        ),
        calendar_covariance_ci_high=(
            mean + critical * dependence_se
        ),
        dependence_variance_ratio=(
            dependence_variance
            / independent_variance
        ),
        sign_test_p=sign_p,
        sign_test_observations=len(nonzero)
    )


# ============================================================
# AAR AND CAAR
# ============================================================

def build_aggregate_results(
    states_by_benchmark
):

    aar_records = []
    caar_records = []
    covariance_records = []

    common_sessions = {}

    for benchmark, states in (
        states_by_benchmark.items()
    ):

        covariance, records, sessions = (
            estimate_cross_covariance(
                states,
                benchmark
            )
        )

        covariance_records.extend(records)

        common_sessions[benchmark] = sessions

        cumulative = 0.0

        for day in EVENT_DAYS:

            result = aggregate_statistics(
                states,
                covariance,
                day,
                day
            )

            aar = result[
                "mean_abnormal_return"
            ]

            cumulative += aar

            independently_cumulative = (
                aggregate_statistics(
                    states,
                    covariance,
                    -10,
                    day
                )
            )

            verify_numeric(
                [cumulative],
                [
                    independently_cumulative[
                        "mean_abnormal_return"
                    ]
                ],
                benchmark + ": CAAR path identity"
            )

            aar_records.append(
                dict(
                    benchmark=benchmark,
                    relative_day=day,
                    aar=aar,
                    caar_from_minus_10=cumulative,
                    caar_calendar_covariance_se=(
                        independently_cumulative[
                            "calendar_covariance_se"
                        ]
                    ),
                    caar_calendar_covariance_p=(
                        independently_cumulative[
                            "calendar_covariance_p"
                        ]
                    ),
                    **result
                )
            )

        for width in WINDOWS:

            result = aggregate_statistics(
                states,
                covariance,
                -width,
                width
            )

            caar_records.append(
                dict(
                    benchmark=benchmark,
                    window=f"[-{width},+{width}]",
                    window_start=-width,
                    window_end=width,
                    primary_window=int(width == 1),
                    caar=result[
                        "mean_abnormal_return"
                    ],
                    **result
                )
            )

        print(
            f"{benchmark}: "
            f"{sessions} common estimation sessions | "
            "AAR and CAAR | PASS"
        )

    return (
        pd.DataFrame(aar_records),
        pd.DataFrame(caar_records),
        pd.DataFrame(covariance_records),
        common_sessions
    )


# ============================================================
# BENCHMARK SENSITIVITY
# ============================================================

def compare_benchmarks(cars):

    primary = cars.loc[
        cars["benchmark"].eq("SP500")
    ].copy()

    sensitivity = cars.loc[
        cars["benchmark"].eq("SPY")
    ].copy()

    columns = [
        "ticker",
        "window",
        "window_start",
        "window_end",
        "car",
        "car_p",
        "car_p_holm",
        "car_p_fdr_bh",
        "significant_holm",
        "significant_fdr_bh"
    ]

    primary = primary[columns]

    sensitivity = sensitivity[columns]

    keys = [
        "ticker",
        "window",
        "window_start",
        "window_end"
    ]

    comparison = primary.merge(
        sensitivity,
        on=keys,
        suffixes=("_sp500", "_spy"),
        validate="one_to_one"
    )

    comparison["car_difference"] = (
        comparison["car_spy"]
        - comparison["car_sp500"]
    )

    comparison["absolute_car_difference"] = (
        comparison["car_difference"].abs()
    )

    comparison["same_car_sign"] = (
        np.sign(comparison["car_sp500"])
        == np.sign(comparison["car_spy"])
    ).astype(int)

    comparison["same_holm_decision"] = (
        comparison["significant_holm_sp500"]
        == comparison["significant_holm_spy"]
    ).astype(int)

    comparison["same_fdr_decision"] = (
        comparison["significant_fdr_bh_sp500"]
        == comparison["significant_fdr_bh_spy"]
    ).astype(int)

    return comparison


# ============================================================
# FINAL STRUCTURAL VALIDATION
# ============================================================

def validate_outputs(
    models,
    estimation,
    ar,
    cars,
    aar,
    caar,
    covariance,
    comparison
):

    checks = [
        (
            models, 20,
            ["model_id"]
        ),
        (
            estimation, 2400,
            ["model_id", "relative_day"]
        ),
        (
            ar, 420,
            ["model_id", "relative_day"]
        ),
        (
            cars, 80,
            ["ticker", "benchmark", "window"]
        ),
        (
            aar, 42,
            ["benchmark", "relative_day"]
        ),
        (
            caar, 8,
            ["benchmark", "window"]
        ),
        (
            covariance, 200,
            ["benchmark", "ticker_i", "ticker_j"]
        ),
        (
            comparison, 40,
            ["ticker", "window"]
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

    require(
        models["estimation_observations"]
        .eq(120).all(),
        "Incomplete estimation samples"
    )

    require(
        models["event_observations"]
        .eq(21).all(),
        "Incomplete event samples"
    )

    for model_id, group in estimation.groupby(
        "model_id"
    ):

        require(
            group["relative_day"].tolist()
            == ESTIMATION_DAYS,
            f"{model_id}: estimation coverage mismatch"
        )

    for model_id, group in ar.groupby(
        "model_id"
    ):

        require(
            group["relative_day"].tolist()
            == EVENT_DAYS,
            f"{model_id}: event coverage mismatch"
        )

    for column in [
        "car_p",
        "car_p_holm",
        "car_p_fdr_bh"
    ]:

        require(
            cars[column].between(0, 1).all(),
            "Invalid CAR probability"
        )

    for column in [
        "car_p_holm",
        "car_p_fdr_bh"
    ]:

        require(
            (
                cars[column]
                >= cars["car_p"] - TOLERANCE
            ).all(),
            "Invalid multiple testing adjustment"
        )

    require(
        len(cars.loc[cars["primary_window"].eq(1)])
        == 20,
        "Incorrect primary CAR coverage"
    )

    verify_numeric(
        ar["expected_return"]
        + ar["abnormal_return"],
        ar["actual_return"],
        "All abnormal return identities"
    )

    for row in caar.itertuples(index=False):

        selected = cars.loc[
            cars["benchmark"].eq(row.benchmark)
            & cars["window"].eq(row.window)
        ]

        require(
            len(selected) == 10,
            "CAAR company coverage mismatch"
        )

        verify_numeric(
            [row.caar],
            [selected["car"].mean()],
            "CAAR mean-CAR identity"
        )

        selected_aar = aar.loc[
            aar["benchmark"].eq(row.benchmark)
            & aar["relative_day"].between(
                row.window_start,
                row.window_end
            )
        ]

        verify_numeric(
            [row.caar],
            [selected_aar["aar"].sum()],
            "CAAR cumulative-AAR identity"
        )

    for frame in [aar, caar]:

        for column in frame.columns:

            if column.endswith("_p"):

                require(
                    frame[column].between(0, 1).all(),
                    f"Invalid aggregate probability: {column}"
                )

    print("Final Event Study structure: PASS")


# ============================================================
# METHODOLOGICAL LIMITATIONS
# ============================================================

def collect_warnings():

    messages = [
        "Only one earnings announcement is analyzed per company.",

        "The sample contains ten companies and seven unique event dates.",

        "Event windows may overlap in calendar time.",

        "The market model is estimated over 120 prior trading sessions.",

        "The primary event window is [-1,+1]; longer windows are sensitivity analyses.",

        "SP500 is a price index while adjusted stock and SPY returns may have different constructions.",

        "Classical individual AR and CAR inference assumes stable disturbance variance and no serial dependence.",

        "Event-induced volatility may affect classical significance tests.",

        "Cross-sectional t and sign tests assume independent company-level observations.",

        "Residual correlations are estimated over 93 common estimation sessions.",

        "Calendar covariance tests account for contemporaneous dependence and overlapping calendar dates.",

        "Calendar covariance tests assume zero cross-date residual covariance.",

        "Calendar covariance tests assume stable residual covariance and use approximate normal inference.",

        "The dependence-aware test is supplementary and is not the Kolari-Pynnonen test.",

        "Holm and FDR corrections apply separately within each benchmark-window CAR family.",

        "Daily AR and aggregate AAR and CAAR p-values are exploratory and unadjusted.",

        "Longer event windows are more susceptible to unrelated market and company news.",

        "The analysis does not measure earnings surprises relative to analyst expectations.",

        "Abnormal returns do not establish causal attribution to earnings announcements.",

        "Adjusted historical prices and event-time metadata are inherited from the frozen source dataset."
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
    print("EVENT STUDY - EARNINGS ANNOUNCEMENTS")
    print("=" * 75, flush=True)

    # --------------------------------------------------------
    # 01. Verify sources
    # --------------------------------------------------------

    print("\n01 | VERIFY SOURCE AUDITS")

    verify_sources()

    # --------------------------------------------------------
    # 02. Load event data
    # --------------------------------------------------------

    print("\n02 | LOAD VERIFIED EVENT DATA")

    frame = load_event_data()

    # --------------------------------------------------------
    # 03. Estimate market models
    # --------------------------------------------------------

    print("\n03 | ESTIMATE MARKET MODELS")

    all_models = []
    all_estimation = []
    all_ar = []
    all_cars = []

    states_by_benchmark = {
        benchmark: {}
        for benchmark in BENCHMARKS
    }

    for benchmark, column in BENCHMARKS.items():

        for ticker, group in frame.groupby(
            "ticker"
        ):

            model, estimation, ar, state = (
                estimate_market_model(
                    group,
                    benchmark,
                    column
                )
            )

            all_models.append(model)
            all_estimation.append(estimation)
            all_ar.append(ar)

            states_by_benchmark[
                benchmark
            ][ticker] = state

            for width in WINDOWS:

                all_cars.append(
                    calculate_car(
                        state,
                        width
                    )
                )

    models = pd.DataFrame(all_models)

    estimation = pd.concat(
        all_estimation,
        ignore_index=True
    )

    ar = pd.concat(
        all_ar,
        ignore_index=True
    )

    cars = pd.DataFrame(all_cars)

    # --------------------------------------------------------
    # 04. Multiple testing
    # --------------------------------------------------------

    print("\n04 | CORRECT MULTIPLE CAR TESTS")

    cars, families = correct_car_tests(
        cars
    )

    print(
        f"Hypothesis families: {families}/8"
    )

    # --------------------------------------------------------
    # 05. Aggregate results
    # --------------------------------------------------------

    print("\n05 | ESTIMATE AAR AND CAAR")

    (
        aar,
        caar,
        covariance,
        common_sessions
    ) = build_aggregate_results(
        states_by_benchmark
    )

    # --------------------------------------------------------
    # 06. Benchmark sensitivity and validation
    # --------------------------------------------------------

    print("\n06 | BENCHMARK SENSITIVITY")

    comparison = compare_benchmarks(
        cars
    )

    validate_outputs(
        models,
        estimation,
        ar,
        cars,
        aar,
        caar,
        covariance,
        comparison
    )

    collect_warnings()

    # --------------------------------------------------------
    # 07. Save verified outputs
    # --------------------------------------------------------

    print("\n07 | SAVE AND VERIFY RESULTS")

    datasets = [
        (MODEL_OUTPUT, models),
        (ESTIMATION_OUTPUT, estimation),
        (AR_OUTPUT, ar),
        (CAR_OUTPUT, cars),
        (AAR_OUTPUT, aar),
        (CAAR_OUTPUT, caar),
        (COVARIANCE_OUTPUT, covariance),
        (COMPARISON_OUTPUT, comparison)
    ]

    saved_errors = []

    for path, dataset in datasets:

        saved_errors.append(
            save_verified_csv(
                dataset,
                path
            )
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
    # 08. Statistical summary
    # --------------------------------------------------------

    primary_cars = cars.loc[
        cars["primary_window"].eq(1)
        & cars["benchmark"].eq("SP500")
    ]

    primary_caar = caar.loc[
        caar["primary_window"].eq(1)
        & caar["benchmark"].eq("SP500")
    ].iloc[0]

    summary = dict(
        significant_car_raw=int(
            cars["significant_raw"].sum()
        ),

        significant_car_holm=int(
            cars["significant_holm"].sum()
        ),

        significant_car_fdr=int(
            cars["significant_fdr_bh"].sum()
        ),

        significant_primary_car_raw=int(
            primary_cars["significant_raw"].sum()
        ),

        significant_primary_car_holm=int(
            primary_cars["significant_holm"].sum()
        ),

        significant_primary_car_fdr=int(
            primary_cars["significant_fdr_bh"].sum()
        ),

        significant_caar_calendar_tests=int(
            caar["calendar_covariance_p"]
            .lt(SIGNIFICANCE).sum()
        ),

        same_car_sign=int(
            comparison["same_car_sign"].sum()
        ),

        same_holm_decision=int(
            comparison["same_holm_decision"].sum()
        ),

        same_fdr_decision=int(
            comparison["same_fdr_decision"].sum()
        ),

        primary_caar=float(
            primary_caar["caar"]
        ),

        primary_caar_cross_sectional_p=float(
            primary_caar["cross_sectional_p"]
        ),

        primary_caar_calendar_covariance_p=float(
            primary_caar["calendar_covariance_p"]
        ),

        primary_caar_sign_test_p=float(
            primary_caar["sign_test_p"]
        )
    )

    # --------------------------------------------------------
    # 09. Central audit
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

        panel_audit_sha256=sha256(
            PANEL_AUDIT
        ),

        event_dataset_audit_sha256=sha256(
            EVENT_DATA_AUDIT
        ),

        companies=10,

        events=10,

        unique_event_dates=7,

        event_dates=EVENT_DATES,

        benchmarks=list(BENCHMARKS),

        primary_benchmark="SP500",

        primary_window=[-1, 1],

        estimation_window=[-150, -31],

        event_windows=[
            [-width, width]
            for width in WINDOWS
        ],

        total_models=len(models),

        estimation_observations_per_model=120,

        event_observations_per_model=21,

        estimation_residual_rows=len(estimation),

        abnormal_return_rows=len(ar),

        car_rows=len(cars),

        aar_rows=len(aar),

        caar_rows=len(caar),

        covariance_rows=len(covariance),

        benchmark_comparison_rows=len(comparison),

        common_estimation_sessions=common_sessions,

        multiple_testing_families=families,

        multiple_testing_methods=[
            "Holm",
            "Benjamini-Hochberg"
        ],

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
            (relative(path), sha256(path))
            for path, dataset in datasets
        ),

        methodological_notes=[
            "Daily simple returns are used.",

            "Market models contain an intercept and market beta.",

            "OLS coefficients are independently verified.",

            "Estimation and event windows are nonoverlapping within each company.",

            "AR and CAR variances include market-model parameter estimation uncertainty.",

            "CAR is an arithmetic sum of abnormal returns.",

            "CAAR equals both mean CAR and cumulative AAR.",

            "Individual CAR tests use a Student t reference distribution with 118 degrees of freedom.",

            "Cross-sectional aggregate tests use nine degrees of freedom.",

            "Calendar covariance uses aligned residual correlations and firm-specific residual variances.",

            "Calendar weights include estimation-error contributions.",

            "Aggregate variance is verified using two algebraically equivalent calculations.",

            "Calendar covariance inference is a model-based sensitivity analysis.",

            "Sign-test inference assumes independent signs.",

            "Multiple testing correction preserves separate benchmark and window families.",

            "SPY is used as the alternative benchmark.",

            "All outcomes are historical statistical estimates."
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
    # 10. Actual result previews
    # --------------------------------------------------------

    print("\nPRIMARY EVENT WINDOW - SP500")

    preview = primary_cars[
        [
            "ticker",
            "event_trading_date",
            "car",
            "car_t",
            "car_p",
            "car_p_holm",
            "car_p_fdr_bh"
        ]
    ].copy()

    preview = preview.sort_values(
        "car",
        ascending=False
    )

    preview["car"] = preview["car"].map(
        lambda value: format(
            value,
            ".2%"
        )
    )

    print(
        preview.to_string(
            index=False,
            float_format=lambda x: format(
                x,
                ".6f"
            )
        )
    )

    print("\nCAAR AND AGGREGATE SIGNIFICANCE")

    preview = caar[
        [
            "benchmark",
            "window",
            "caar",
            "cross_sectional_p",
            "calendar_covariance_p",
            "sign_test_p"
        ]
    ].copy()

    preview["caar"] = preview["caar"].map(
        lambda value: format(
            value,
            ".2%"
        )
    )

    print(
        preview.to_string(
            index=False,
            float_format=lambda x: format(
                x,
                ".6f"
            )
        )
    )

    print("\nBENCHMARK SENSITIVITY SUMMARY")

    print(
        "Same CAR sign: "
        f"{summary['same_car_sign']}/40"
    )

    print(
        "Same Holm decision: "
        f"{summary['same_holm_decision']}/40"
    )

    print(
        "Same FDR decision: "
        f"{summary['same_fdr_decision']}/40"
    )

    # --------------------------------------------------------
    # 11. Final terminal summary
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("EVENT STUDY ESTIMATION SUMMARY")

    print("=" * 75)

    print("Companies: 10/10")
    print("Verified events: 10/10")
    print("Unique event dates: 7")
    print("Market benchmarks: 2/2")

    print(
        f"Market models: {len(models)}/20"
    )

    print(
        "Estimation observations per model: 120"
    )

    print(
        "Event observations per model: 21"
    )

    print("-" * 75)

    print(
        f"Estimation residual records: "
        f"{len(estimation)}/2400"
    )

    print(
        f"Abnormal return records: "
        f"{len(ar)}/420"
    )

    print(
        f"CAR records: {len(cars)}/80"
    )

    print(
        f"AAR records: {len(aar)}/42"
    )

    print(
        f"CAAR window records: {len(caar)}/8"
    )

    print(
        f"Residual covariance records: "
        f"{len(covariance)}/200"
    )

    print(
        f"Benchmark comparisons: "
        f"{len(comparison)}/40"
    )

    print("-" * 75)

    print("Independent OLS verification: PASS")
    print("AR reconstruction: PASS")
    print("CAR variance verification: PASS")
    print("CAAR aggregation identity: PASS")
    print("Calendar covariance verification: PASS")

    print(
        "Common estimation sessions: "
        f"{common_sessions}"
    )

    print(
        f"Multiple testing families: "
        f"{families}/8"
    )

    print("-" * 75)

    for name in [
        "significant_car_raw",
        "significant_car_holm",
        "significant_car_fdr"
    ]:

        print(
            f"{name}: {summary[name]}/80"
        )

    for name in [
        "significant_primary_car_raw",
        "significant_primary_car_holm",
        "significant_primary_car_fdr"
    ]:

        print(
            f"{name}: {summary[name]}/10"
        )

    print(
        "Significant CAAR calendar tests: "
        f"{summary['significant_caar_calendar_tests']}/8"
    )

    print(
        f"Primary CAAR: "
        f"{summary['primary_caar']:.4%}"
    )

    print(
        "Primary CAAR calendar covariance p: "
        f"{summary['primary_caar_calendar_covariance_p']:.6f}"
    )

    print("-" * 75)

    print(
        f"Numerical checks: "
        f"{len(NUMERICAL_ERRORS)}"
    )

    print(
        f"CSV read-back checks: "
        f"{len(saved_errors)}/8"
    )

    print(
        "Maximum CSV round-trip error: "
        f"{max(saved_errors):.3e}"
    )

    print(
        "Maximum numerical check error: "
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

    for path, dataset in datasets:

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
            f"\nEVENT STUDY FAILED: {error}",
            flush=True
        )

        raise
