
from pathlib import Path
from datetime import datetime, timezone
from html import escape
from textwrap import dedent

import hashlib
import json
import sys

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# FINANCIAL ANALYTICS PLATFORM
# VERSION 2.1
# PROFESSIONAL DARK INTERFACE
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
P = ROOT / "data/processed"

CUTOFF = "2026-10-31"
VERSION = "2.1"

TICKERS = sorted(
    "AAPL AMZN CAT GOOGL JNJ JPM NEE NEM WMT XOM".split()
)

NAVY = "#0B1422"
PANEL = "#142336"
SIDEBAR = "#101D2D"
BORDER = "#26384D"

TEAL = "#58B8CC"
GREEN = "#3EAD93"
RED = "#D66B75"
GOLD = "#D2A45D"

TEXT = "#E5EDF6"
WHITE = "#F0F6FC"
MUTED = "#9EB2C8"

COLORS = [
    "#58B8CC",
    "#3EAD93",
    "#D2A45D",
    "#8299E0",
    "#D66B75",
    "#B18BD1",
    "#759B68",
    "#E1A583",
    "#9CB4CE",
    "#D9DDE5"
]

px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = COLORS

PAGES = [
    "01 | Executive Overview",
    "02 | Company Analysis",
    "03 | Market & Sector",
    "04 | Financial Performance",
    "05 | CAPM",
    "06 | Fama-French",
    "07 | APT",
    "08 | Panel Econometrics",
    "09 | Risk Management",
    "10 | Event Study",
    "11 | ESG Analytics",
    "12 | Model Comparison",
    "13 | Audit & Data Quality",
    "14 | Research Gallery"
]

METHODS = [
    "HISTORICAL",
    "NORMAL",
    "EWMA_NORMAL"
]

ACCEPTED = {
    "PASS",
    "PASS_WITH_WARNINGS",
    "PASS_WITH_LIMITATIONS"
}

AUDIT = {}
HASHES = {}
GALLERY = []


# ============================================================
# 01. SOURCE INTEGRITY
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8-sig"
        )
    )


def resolve(relative):

    path = (ROOT / relative).resolve()

    require(
        path.is_relative_to(ROOT.resolve()),
        "Invalid project path"
    )

    require(
        path.is_file(),
        f"Missing file: {relative}"
    )

    return path


def verify_hash(relative, expected):

    path = resolve(relative)

    require(
        sha(path) == expected,
        f"SHA-256 mismatch: {relative}"
    )

    return path


def verify_project():

    parent = R / "consolidated_results_audit.json"

    audit = read_json(parent)

    require(
        audit["status"] in ACCEPTED
        and audit["error_count"] == 0
        and audit["consolidation_completed"]
        and audit["analysis_cutoff"] == CUTOFF,
        "Consolidated audit not accepted"
    )

    hashes = {
        **audit["source_sha256"],
        **audit["output_sha256"]
    }

    require(
        len(hashes) == 81,
        "Expected 81 verified data files"
    )

    for relative, expected in hashes.items():

        verify_hash(
            relative,
            expected
        )

    gallery = []

    for filename, count, category in [
        (
            "financial_visualization_audit.json",
            30,
            "Financial"
        ),
        (
            "econometric_visualization_audit.json",
            44,
            "Econometric"
        )
    ]:

        visual = read_json(R / filename)

        require(
            visual["status"] == "PASS"
            and visual["error_count"] == 0
            and visual["analysis_cutoff"] == CUTOFF
            and visual["parent_audit_sha256"]
            == sha(parent),
            f"Invalid visualization audit: {filename}"
        )

        require(
            visual["charts"] == count
            and len(visual["manifest"]) == count,
            f"Chart count: {filename}"
        )

        for item in visual["manifest"]:

            files = item["sha256"]

            require(
                len(files) == 2,
                "Invalid graphic manifest"
            )

            require(
                {Path(p).suffix for p in files}
                == {".png", ".svg"},
                "Incorrect graphic formats"
            )

            for relative, expected in files.items():

                verify_hash(
                    relative,
                    expected
                )

            gallery.append({
                **item,
                "category": category
            })

    graphic_paths = [
        path
        for item in gallery
        for path in item["sha256"]
    ]

    require(
        len(gallery) == 74
        and len(graphic_paths) == 148
        and len(set(graphic_paths)) == 148,
        "Gallery coverage mismatch"
    )

    return audit, hashes, gallery


def read(name, processed=False):

    folder = P if processed else R

    path = folder / (name + ".csv")

    relative = path.relative_to(ROOT).as_posix()

    require(
        relative in HASHES,
        f"Unapproved source: {relative}"
    )

    verify_hash(
        relative,
        HASHES[relative]
    )

    frame = pd.read_csv(
        path,
        encoding="utf-8-sig",
        float_precision="round_trip"
    )

    require(
        not frame.empty,
        f"Empty source: {name}"
    )

    return frame


# ============================================================
# 02. PROFESSIONAL DARK INTERFACE
# ============================================================

def configure_interface():

    st.set_page_config(
        page_title="Financial Analytics | FAP",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    css = dedent("""
    <style>

    /* GLOBAL APPLICATION */

    .stApp {
        background-color: #0B1422 !important;
        color: #E5EDF6 !important;
    }

    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background-color: #0B1422 !important;
    }

    [data-testid="stHeader"] {
        background-color: #0B1422 !important;
        color: #E5EDF6 !important;
    }

    [data-testid="stHeader"] button,
    [data-testid="stToolbar"] button {
        color: #E5EDF6 !important;
    }

    .block-container {
        padding-top: 4.5rem !important;
        padding-bottom: 3rem;
        max-width: 1800px;
    }

    /* TYPOGRAPHY */

    h1, h2, h3, h4, h5, h6 {
        color: #F0F6FC !important;
        letter-spacing: -0.5px;
    }

    [data-testid="stMarkdownContainer"] p {
        color: #E5EDF6 !important;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: #9EB2C8 !important;
    }

    [data-testid="stWidgetLabel"] p {
        color: #D6E4F0 !important;
        font-weight: 500;
    }

    /* SIDEBAR */

    [data-testid="stSidebar"] {
        background-color: #101D2D !important;
        border-right: 1px solid #26384D;
    }

    [data-testid="stSidebarContent"] {
        background-color: #101D2D !important;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #F0F6FC !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] span {
        color: #E5EDF6 !important;
    }

    [data-testid="stSidebar"]
    [data-testid="stCaptionContainer"] p {
        color: #9EB2C8 !important;
    }

    [data-testid="stSidebar"] hr {
        border-color: #26384D !important;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 3px;
    }

    [data-testid="stSidebar"]
    [role="radiogroup"] label {
        width: 100%;
        box-sizing: border-box;
        background-color: transparent;
        border: 1px solid transparent;
        border-radius: 7px;
        padding: 6px 9px;
        margin: 0;
        cursor: pointer;
        transition: background-color 0.15s ease;
    }

    [data-testid="stSidebar"]
    [role="radiogroup"] label:hover {
        background-color: #192D42 !important;
    }

    [data-testid="stSidebar"]
    [role="radiogroup"] label p {
        color: #D6E4F0 !important;
        font-size: 13px !important;
        font-weight: 500;
    }

    [data-testid="stSidebar"]
    [role="radiogroup"] label:has(input:checked) {
        background-color: #1D384C !important;
        border: 1px solid #34576B !important;
    }

    [data-testid="stSidebar"]
    [role="radiogroup"] label:has(input:checked) p {
        color: #71C8DC !important;
        font-weight: 700 !important;
    }

    [data-testid="stSidebar"]
    [data-testid="stWidgetLabel"] p {
        color: #9EB2C8 !important;
        font-size: 12px !important;
        font-weight: 600 !important;
    }

    /* METRIC CARDS */

    [data-testid="stMetric"] {
        background-color: #142336 !important;
        border: 1px solid #26384D;
        border-radius: 12px;
        padding: 20px;
    }

    [data-testid="stMetricValue"] {
        color: #F0F6FC !important;
        font-size: 30px;
        font-weight: 650;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: #B8CBDE !important;
        font-size: 13px !important;
    }

    /* BUTTONS */

    [data-testid="stButton"] button,
    [data-testid="stDownloadButton"] button {
        background-color: #142336 !important;
        color: #E5EDF6 !important;
        border: 1px solid #34576B !important;
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.15s ease;
    }

    [data-testid="stButton"] button p,
    [data-testid="stDownloadButton"] button p {
        color: #E5EDF6 !important;
    }

    [data-testid="stButton"] button:hover,
    [data-testid="stDownloadButton"] button:hover {
        background-color: #1D384C !important;
        border-color: #58B8CC !important;
    }

    [data-testid="stButton"] button:hover p,
    [data-testid="stDownloadButton"] button:hover p {
        color: #71C8DC !important;
    }

    /* SELECTBOX AND MULTISELECT */

    [data-baseweb="select"] > div {
        background-color: #142336 !important;
        color: #E5EDF6 !important;
        border-color: #34576B !important;
    }

    [data-baseweb="select"] input {
        color: #E5EDF6 !important;
    }

    [data-baseweb="select"] svg {
        color: #9EB2C8 !important;
        fill: #9EB2C8 !important;
    }

    [data-baseweb="popover"] [role="listbox"] {
        background-color: #142336 !important;
        color: #E5EDF6 !important;
    }

    [role="option"] {
        color: #E5EDF6 !important;
        background-color: #142336;
    }

    [role="option"]:hover {
        background-color: #1D384C !important;
    }

    [data-baseweb="tag"] {
        background-color: #1D384C !important;
        color: #E5EDF6 !important;
    }

    [data-baseweb="tag"] span {
        color: #E5EDF6 !important;
    }

    /* TABS */

    [data-baseweb="tab-list"] {
        background-color: #101D2D !important;
        border-radius: 8px;
        gap: 10px;
    }

    [data-baseweb="tab"],
    [data-baseweb="tab"] p {
        color: #B8CBDE !important;
    }

    [data-baseweb="tab"][aria-selected="true"],
    [data-baseweb="tab"][aria-selected="true"] p {
        color: #58B8CC !important;
    }

    [data-baseweb="tab-highlight"] {
        background-color: #58B8CC !important;
    }

    /* DATAFRAMES AND EXPANDERS */

    [data-testid="stDataFrame"] {
        border: 1px solid #26384D;
        border-radius: 8px;
    }

    [data-testid="stExpander"] {
        background-color: #142336 !important;
        border: 1px solid #26384D;
        border-radius: 8px;
    }

    [data-testid="stExpander"] summary {
        color: #E5EDF6 !important;
    }

    /* RESEARCH HEADER */

    .research-header {
        background: linear-gradient(
            110deg, #14283F, #112032
        );
        padding: 26px 28px;
        border: 1px solid #26384D;
        border-radius: 14px;
        margin-bottom: 20px;
    }

    .research-label {
        color: #58B8CC !important;
        font-size: 11px;
        letter-spacing: 3px;
        font-weight: 700;
    }

    .research-title {
        color: #F0F6FC !important;
        font-size: 29px;
        font-weight: 650;
        margin: 10px 0;
        line-height: 1.25;
    }

    .research-caption {
        color: #B8CBDE !important;
        font-size: 13px;
    }

    /* SIDEBAR BRAND */

    .sidebar-brand {
        padding: 12px 0 8px 0;
        overflow-wrap: anywhere;
    }

    .sidebar-brand-title {
        font-size: 21px;
        color: #F0F6FC !important;
        font-weight: 700;
        letter-spacing: 0.5px;
    }

    .sidebar-brand-subtitle {
        font-size: 11px;
        color: #9EB2C8 !important;
        letter-spacing: 1px;
        margin-top: 8px;
        line-height: 1.5;
    }

    .sidebar-version {
        color: #58B8CC !important;
        font-size: 10px;
        letter-spacing: 1.5px;
        margin-top: 10px;
    }

    </style>
    """).strip()

    st.markdown(
        css,
        unsafe_allow_html=True
    )


# ============================================================
# 03. FIXED HTML RENDERING
#
# HTML is constructed as one continuous string.
# No blank lines or Markdown code indentation.
# ============================================================

def header(title, subtitle):

    safe_title = escape(str(title))
    safe_subtitle = escape(str(subtitle))

    html = (
        '<div class="research-header">'
        '<div class="research-label">'
        'FINANCIAL ANALYTICS / RESEARCH'
        '</div>'
        f'<div class="research-title">{safe_title}</div>'
        f'<div class="research-caption">{safe_subtitle}</div>'
        '</div>'
    )

    st.markdown(
        html,
        unsafe_allow_html=True
    )


def sidebar_brand():

    html = (
        '<div class="sidebar-brand">'
        '<div class="sidebar-brand-title">'
        'FINANCIAL ANALYTICS'
        '</div>'
        '<div class="sidebar-brand-subtitle">'
        'INSTITUTIONAL RESEARCH WORKSPACE'
        '</div>'
        '<div class="sidebar-version">'
        f'RESEARCH PLATFORM / V{VERSION}'
        '</div>'
        '</div>'
    )

    st.markdown(
        html,
        unsafe_allow_html=True
    )


# ============================================================
# 04. PROFESSIONAL PLOTLY CHART ENGINE
# ============================================================

def chart(fig, percent_x=False, percent_y=False):

    legend_count = sum(
        1
        for trace in fig.data
        if trace.showlegend is not False
        and bool(trace.name)
    )

    legend_visible = (
        fig.layout.showlegend is not False
        and legend_count > 0
    )

    bottom_margin = (
        155 if legend_count > 6
        else 110 if legend_visible
        else 65
    )

    default_height = (
        560 if legend_count > 6 else 460
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=NAVY,
        plot_bgcolor=PANEL,

        font=dict(
            family="Arial",
            color=TEXT,
            size=13
        ),

        title_font=dict(
            color=WHITE,
            size=18
        ),

        title_x=0.02,
        colorway=COLORS,

        height=(
            fig.layout.height or default_height
        ),

        margin=dict(
            l=65,
            r=35,
            t=80,
            b=bottom_margin
        ),

        legend=dict(
            orientation="h",
            x=0,
            y=-0.20,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(0,0,0,0)",

            font=dict(
                color="#D6E4F0",
                size=11
            ),

            title=dict(
                font=dict(
                    color="#B8CBDE"
                )
            )
        ),

        hoverlabel=dict(
            bgcolor=PANEL,
            bordercolor=BORDER,
            font_color="#FFFFFF",
            font_size=12
        )
    )

    fig.update_xaxes(
        gridcolor=BORDER,
        zerolinecolor="#52677D",
        linecolor=BORDER,
        tickfont=dict(color="#B8CBDE"),
        title_font=dict(color=TEXT),
        automargin=True
    )

    fig.update_yaxes(
        gridcolor=BORDER,
        zerolinecolor="#52677D",
        linecolor=BORDER,
        tickfont=dict(color="#B8CBDE"),
        title_font=dict(color=TEXT),
        automargin=True
    )

    if percent_x:

        fig.update_xaxes(
            tickformat=".1%"
        )

    if percent_y:

        fig.update_yaxes(
            tickformat=".1%"
        )

    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None,
        config={
            "displaylogo": False,
            "responsive": True
        }
    )


# ============================================================
# 05. COMMON UTILITIES
# ============================================================

def show(frame, name):

    st.dataframe(
        frame,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="Eksport CSV",
        data=frame.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=name + ".csv",
        mime="text/csv",
        key="download_" + name
    )


def company_data(frame, ticker):

    return frame.loc[
        frame["ticker"].eq(ticker)
    ].copy()


def metric_row(items):

    columns = st.columns(len(items))

    for column, (label, value) in zip(
        columns,
        items
    ):

        column.metric(
            label,
            value
        )


def forest(
    frame,
    label,
    value,
    low,
    high,
    title,
    reference=0,
    percent=False
):

    d = frame.copy()

    require(
        not d.empty,
        "Empty forest plot"
    )

    require(
        np.isfinite(
            d[[value, low, high]].to_numpy(float)
        ).all(),
        "Invalid forest plot values"
    )

    require(
        (
            (d[low] <= d[value])
            & (d[value] <= d[high])
        ).all(),
        "Invalid confidence intervals"
    )

    d["error_plus"] = d[high] - d[value]
    d["error_minus"] = d[value] - d[low]

    fig = px.scatter(
        d,
        x=value,
        y=label,
        error_x="error_plus",
        error_x_minus="error_minus",
        title=title
    )

    fig.update_traces(
        marker=dict(
            size=10,
            color=TEAL
        ),

        error_x=dict(
            color=MUTED,
            thickness=1.5,
            width=5
        )
    )

    fig.add_vline(
        x=reference,
        line_dash="dash",
        line_color=RED
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    chart(
        fig,
        percent_x=percent
    )


def heatmap(
    frame,
    row,
    column,
    value,
    title,
    fixed_range=None
):

    m = frame.pivot(
        index=row,
        columns=column,
        values=value
    )

    values = m.to_numpy(dtype=float)

    require(
        values.size > 0
        and np.isfinite(values).all(),
        "Invalid heatmap values"
    )

    if fixed_range is not None:

        limits = dict(
            zmin=fixed_range[0],
            zmax=fixed_range[1]
        )

    else:

        limit = max(
            float(np.abs(values).max()),
            1e-10
        )

        limits = dict(
            zmin=-limit,
            zmax=limit
        )

    fig = go.Figure(
        go.Heatmap(
            z=values,
            x=m.columns.tolist(),
            y=m.index.tolist(),

            colorscale=[
                [0.0, "#B74C55"],
                [0.5, "#142336"],
                [1.0, "#28778D"]
            ],

            text=np.round(values, 3),
            texttemplate="%{text}",

            textfont=dict(
                color=WHITE,
                size=11
            ),

            colorbar=dict(
                tickfont=dict(
                    color="#B8CBDE"
                )
            ),

            hovertemplate=(
                "%{y} | %{x}<br>"
                "%{z:.5f}<extra></extra>"
            ),

            **limits
        )
    )

    fig.update_layout(
        title=title,
        height=520
    )

    chart(fig)


def performance_paths(instruments, frequency):

    d = read(
        "investment_performance_paths",
        processed=True
    )

    d = d.loc[
        d.frequency.eq(frequency)
        & d.instrument.isin(instruments)
    ].sort_values("session_date")

    require(
        not d.empty,
        "No investment performance paths"
    )

    fig = px.line(
        d,
        x="session_date",
        y="wealth_index",
        color="instrument",

        title="Wartość inwestycji | start = 100",

        labels={
            "session_date": "Data",
            "wealth_index": "Indeks wartości",
            "instrument": "Instrument"
        }
    )

    fig.update_traces(
        line=dict(width=2)
    )

    chart(fig)


# ============================================================
# MODULE 01. EXECUTIVE OVERVIEW
# ============================================================

def overview():

    header(
        "Executive Overview",
        "10 spółek | USA | USD | 2021–2026"
    )

    d = read(
        "consolidated_company_summary"
    )

    metric_row([
        ("Companies", "10"),
        ("Main regression models", "150"),
        ("Research figures", "74"),

        (
            "Numerical checks",
            f"{AUDIT['previous_module_numerical_checks']:,}"
        )
    ])

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            d.sort_values(
                "cumulative_60_month_return"
            ),
            x="cumulative_60_month_return",
            y="ticker",
            orientation="h",
            title="Skumulowana stopa zwrotu | 5Y",

            labels={
                "ticker": "Spółka",
                "cumulative_60_month_return":
                    "Skumulowana stopa zwrotu"
            }
        )

        fig.update_traces(
            marker_color=TEAL
        )

        chart(
            fig,
            percent_x=True
        )

    with right:

        fig = px.scatter(
            d,
            x="annualized_volatility",
            y="annualized_geometric_return",
            text="ticker",
            color="sector",
            hover_name="company",
            title="Rentowność a ryzyko",

            labels={
                "annualized_volatility":
                    "Zmienność annualizowana",

                "annualized_geometric_return":
                    "Roczna stopa zwrotu",

                "sector": "Sektor"
            }
        )

        fig.update_traces(
            textposition="top center",
            textfont=dict(
                color=WHITE,
                size=11
            ),
            marker=dict(
                size=12,
                line=dict(
                    width=1,
                    color=NAVY
                )
            )
        )

        chart(
            fig,
            percent_x=True,
            percent_y=True
        )

    st.subheader(
        "Company Intelligence"
    )

    show(
        d[[
            "ticker",
            "company",
            "sector",
            "cumulative_60_month_return",
            "annualized_geometric_return",
            "annualized_volatility",
            "esg_risk_score",
            "event_car_sp500"
        ]],
        "executive_overview"
    )

    st.caption(
        "Stopy zwrotu w tabelach CSV "
        "są zapisane jako liczby dziesiętne."
    )


# ============================================================
# MODULE 02. COMPANY ANALYSIS
# ============================================================

def company_analysis():

    ticker = st.selectbox(
        "Wybierz spółkę",
        TICKERS,
        key="company_ticker"
    )

    d = company_data(
        read("consolidated_company_summary"),
        ticker
    ).iloc[0]

    header(
        f"{ticker} | {d.company}",
        f"{d.sector} | {d.country} | USD"
    )

    metric_row([
        (
            "5Y Return",
            f"{d.cumulative_60_month_return:.2%}"
        ),
        (
            "Annualized Return",
            f"{d.annualized_geometric_return:.2%}"
        ),
        (
            "Volatility",
            f"{d.annualized_volatility:.2%}"
        ),
        (
            "ESG Risk",
            f"{d.esg_risk_score:.2f}"
        )
    ])

    market, financial, risk, events = st.tabs([
        "Market profile",
        "Financial statements",
        "Risk exposure",
        "Event Study"
    ])

    with market:

        daily = company_data(
            read(
                "market_returns_daily",
                processed=True
            ),
            ticker
        ).sort_values("session_date")

        chart(
            px.line(
                daily,
                x="session_date",
                y="stock_close",
                title="Skorygowana cena zamknięcia | USD",
                labels={
                    "session_date": "Data",
                    "stock_close": "Cena USD"
                }
            )
        )

        performance_paths(
            [ticker, d.sector_etf, "SP500"],
            "monthly"
        )

    with financial:

        fin = company_data(
            read(
                "company_financial_ratios_annual",
                processed=True
            ),
            ticker
        ).sort_values("fiscal_period_end")

        selected = st.multiselect(
            "Wskaźniki finansowe",
            [
                "revenue",
                "net_income",
                "total_assets",
                "total_liabilities",
                "operating_cash_flow",
                "free_cash_flow"
            ],
            default=[
                "revenue",
                "net_income"
            ]
        )

        if selected:

            q = fin.copy()
            q[selected] = q[selected] / 1e9

            chart(
                px.bar(
                    q,
                    x="fiscal_period_end",
                    y=selected,
                    barmode="group",
                    title="Dane finansowe | mld USD"
                )
            )

        show(
            fin,
            ticker + "_financial"
        )

        st.caption(
            "Brakujące wartości pozostają brakami, "
            "a nie zerami. Daty oznaczają końce "
            "okresów fiskalnych."
        )

    with risk:

        show(
            company_data(
                read("var_es_results"),
                ticker
            ),
            ticker + "_risk"
        )

    with events:

        show(
            company_data(
                read("event_cumulative_abnormal_returns"),
                ticker
            ),
            ticker + "_events"
        )


# ============================================================
# MODULE 03. MARKET AND SECTOR
# ============================================================

def market_sector():

    header(
        "Market & Sector Intelligence",
        "Rynek amerykański | 10 sektorów | FRED"
    )

    sectors = read(
        "company_sector_snapshot",
        processed=True
    )

    instruments = st.multiselect(
        "Sektorowe ETF i benchmarki",

        sorted(
            sectors.sector_etf.tolist()
            + ["SP500", "SPY"]
        ),

        default=[
            "XLK",
            "XLF",
            "XLE",
            "SP500"
        ]
    )

    if instruments:

        performance_paths(
            instruments,
            "monthly"
        )

    c1, c2 = st.columns(2)

    with c1:

        chart(
            px.bar(
                sectors.sort_values("forward_pe"),
                x="forward_pe",
                y="sector_etf",
                orientation="h",
                title="Forward P/E | 30.09.2026"
            )
        )

    with c2:

        chart(
            px.bar(
                sectors.sort_values("price_to_book"),
                x="price_to_book",
                y="sector_etf",
                orientation="h",
                title="Price / Book | 30.09.2026"
            )
        )

    st.subheader(
        "US Macroeconomic Environment"
    )

    macro = read(
        "macro_factors_monthly",
        processed=True
    )

    available_variables = [
        name
        for name in [
            "fedfunds",
            "gs10",
            "tb3ms",
            "unrate",
            "cpiaucsl",
            "indpro",
            "vixcls",
            "dcoilwtico",
            "dtwexbgs"
        ]
        if name in macro.columns
    ]

    require(
        bool(available_variables),
        "No macroeconomic variables"
    )

    variable = st.selectbox(
        "Zmienna makroekonomiczna",
        available_variables
    )

    chart(
        px.line(
            macro.sort_values("month"),
            x="month",
            y=variable,
            title=variable.upper()
        )
    )

    st.caption(
        "Dane w jednostkach źródłowych FRED. "
        "Braki nie są interpolowane. "
        "Wskaźniki wyceny dotyczą sektorowych ETF."
    )

    show(
        sectors,
        "sector_fundamentals"
    )


# ============================================================
# MODULE 04. FINANCIAL PERFORMANCE
# ============================================================

def financial_performance():

    header(
        "Investment Performance",
        "Rentowność | zmienność | dywersyfikacja"
    )

    frequency = st.radio(
        "Częstotliwość",
        ["monthly", "daily"],
        horizontal=True
    )

    selected = st.multiselect(
        "Instrumenty",
        TICKERS + ["SP500", "SPY"],
        default=TICKERS
    )

    if selected:

        performance_paths(
            selected,
            frequency
        )

    desc = read(
        "descriptive_statistics"
    )

    desc = desc.loc[
        desc.frequency.eq(frequency)
        & desc.asset_type.eq("STOCK")
    ]

    metric_options = [
        "cumulative_return",
        "annualized_geometric_return",
        "annualized_volatility",
        "maximum_drawdown",
        "annualized_sharpe_ratio"
    ]

    metric_options = [
        item
        for item in metric_options
        if item in desc.columns
    ]

    require(
        bool(metric_options),
        "No descriptive metrics available"
    )

    metric = st.selectbox(
        "Miara porównawcza",
        metric_options
    )

    chart(
        px.bar(
            desc.sort_values(metric),
            x=metric,
            y="instrument",
            orientation="h",
            title=metric
        ),
        percent_x=(
            metric != "annualized_sharpe_ratio"
        )
    )

    corr = read(
        "return_covariance_correlation"
    )

    corr = corr.loc[
        corr.frequency.eq(frequency)
    ]

    heatmap(
        corr,
        "ticker_i",
        "ticker_j",
        "correlation",
        "Macierz korelacji Pearsona",
        fixed_range=(-1, 1)
    )

    show(
        desc,
        "descriptive_" + frequency
    )


# ============================================================
# MODULE 05. CAPM
# ============================================================

def capm():

    header(
        "Capital Asset Pricing Model",
        "Market exposure | Alpha | Beta | HAC"
    )

    c1, c2 = st.columns(2)

    frequency = c1.selectbox(
        "Częstotliwość",
        ["monthly", "daily"]
    )

    benchmark = c2.selectbox(
        "Benchmark",
        ["SP500", "SPY", "FF_MARKET"]
    )

    d = read("capm_results")

    d = d.loc[
        d.frequency.eq(frequency)
        & d.benchmark.eq(benchmark)
    ].sort_values(
        "beta",
        ascending=False
    )

    forest(
        d,
        "ticker",
        "beta",
        "beta_ci_low",
        "beta_ci_high",
        "Beta | 95% HAC",
        reference=1
    )

    forest(
        d,
        "ticker",
        "alpha",
        "alpha_ci_low",
        "alpha_ci_high",
        "Alpha | 95% HAC",
        percent=True
    )

    x = np.linspace(
        min(0, d.beta.min()) - .1,
        max(1, d.beta.max()) + .1,
        100
    )

    rf = d.mean_risk_free_return.iloc[0]
    premium = d.mean_market_risk_premium.iloc[0]

    fig = go.Figure()

    fig.add_scatter(
        x=x,
        y=rf + x * premium,
        name="CAPM",
        mode="lines",
        line=dict(
            color=GOLD,
            width=2
        )
    )

    fig.add_scatter(
        x=d.beta,
        y=d.observed_mean_return,
        text=d.ticker,
        name="Observed",
        mode="markers+text",
        textposition="top center",
        textfont=dict(color=WHITE),
        marker=dict(
            color=TEAL,
            size=11
        )
    )

    fig.update_layout(
        title="Security Market Line | ex post",
        xaxis_title="Beta",
        yaxis_title="Średnia stopa zwrotu"
    )

    chart(
        fig,
        percent_y=True
    )

    show(
        d,
        "capm_selected"
    )

    st.caption(
        "Security Market Line ma charakter ex post. "
        "Nie jest prognozą przyszłych stóp zwrotu."
    )


# ============================================================
# MODULE 06. FAMA-FRENCH
# ============================================================

def fama_french():

    header(
        "Fama-French Factor Models",
        "FF3 | FF5 | ekspozycje i istotność"
    )

    choice = st.selectbox(
        "Model",
        [
            "FF3 monthly",
            "FF3 daily",
            "FF5 monthly"
        ]
    )

    specification, frequency = choice.split()

    d = read(
        "fama_french_coefficients"
    )

    d = d.loc[
        d.specification.eq(specification)
        & d.frequency.eq(frequency)
    ]

    heatmap(
        d.loc[d.parameter.ne("alpha")],
        "ticker",
        "parameter",
        "estimate",
        "Factor Loadings"
    )

    ticker = st.selectbox(
        "Spółka",
        TICKERS,
        key="ff_ticker"
    )

    q = company_data(d, ticker)

    forest(
        q,
        "parameter",
        "estimate",
        "hac_ci_low",
        "hac_ci_high",
        f"{ticker} | 95% HAC"
    )

    show(
        d,
        "fama_french_coefficients_selected"
    )

    models = read(
        "fama_french_results"
    )

    show(
        models.loc[
            models.specification.eq(specification)
            & models.frequency.eq(frequency)
        ],
        "fama_french_models_selected"
    )

    st.caption(
        "Alfa i współczynniki czynnikowe mają "
        "odmienne interpretacje ekonomiczne. "
        "Przedziały ufności nie są skorygowane "
        "o wielokrotne testowanie."
    )


# ============================================================
# MODULE 07. APT
# ============================================================

def apt():

    header(
        "Arbitrage Pricing Theory",
        "57 miesięcy | czynniki makroekonomiczne"
    )

    specification = st.selectbox(
        "Specyfikacja APT",
        ["APT_A", "APT_B", "APT_C"]
    )

    d = read(
        "apt_coefficients"
    )

    d = d.loc[
        d.specification.eq(specification)
    ]

    q = d.loc[
        d.parameter.ne("alpha")
    ].copy()

    q["effect_pp"] = (
        q.standardized_design_estimate * 100
    )

    heatmap(
        q,
        "ticker",
        "parameter",
        "effect_pp",
        "Zmiana zwrotu w p.p. na 1 SD czynnika"
    )

    ticker = st.selectbox(
        "Spółka",
        TICKERS,
        key="apt_ticker"
    )

    show(
        company_data(d, ticker),
        "apt_coefficients_selected"
    )

    models = read(
        "apt_results"
    )

    show(
        models.loc[
            models.specification.eq(specification)
        ],
        "apt_models_selected"
    )

    st.info(
        "APT_A: obserwowane czynniki. "
        "APT_B: innowacje względem historycznych "
        "średnich. APT_C: dodatkowy czynnik rynkowy. "
        "Modele mają charakter objaśniający, "
        "a nie prognostyczny."
    )


# ============================================================
# MODULE 08. PANEL ECONOMETRICS
# ============================================================

def panel_econometrics():

    header(
        "Panel Data Econometrics",
        "Pooled OLS | Fixed Effects | Random Effects"
    )

    specification = st.radio(
        "Specyfikacja",
        ["BASE", "FUNDAMENTAL"],
        horizontal=True
    )

    d = read(
        "panel_model_coefficients"
    )

    d = d.loc[
        d.specification.eq(specification)
    ]

    parameter = st.selectbox(
        "Parametr",
        d.loc[
            d.parameter.ne("alpha"),
            "parameter"
        ].unique().tolist()
    )

    forest(
        d.loc[
            d.parameter.eq(parameter)
        ],
        "model",
        "estimate",
        "entity_cluster_ci_low",
        "entity_cluster_ci_high",
        "95% przedziały ufności | entity clustered"
    )

    tests = read(
        "panel_specification_tests"
    )

    tests = tests.loc[
        tests.specification.eq(specification)
    ]

    fig = px.bar(
        tests,
        x="test",
        y="p_value",
        color="decision",
        title="Testy wyboru modelu"
    )

    fig.add_hline(
        y=.05,
        line_color=RED,
        line_dash="dash"
    )

    chart(fig)

    show(
        tests,
        "panel_tests_selected"
    )

    models = read(
        "panel_model_results"
    )

    show(
        models.loc[
            models.specification.eq(specification)
        ],
        "panel_models_selected"
    )

    if specification == "FUNDAMENTAL":

        st.info(
            "Preferowana interpretacja: Fixed Effects. "
            "Testy F, Hausmana i Mundlaka przemawiają "
            "za uwzględnieniem efektów indywidualnych."
        )

    else:

        st.info(
            "Wyniki wyboru modelu są niejednoznaczne. "
            "FE jako główna interpretacja, "
            "Pooled OLS jako kontrola."
        )

    st.caption(
        "Tylko 10 klastrów przedsiębiorstw. "
        "Wnioskowanie asymptotyczne wymaga ostrożności."
    )


# ============================================================
# MODULE 09. RISK MANAGEMENT
# ============================================================

def risk_management():

    header(
        "Risk Management",
        "Value at Risk | Expected Shortfall | Backtesting"
    )

    c1, c2, c3 = st.columns(3)

    ticker = c1.selectbox(
        "Spółka",
        TICKERS,
        key="risk_ticker"
    )

    confidence = c2.selectbox(
        "Poziom ufności",
        [95, 99],
        index=1
    )

    method = c3.selectbox(
        "Metoda",
        METHODS
    )

    final = read(
        "var_es_results"
    )

    final = final.loc[
        final.ticker.eq(ticker)
        & final.confidence.eq(confidence)
        & final.method.eq(method)
    ].iloc[0]

    metric_row([
        (
            "Daily VaR",
            f"{final.var_return:.2%}"
        ),
        (
            "Daily ES",
            f"{final.es_return:.2%}"
        ),
        (
            "VaR USD",
            f"${final.var_usd:,.2f}"
        ),
        (
            "ES USD",
            f"${final.es_usd:,.2f}"
        )
    ])

    if "position_usd" in final.index:

        st.caption(
            "Pozycja referencyjna: "
            f"{final.position_usd:,.0f} USD"
        )

    rolling = read(
        "var_es_rolling_forecasts"
    )

    d = rolling.loc[
        rolling.ticker.eq(ticker)
        & rolling.confidence.eq(confidence)
        & rolling.method.eq(method)
    ].sort_values("forecast_date")

    require(
        len(d) == 250,
        "Invalid risk forecast coverage"
    )

    fig = go.Figure()

    for col, label, color in [
        ("actual_loss", "Actual loss", "#8A9BAC"),
        ("var_return", "VaR", GOLD),
        ("es_return", "Expected Shortfall", TEAL)
    ]:

        fig.add_scatter(
            x=d.forecast_date,
            y=d[col],
            mode="lines",
            name=label,
            line=dict(
                color=color,
                width=1.8
            )
        )

    breaches = d.loc[
        d.var_breach.eq(1)
    ]

    fig.add_scatter(
        x=breaches.forecast_date,
        y=breaches.actual_loss,
        mode="markers",
        name="VaR breach",
        marker=dict(
            color=RED,
            size=9
        )
    )

    fig.update_layout(
        title="Rolling risk forecasts | 250 sessions"
    )

    chart(
        fig,
        percent_y=True
    )

    backtests = read(
        "var_backtesting_results"
    )

    show(
        backtests.loc[
            backtests.ticker.eq(ticker)
            & backtests.confidence.eq(confidence)
        ],
        "backtesting_selected"
    )

    summary = read(
        "consolidated_risk_backtesting"
    )

    summary = summary.loc[
        summary.confidence.eq(confidence)
    ]

    fig = px.bar(
        summary,
        x="method",
        y="actual_breaches",
        color="method",
        title="Łączna liczba przekroczeń | 10 spółek"
    )

    fig.add_hline(
        y=summary.expected_breaches.iloc[0],
        line_dash="dash",
        line_color=GOLD
    )

    chart(fig)

    st.caption(
        "Dodatnie wartości oznaczają stratę. "
        "VaR nie jest maksymalną możliwą stratą."
    )


# ============================================================
# MODULE 10. EVENT STUDY
# ============================================================

def event_study():

    header(
        "Event Study",
        "Earnings announcements | AR | CAR | AAR | CAAR"
    )

    c1, c2, c3 = st.columns(3)

    ticker = c1.selectbox(
        "Spółka",
        TICKERS,
        key="event_ticker"
    )

    benchmark = c2.selectbox(
        "Benchmark",
        ["SP500", "SPY"],
        key="event_benchmark"
    )

    car = read(
        "event_cumulative_abnormal_returns"
    )

    window_options = (
        car[["window", "window_end"]]
        .drop_duplicates()
        .sort_values("window_end")["window"]
        .tolist()
    )

    window = c3.selectbox(
        "Okno zdarzenia",
        window_options
    )

    selected = car.loc[
        car.benchmark.eq(benchmark)
        & car.window.eq(window)
    ]

    row = company_data(
        selected,
        ticker
    ).iloc[0]

    metric_row([
        ("CAR", f"{row.car:.2%}"),
        ("Raw p", f"{row.car_p:.4f}"),
        ("Holm p", f"{row.car_p_holm:.4f}"),
        ("FDR p", f"{row.car_p_fdr_bh:.4f}")
    ])

    ar = read(
        "event_abnormal_returns"
    )

    d = ar.loc[
        ar.ticker.eq(ticker)
        & ar.benchmark.eq(benchmark)
    ].sort_values("relative_day")

    fig = px.bar(
        d,
        x="relative_day",
        y="abnormal_return",
        title=f"{ticker} | Abnormal Return"
    )

    fig.update_traces(
        marker_color=np.where(
            d.abnormal_return >= 0,
            GREEN,
            RED
        )
    )

    fig.add_vrect(
        x0=row.window_start - .5,
        x1=row.window_end + .5,
        fillcolor=GOLD,
        opacity=.12,
        line_width=0
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color=MUTED
    )

    chart(
        fig,
        percent_y=True
    )

    chart(
        px.line(
            d,
            x="relative_day",
            y="car_from_minus_10",
            title="CAR od sesji −10"
        ),
        percent_y=True
    )

    forest(
        selected.sort_values(
            "car",
            ascending=False
        ),
        "ticker",
        "car",
        "car_ci_low",
        "car_ci_high",
        "Porównanie CAR | indywidualne 95% CI",
        percent=True
    )

    aar = read(
        "event_average_abnormal_returns"
    )

    aar = aar.loc[
        aar.benchmark.eq(benchmark)
    ].sort_values("relative_day")

    fig = px.bar(
        aar,
        x="relative_day",
        y="aar",
        title="Average Abnormal Return"
    )

    fig.update_traces(
        marker_color=np.where(
            aar.aar >= 0,
            GREEN,
            RED
        )
    )

    chart(
        fig,
        percent_y=True
    )

    # CAAR with pointwise confidence intervals

    z = 1.959963984540054

    x = aar.relative_day.to_numpy()

    y = aar.caar_from_minus_10.to_numpy()

    se = (
        aar.caar_calendar_covariance_se
        .to_numpy()
    )

    fig = go.Figure()

    fig.add_scatter(
        x=x,
        y=y + z * se,
        mode="lines",
        line=dict(width=0),
        showlegend=False,
        hoverinfo="skip"
    )

    fig.add_scatter(
        x=x,
        y=y - z * se,
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(88,184,204,0.18)",
        name="95% CI punktowy"
    )

    fig.add_scatter(
        x=x,
        y=y,
        mode="lines+markers",
        name="CAAR",
        line=dict(
            color=TEAL,
            width=2
        )
    )

    fig.add_hline(
        y=0,
        line_color=MUTED
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color=GOLD
    )

    fig.update_layout(
        title="CAAR od sesji −10"
    )

    chart(
        fig,
        percent_y=True
    )

    caar = read(
        "event_caar_window_results"
    )

    show(
        caar.loc[
            caar.benchmark.eq(benchmark)
        ],
        "caar_selected"
    )

    st.caption(
        "Okna zdarzeń mogą się nakładać. "
        "Przedziały CAAR wykorzystują kowariancję "
        "kalendarzową i punktowe przybliżenie normalne. "
        "Wyniki nie dowodzą związku przyczynowego."
    )


# ============================================================
# MODULE 11. ESG ANALYTICS
# ============================================================

def esg():

    header(
        "ESG & Sustainability Analytics",
        "ESG Risk Score | historical returns | n = 10"
    )

    d = read(
        "esg_company_results"
    )

    correlations = read(
        "esg_correlation_results"
    )

    primary = correlations.loc[
        correlations.primary_hypothesis.eq(1)
    ].iloc[0]

    regression = read(
        "esg_regression_results"
    )

    reg = regression.loc[
        regression.specification.eq(
            "PRIMARY_ALL_ARITHMETIC"
        )
    ].iloc[0]

    metric_row([
        (
            "Spearman rho",
            f"{primary.correlation:.4f}"
        ),
        (
            "Exact p-value",
            f"{primary.reported_p_value:.4f}"
        ),
        (
            "OLS R²",
            f"{reg.r_squared:.2%}"
        ),
        ("Sample size", "10")
    ])

    fig = px.scatter(
        d,
        x="esg_risk_score",
        y="mean_monthly_return",
        text="ticker",
        title="ESG Risk vs. Monthly Return",

        labels={
            "esg_risk_score":
                "ESG Risk Score (mniej = lepiej)",

            "mean_monthly_return":
                "Średnia miesięczna stopa zwrotu"
        }
    )

    fig.update_traces(
        textposition="top center",
        textfont=dict(color=WHITE),
        marker=dict(
            color=TEAL,
            size=12
        )
    )

    x = np.linspace(
        d.esg_risk_score.min(),
        d.esg_risk_score.max(),
        100
    )

    fig.add_scatter(
        x=x,
        y=reg.intercept + reg.esg_risk_beta * x,
        mode="lines",
        name="OLS",
        line=dict(
            color=GOLD,
            width=2
        )
    )

    chart(
        fig,
        percent_y=True
    )

    loo = read(
        "esg_leave_one_out"
    )

    fig = px.bar(
        loo.sort_values("spearman"),
        x="spearman",
        y="excluded_ticker",
        orientation="h",
        title="Leave-one-out | Spearman"
    )

    fig.add_vline(
        x=primary.correlation,
        line_color=GOLD,
        line_dash="dash"
    )

    chart(fig)

    show(
        correlations,
        "esg_correlations"
    )

    st.info(
        "Nie wykazano statystycznie istotnej "
        "zależności między lepszą oceną ESG "
        "a wyższymi średnimi miesięcznymi "
        "stopami zwrotu."
    )

    st.warning(
        "Ratingi ESG pozyskano po zakończeniu "
        "badanego okresu. Analiza ma charakter "
        "retrospektywny, a nie predykcyjny."
    )


# ============================================================
# MODULE 12. MODEL COMPARISON
# ============================================================

def model_comparison():

    header(
        "Econometric Model Comparison",
        "CAPM | FF3 | FF5 | APT | wspólna próba"
    )

    d = read(
        "consolidated_model_comparison"
    )

    metrics = [
        ("mean_adjusted_r_squared", "Adjusted R²", True),
        ("mean_aic", "AIC", False),
        ("mean_bic", "BIC", False),
        ("mean_rmse", "RMSE", True)
    ]

    for i in [0, 2]:

        columns = st.columns(2)

        for column, (
            metric,
            label,
            percent
        ) in zip(
            columns,
            metrics[i:i + 2]
        ):

            with column:

                fig = px.bar(
                    d,
                    x="specification",
                    y=metric,
                    color="specification",
                    title=label
                )

                fig.update_layout(
                    showlegend=False
                )

                chart(
                    fig,
                    percent_y=percent
                )

    common = read(
        "consolidated_common_sample_models"
    )

    heatmap(
        common,
        "ticker",
        "specification",
        "adjusted_r_squared",
        "Adjusted R² | 57 miesięcy"
    )

    show(
        d,
        "model_comparison_summary"
    )

    show(
        common,
        "model_comparison_full"
    )

    st.caption(
        "Wszystkie porównywane modele wykorzystują "
        "wspólną próbę 57 miesięcy. Miary dotyczą "
        "dopasowania wewnątrz próby, "
        "nie skuteczności prognostycznej."
    )


# ============================================================
# MODULE 13. AUDIT AND DATA QUALITY
# ============================================================

def audit_quality():

    header(
        "Audit & Data Quality",
        "Integrity | reproducibility | methodology"
    )

    metric_row([
        (
            "Data SHA-256",
            f"{len(HASHES)}/81"
        ),
        (
            "Chart files",
            f"{sum(len(x['sha256']) for x in GALLERY)}/148"
        ),
        (
            "Analytical modules",
            "8/8"
        ),
        (
            "Errors in accepted audits",
            "0"
        )
    ])

    modules = read(
        "consolidated_module_audits"
    )

    show(
        modules,
        "module_audits"
    )

    st.subheader(
        "Numerical verification"
    )

    fig = px.bar(
        modules,
        x="module",
        y="numerical_checks",
        title="Kontrole numeryczne według modułów"
    )

    fig.update_traces(
        marker_color=TEAL
    )

    chart(fig)

    st.subheader(
        "Methodological limitations"
    )

    limitations = read(
        "consolidated_limitations"
    )

    module = st.selectbox(
        "Filtr modułu",

        ["ALL"] + sorted(
            limitations.module.unique().tolist()
        )
    )

    if module != "ALL":

        limitations = limitations.loc[
            limitations.module.eq(module)
        ]

    show(
        limitations,
        "methodological_limitations"
    )

    st.caption(
        "Replikacja R została pominięta. "
        "Lokalne przeliczenie skoroszytu Excel "
        "nie zostało jeszcze potwierdzone."
    )

    with st.expander(
        "Consolidated Audit JSON"
    ):

        st.json(AUDIT)


# ============================================================
# MODULE 14. RESEARCH GALLERY
# ============================================================

def research_gallery():

    header(
        "Research Gallery",
        "74 zweryfikowane grafiki | PNG 300 DPI | SVG"
    )

    category = st.radio(
        "Kategoria",
        ["Financial", "Econometric"],
        horizontal=True
    )

    items = {
        item["chart"]: item
        for item in GALLERY
        if item["category"] == category
    }

    selected = st.selectbox(
        "Wybierz grafikę",
        sorted(items)
    )

    item = items[selected]

    files = item["sha256"]

    png = next(
        p for p in files
        if p.endswith(".png")
    )

    svg = next(
        p for p in files
        if p.endswith(".svg")
    )

    png_path = verify_hash(
        png,
        files[png]
    )

    svg_path = verify_hash(
        svg,
        files[svg]
    )

    st.image(
        str(png_path),
        use_container_width=True
    )

    st.caption(item["source"])
    st.caption(item["note"])

    c1, c2 = st.columns(2)

    c1.download_button(
        "Pobierz PNG",
        data=png_path.read_bytes(),
        file_name=png_path.name,
        mime="image/png"
    )

    c2.download_button(
        "Pobierz SVG",
        data=svg_path.read_bytes(),
        file_name=svg_path.name,
        mime="image/svg+xml"
    )


# ============================================================
# DASHBOARD ROUTER
# ============================================================

def dashboard():

    global AUDIT, HASHES, GALLERY

    configure_interface()

    try:

        if "verified_project" not in st.session_state:

            with st.spinner(
                "Verifying research data..."
            ):

                st.session_state[
                    "verified_project"
                ] = verify_project()

        AUDIT, HASHES, GALLERY = (
            st.session_state["verified_project"]
        )

    except Exception as error:

        st.error(
            f"Project verification failed: {error}"
        )

        st.stop()

    # --------------------------------------------------------
    # SIDEBAR
    # Fixed HTML rendering
    # --------------------------------------------------------

    with st.sidebar:

        sidebar_brand()

        st.divider()

        page = st.radio(
            "RESEARCH MODULES",
            PAGES,
            key="research_navigation"
        )

        st.divider()

        st.caption(
            "Analysis cutoff: 31.10.2026"
        )

        st.caption(
            "Market: United States"
        )

        st.caption(
            "Currency: USD"
        )

        st.caption(
            "Mode: Historical Research"
        )

        if st.button(
            "Ponownie zweryfikuj dane"
        ):

            st.session_state.pop(
                "verified_project",
                None
            )

            st.rerun()

        st.caption(
            "Źródła zweryfikowane przy rozpoczęciu "
            "sesji aplikacji."
        )

    # --------------------------------------------------------
    # MODULE ROUTING
    # --------------------------------------------------------

    routes = [
        overview,
        company_analysis,
        market_sector,
        financial_performance,
        capm,
        fama_french,
        apt,
        panel_econometrics,
        risk_management,
        event_study,
        esg,
        model_comparison,
        audit_quality,
        research_gallery
    ]

    require(
        len(routes) == len(PAGES),
        "Dashboard route mismatch"
    )

    try:

        routes[
            PAGES.index(page)
        ]()

    except Exception as error:

        st.error(
            f"Module execution error: {error}"
        )

        st.exception(error)

    st.divider()

    st.caption(
        "Financial Analysis Project | "
        "Research and educational purposes | "
        "Historical data | "
        f"Dashboard version {VERSION}"
    )


# ============================================================
# COMMAND-LINE INTEGRITY CHECK
# ============================================================

def validation_check():

    output = (
        R / "dashboard_validation_audit.json"
    )

    try:

        audit, hashes, gallery = (
            verify_project()
        )

        report = dict(
            created_utc=datetime.now(
                timezone.utc
            ).isoformat(),

            dashboard_version=VERSION,

            status="PASS",

            analysis_cutoff=CUTOFF,

            verified_data_files=len(hashes),

            verified_graphics=len(gallery),

            verified_graphic_files=sum(
                len(item["sha256"])
                for item in gallery
            ),

            configured_dashboard_modules=len(
                PAGES
            ),

            interface_theme="PROFESSIONAL_DARK_V2_1",

            html_rendering_method=(
                "CONTINUOUS_HTML_STRINGS"
            ),

            ui_runtime_verified=False,

            error_count=0
        )

        output.write_text(
            json.dumps(
                report,
                indent=2
            ),
            encoding="utf-8"
        )

        print("=" * 65)
        print("DASHBOARD VALIDATION SUMMARY")
        print("=" * 65)

        print(
            f"Dashboard version: {VERSION}"
        )

        print(
            f"Verified data files: {len(hashes)}/81"
        )

        print(
            f"Verified figures: {len(gallery)}/74"
        )

        print(
            "Verified graphic files: "
            f"{report['verified_graphic_files']}/148"
        )

        print(
            "Configured dashboard modules: "
            f"{len(PAGES)}/14"
        )

        print(
            "Interface theme: PROFESSIONAL DARK V2.1"
        )

        print(
            "HTML rendering: CONTINUOUS STRINGS"
        )

        print("UI runtime verified: NO")
        print("Errors: 0")
        print("Integrity audit status: PASS")
        print("=" * 65)

    except Exception as error:

        output.write_text(
            json.dumps(
                dict(
                    status="FAIL",
                    dashboard_version=VERSION,
                    error_count=1,
                    error_message=str(error)
                ),
                indent=2
            ),
            encoding="utf-8"
        )

        raise


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    if "--check" in sys.argv:

        validation_check()

    else:

        dashboard()
