
from pathlib import Path
from datetime import datetime, timezone

import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from matplotlib.ticker import PercentFormatter, MaxNLocator


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / 'charts/15A_financial'

OUT.mkdir(parents=True, exist_ok=True)

AUDIT = ROOT / 'results/consolidated_results_audit.json'

DEST = ROOT / 'results/financial_visualization_audit.json'

TICKERS = sorted(
    'AAPL AMZN CAT GOOGL JNJ JPM NEE NEM WMT XOM'.split()
)

NAVY, TEAL, GREEN, RED, GOLD, GRAY = (
    '#14283F',
    '#28778D',
    '#238064',
    '#B74C55',
    '#D2A45D',
    '#7D8B9B'
)

COLORS = [
    '#14283F',
    '#28778D',
    '#238064',
    '#B74C55',
    '#A56D28',
    '#78649A',
    '#4B86C2',
    '#64834C',
    '#AD6D91',
    '#7D8B9B'
]


# ============================================================
# PROFESSIONAL VISUAL STYLE
# ============================================================

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'text.color': NAVY,
    'axes.labelcolor': NAVY,
    'axes.edgecolor': '#D8E0E8',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.titleweight': 'bold',
    'axes.titlecolor': NAVY,
    'xtick.color': GRAY,
    'ytick.color': GRAY,
    'axes.grid': True,
    'grid.alpha': .22,
    'grid.color': '#AAB8C6',
    'axes.axisbelow': True,
    'figure.facecolor': 'white',
    'legend.frameon': False,
    'svg.fonttype': 'none',
    'savefig.facecolor': 'white'
})

manifest = []
sources = {}


# ============================================================
# SOURCE INTEGRITY VERIFICATION
# ============================================================

def sha(p):

    return hashlib.sha256(
        p.read_bytes()
    ).hexdigest()


def require(condition, message):

    if not condition:

        raise ValueError(message)


def read(path, rows):

    p = ROOT / path

    expected = hashes.get(path)

    require(
        expected is not None
        and sha(p) == expected,
        f'SHA-256: {path}'
    )

    sources[path] = expected

    d = pd.read_csv(
        p,
        encoding='utf-8-sig',
        float_precision='round_trip'
    )

    require(
        len(d) == rows,
        f'Row count: {path}'
    )

    return d


# ============================================================
# COMMON CHART ENGINE
# ============================================================

def fig(
    title,
    subtitle,
    shape=(1, 1),
    size=(11, 6.6)
):

    f, ax = plt.subplots(
        *shape,
        figsize=size,
        squeeze=False
    )

    f.subplots_adjust(
        left=.085,
        right=.96,
        top=.81,
        bottom=.18,
        hspace=.48,
        wspace=.31
    )

    f.text(
        .085, .95,
        title,
        fontsize=20,
        weight='bold',
        va='top'
    )

    f.text(
        .085, .89,
        subtitle,
        fontsize=10,
        color=GRAY,
        va='top'
    )

    return f, ax.ravel()


def save(f, name, source, note=''):

    f.text(
        .085, .078,
        source,
        fontsize=8,
        color=GRAY
    )

    f.text(
        .085, .045,
        note,
        fontsize=8,
        color=GRAY
    )

    f.text(
        .96, .045,
        'FAP | 15A',
        ha='right',
        fontsize=8,
        color=GRAY,
        weight='bold'
    )

    files = {}

    for ext in ('png', 'svg'):

        p = OUT / f'{name}.{ext}'

        f.savefig(
            p,
            dpi=300 if ext == 'png' else None
        )

        require(
            p.stat().st_size > 1000,
            f'Invalid chart: {p.name}'
        )

        files[
            p.relative_to(ROOT).as_posix()
        ] = sha(p)

    plt.close(f)

    manifest.append(
        dict(
            chart=name,
            source=source,
            note=note,
            sha256=files
        )
    )

    print(
        f'{len(manifest):02d} | {name} | PASS',
        flush=True
    )


def pct(ax):

    ax.yaxis.set_major_formatter(
        PercentFormatter(1)
    )


def timeaxis(ax, monthly=False):

    ax.xaxis.set_major_locator(
        mdates.AutoDateLocator(
            minticks=4,
            maxticks=7
        )
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter(
            '%Y' if monthly else '%m.%y'
        )
    )

    ax.tick_params(
        axis='x',
        labelsize=9
    )


def bars(ax, x, y, color=TEAL):

    y = np.asarray(y, dtype=float)

    ax.bar(
        x,
        y,
        color=[
            color if v >= 0 else RED
            for v in y
        ]
    )

    ax.axhline(
        0,
        color=GRAY,
        lw=.7
    )


def ranked(
    ax,
    series,
    percentage=True,
    color=TEAL
):

    s = series.sort_values()

    ax.barh(
        s.index,
        s.values,
        color=[
            color if v >= 0 else RED
            for v in s
        ]
    )

    ax.axvline(
        0,
        color=GRAY,
        lw=.7
    )

    if percentage:

        ax.xaxis.set_major_formatter(
            PercentFormatter(1)
        )

    ax.margins(x=.16)

    for i, v in enumerate(s):

        ax.annotate(
            f'{v:.1%}' if percentage
            else f'{v:.1f}',
            (v, i),
            xytext=(
                5 if v >= 0 else -5,
                0
            ),
            textcoords='offset points',
            va='center',
            ha='left' if v >= 0 else 'right',
            fontsize=9
        )


def path_for(frequency, instrument):

    return paths[
        (paths.frequency == frequency)
        & (paths.instrument == instrument)
    ].sort_values('session_date')


def plot_path(
    ax,
    frequency,
    instrument,
    color,
    lw=1.5,
    label=None
):

    p = path_for(
        frequency,
        instrument
    )

    require(
        len(p) == (
            251 if frequency == 'daily'
            else 61
        ),
        f'Path: {instrument}'
    )

    ax.plot(
        p.session_date,
        p.wealth_index,
        color=color,
        lw=lw,
        label=label or instrument
    )


def missing(ax, x, y):

    for i, v in zip(x, y):

        if pd.isna(v):

            ax.annotate(
                'n/d',
                (i, 0),
                xytext=(0, 5),
                textcoords='offset points',
                ha='center',
                fontsize=8,
                color=GRAY
            )


def fiscal_axis(ax, x, labels):

    ax.set_xticks(
        x,
        labels,
        rotation=35,
        ha='right',
        fontsize=8
    )

    ax.yaxis.set_major_locator(
        MaxNLocator(5)
    )


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    global hashes, paths

    audit = json.loads(
        AUDIT.read_text(
            encoding='utf-8-sig'
        )
    )

    require(
        audit['status'] in [
            'PASS',
            'PASS_WITH_WARNINGS',
            'PASS_WITH_LIMITATIONS'
        ]
        and audit['error_count'] == 0
        and audit['analysis_cutoff'] == '2026-10-31'
        and audit['consolidation_completed'],
        'Consolidated audit failed'
    )

    hashes = {
        **audit['source_sha256'],
        **audit['output_sha256']
    }


    # ========================================================
    # 01. LOAD VERIFIED INPUTS
    # ========================================================

    paths = read(
        'data/processed/investment_performance_paths.csv',
        6864
    )

    daily = read(
        'data/processed/market_returns_daily.csv',
        2500
    )

    monthly = read(
        'data/processed/market_returns_monthly.csv',
        600
    )

    fin = read(
        'data/processed/company_financial_ratios_annual.csv',
        50
    )

    sector = read(
        'data/processed/company_sector_snapshot.csv',
        10
    )

    macro = read(
        'data/processed/macro_factors_monthly.csv',
        60
    )

    desc = read(
        'results/descriptive_statistics.csv',
        44
    )

    corr = read(
        'results/return_covariance_correlation.csv',
        200
    )

    risk = read(
        'results/var_es_results.csv',
        60
    )

    master = read(
        'results/consolidated_company_summary.csv',
        10
    ).set_index('ticker')

    require(
        sorted(master.index) == TICKERS,
        'Company coverage'
    )

    for d in (paths, daily, monthly):

        d['session_date'] = pd.to_datetime(
            d.session_date
        )

    for d in (daily, monthly):

        require(
            not d.duplicated([
                'ticker',
                'session_date'
            ]).any(),
            'Duplicate return keys'
        )

    require(
        not fin.duplicated([
            'ticker',
            'fiscal_period_end'
        ]).any(),
        'Duplicate fiscal periods'
    )

    require(
        not paths.duplicated([
            'frequency',
            'instrument',
            'session_date'
        ]).any(),
        'Duplicate paths'
    )


    # ========================================================
    # 02. INDIVIDUAL STOCK MARKET PROFILES
    # 10 FIGURES
    # ========================================================

    for ticker in TICKERS:

        d = daily[
            daily.ticker == ticker
        ].sort_values('session_date')

        m = monthly[
            monthly.ticker == ticker
        ].sort_values('session_date')

        require(
            len(d) == 250
            and len(m) == 60,
            f'Return coverage: {ticker}'
        )

        p = path_for(
            'daily',
            ticker
        )

        f, a = fig(
            f'{ticker} | {master.loc[ticker, "company"]}',
            'Profil giełdowy • 250 sesji / 60 miesięcy',
            (2, 2),
            (12, 8)
        )

        # Daily adjusted stock price

        a[0].plot(
            d.session_date,
            d.stock_close,
            color=NAVY,
            lw=1.6
        )

        a[0].set(
            title='Cena zamknięcia (skorygowana)',
            ylabel='USD'
        )

        timeaxis(a[0])

        # Daily returns

        a[1].bar(
            d.session_date,
            d.stock_return,
            color=np.where(
                d.stock_return >= 0,
                GREEN,
                RED
            ),
            width=.9
        )

        a[1].set_title(
            'Dzienne stopy zwrotu'
        )

        pct(a[1])

        timeaxis(a[1])

        # Five-year relative investment performance

        for instrument, color in [
            (ticker, NAVY),
            (
                master.loc[ticker, 'sector_etf'],
                TEAL
            ),
            ('SP500', GRAY)
        ]:

            plot_path(
                a[2],
                'monthly',
                instrument,
                color
            )

        a[2].set_title(
            'Wartość indeksu inwestycji (start = 100)'
        )

        a[2].legend(
            ncol=3,
            fontsize=8
        )

        timeaxis(a[2], True)

        # Daily drawdown

        a[3].fill_between(
            p.session_date,
            p.drawdown,
            0,
            color=RED,
            alpha=.27
        )

        a[3].plot(
            p.session_date,
            p.drawdown,
            color=RED,
            lw=1
        )

        a[3].set_title(
            'Obsunięcie kapitału – dzienne'
        )

        pct(a[3])

        timeaxis(a[3])

        save(
            f,
            f'01_market_{ticker}',
            'Źródło: Stooq, FRED, dane sektorowe i obliczenia projektu.',
            'Cena skorygowana; S&P 500 jest indeksem cenowym.'
        )


    # ========================================================
    # 03. INDIVIDUAL FINANCIAL PROFILES
    # 10 FIGURES
    # ========================================================

    for ticker in TICKERS:

        d = fin[
            fin.ticker == ticker
        ].sort_values('fiscal_period_end')

        require(
            len(d) == 5,
            f'Fiscal coverage: {ticker}'
        )

        x = np.arange(len(d))

        labels = d.fiscal_period_end.tolist()

        f, a = fig(
            f'{ticker} | {master.loc[ticker, "company"]}',
            'Profil finansowy • pięć zakończonych okresów fiskalnych',
            (2, 3),
            (15, 9)
        )

        # Revenue, net income, margin and EPS

        for ax, col, title, scale in [
            (
                a[0],
                'revenue',
                'Przychody',
                1e9
            ),
            (
                a[1],
                'net_income',
                'Zysk netto',
                1e9
            ),
            (
                a[3],
                'net_profit_margin_parent',
                'Marża zysku netto',
                1
            ),
            (
                a[4],
                'eps_diluted',
                'Rozwodniony EPS',
                1
            )
        ]:

            y = d[col] / scale

            bars(ax, x, y)

            missing(ax, x, y)

            ax.set_title(title)

            ax.set_ylabel(
                'mld USD'
                if scale == 1e9
                else (
                    'USD / akcję'
                    if col == 'eps_diluted'
                    else ''
                )
            )

            if col == 'net_profit_margin_parent':

                pct(ax)

        # Balance sheet

        for j, (col, label, color) in enumerate([
            ('total_assets', 'Aktywa', NAVY),
            ('total_liabilities', 'Zobowiązania', TEAL)
        ]):

            a[2].bar(
                x + (j - .5) * .34,
                d[col] / 1e9,
                width=.34,
                label=label,
                color=color
            )

        a[2].set(
            title='Bilans',
            ylabel='mld USD'
        )

        a[2].legend(fontsize=8)

        # Operating and free cash flow

        for j, (col, label, color) in enumerate([
            ('operating_cash_flow', 'OCF', NAVY),
            ('free_cash_flow', 'FCF', TEAL)
        ]):

            y = d[col] / 1e9

            pos = x + (j - .5) * .34

            a[5].bar(
                pos,
                y,
                width=.34,
                label=label,
                color=color
            )

            missing(
                a[5],
                pos,
                y
            )

        a[5].set(
            title='Przepływy pieniężne',
            ylabel='mld USD'
        )

        a[5].legend(fontsize=8)

        a[5].axhline(
            0,
            color=GRAY,
            lw=.7
        )

        for ax in a:

            fiscal_axis(
                ax,
                x,
                labels
            )

        save(
            f,
            f'02_financial_{ticker}',
            'Źródło: SEC EDGAR, zatwierdzone dane finansowe i wskaźniki projektu.',
            'n/d = brak porównywalnej wartości; daty oznaczają koniec okresu fiskalnego.'
        )


    # ========================================================
    # 04. COMPARATIVE INVESTMENT PERFORMANCE
    # ========================================================

    for frequency, tag in [
        ('daily', '1y'),
        ('monthly', '5y')
    ]:

        f, a = fig(
            'Wartość inwestycji | ' + tag,
            'Wartość początkowa = 100; wszystkie spółki i benchmark S&P 500',
            size=(13, 7)
        )

        for ticker, color in zip(
            TICKERS,
            COLORS
        ):

            plot_path(
                a[0],
                frequency,
                ticker,
                color,
                1.4
            )

        p = path_for(
            frequency,
            'SP500'
        )

        a[0].plot(
            p.session_date,
            p.wealth_index,
            '--',
            color='black',
            lw=2,
            label='SP500'
        )

        timeaxis(
            a[0],
            frequency == 'monthly'
        )

        a[0].legend(
            ncol=6,
            loc='upper left',
            fontsize=9
        )

        a[0].set_ylabel(
            'Indeks wartości'
        )

        save(
            f,
            f'03_wealth_{tag}',
            'Źródło: Stooq, FRED i obliczenia projektu.',
            'Okres: XI 2025 – X 2026'
            if tag == '1y'
            else 'Okres: XI 2021 – X 2026'
        )


    # ========================================================
    # 05. RISK-RETURN SCATTER PLOT
    # ========================================================

    f, a = fig(
        'Rentowność a zmienność',
        'Pięć lat • annualizacja na podstawie miesięcznych stóp zwrotu'
    )

    for ticker, color in zip(
        TICKERS,
        COLORS
    ):

        r = master.loc[ticker]

        a[0].scatter(
            r.annualized_volatility,
            r.annualized_geometric_return,
            s=65,
            color=color,
            label=ticker
        )

    a[0].xaxis.set_major_formatter(
        PercentFormatter(1)
    )

    pct(a[0])

    a[0].set(
        xlabel='Zmienność annualizowana',
        ylabel='Roczna geometryczna stopa zwrotu'
    )

    a[0].legend(
        ncol=2,
        loc='best',
        fontsize=9
    )

    a[0].margins(.18)

    save(
        f,
        '04_risk_return',
        'Źródło: obliczenia projektu na podstawie Stooq.',
        'Zależność opisowa; nie jest to prognoza rentowności.'
    )


    # ========================================================
    # 06. CUMULATIVE RETURN AND MAXIMUM DRAWDOWN
    # ========================================================

    d = desc[
        (desc.frequency == 'monthly')
        & (desc.asset_type == 'STOCK')
    ].set_index('instrument')

    f, a = fig(
        'Wyniki inwestycyjne | 60 miesięcy',
        'Ranking odrębnych miar – bez łącznego scoringu',
        (1, 2),
        (14, 7)
    )

    ranked(
        a[0],
        d.cumulative_return
    )

    a[0].set_title(
        'Skumulowana stopa zwrotu'
    )

    ranked(
        a[1],
        d.maximum_drawdown,
        color=RED
    )

    a[1].set_title(
        'Maksymalne obsunięcie (wartość dodatnia)'
    )

    save(
        f,
        '05_return_drawdown',
        'Źródło: descriptive_statistics.csv.',
        'Obsunięcie mierzone na miesięcznej ścieżce wartości.'
    )


    # ========================================================
    # 07. CORRELATION HEATMAPS
    # ========================================================

    for frequency in (
        'daily',
        'monthly'
    ):

        d = corr[
            corr.frequency == frequency
        ].pivot(
            index='ticker_i',
            columns='ticker_j',
            values='correlation'
        ).loc[TICKERS, TICKERS]

        f, a = fig(
            'Korelacje stóp zwrotu',
            '250 sesji'
            if frequency == 'daily'
            else '60 miesięcy',
            size=(10, 8)
        )

        im = a[0].imshow(
            d,
            cmap='RdBu',
            vmin=-1,
            vmax=1
        )

        a[0].grid(False)

        a[0].set_xticks(
            range(10),
            TICKERS,
            rotation=45,
            ha='right'
        )

        a[0].set_yticks(
            range(10),
            TICKERS
        )

        for i in range(10):

            for j in range(10):

                a[0].text(
                    j,
                    i,
                    f'{d.iloc[i, j]:.2f}',
                    ha='center',
                    va='center',
                    fontsize=8,
                    color='white'
                    if abs(d.iloc[i, j]) > .65
                    else NAVY
                )

        f.colorbar(
            im,
            ax=a[0],
            fraction=.045,
            pad=.04
        )

        save(
            f,
            f'06_correlation_{frequency}',
            'Źródło: return_covariance_correlation.csv.',
            'Korelacja Pearsona; stała skala od -1 do +1.'
        )


    # ========================================================
    # 08. SECTOR PERFORMANCE
    # ========================================================

    d = desc[
        (desc.frequency == 'monthly')
        & (desc.asset_type == 'SECTOR_ETF')
    ].set_index('instrument')

    f, a = fig(
        'Sektory USA | wyniki ETF',
        'Pięć lat • dziesięć sektorowych funduszy ETF',
        (1, 2),
        (14, 7)
    )

    ranked(
        a[0],
        d.cumulative_return
    )

    a[0].set_title(
        'Skumulowana stopa zwrotu'
    )

    ranked(
        a[1],
        d.annualized_volatility,
        color=GOLD
    )

    a[1].set_title(
        'Zmienność annualizowana'
    )

    save(
        f,
        '07_sector_performance',
        'Źródło: dane sektorowe i descriptive_statistics.csv.',
        'ETF stanowi przybliżenie wyników sektora.'
    )


    # ========================================================
    # 09. SECTOR VALUATION
    # ========================================================

    d = sector.set_index('sector_etf')

    f, a = fig(
        'Sektory USA | wskaźniki wyceny',
        'Migawka na 30.09.2026 • dane funduszy ETF',
        (1, 2),
        (14, 7)
    )

    ranked(
        a[0],
        d.forward_pe,
        False
    )

    a[0].set_title(
        'Forward P/E (x)'
    )

    ranked(
        a[1],
        d.price_to_book,
        False
    )

    a[1].set_title(
        'P/B (x)'
    )

    save(
        f,
        '08_sector_valuation',
        'Źródło: State Street, company_sector_snapshot.csv.',
        'Wskaźniki ETF, nie indywidualnych spółek; migawka, nie szereg historyczny.'
    )


    # ========================================================
    # 10. US MACROECONOMIC ENVIRONMENT
    # ========================================================

    macro['date'] = pd.to_datetime(
        macro.month + '-01'
    )

    f, a = fig(
        'USA | otoczenie makroekonomiczne',
        'XI 2021 – X 2026 • dane miesięczne FRED',
        (2, 2),
        (12, 8)
    )

    for col, color in [
        ('fedfunds', NAVY),
        ('gs10', TEAL),
        ('tb3ms', GOLD)
    ]:

        a[0].plot(
            macro.date,
            macro[col],
            label=col.upper(),
            color=color
        )

    a[0].set(
        title='Stopy procentowe i rentowności',
        ylabel='%'
    )

    a[0].legend(fontsize=8)

    a[1].plot(
        macro.date,
        macro.inflation_log * 100,
        color=TEAL
    )

    a[1].set(
        title='Miesięczna log-zmiana CPI',
        ylabel='%'
    )

    a[2].plot(
        macro.date,
        macro.unrate,
        color=NAVY
    )

    a[2].set(
        title='Stopa bezrobocia',
        ylabel='%'
    )

    a[3].plot(
        macro.date,
        macro.vixcls,
        color=RED
    )

    a[3].set(
        title='VIX – średnia miesięczna',
        ylabel='pkt'
    )

    for ax in a:

        timeaxis(ax, True)

    save(
        f,
        '09_us_macro',
        'Źródło: FRED, macro_factors_monthly.csv.',
        'Braki pozostają lukami; dane mogą zawierać późniejsze rewizje.'
    )


    # ========================================================
    # 11. VALUE AT RISK AND EXPECTED SHORTFALL
    # ========================================================

    f, a = fig(
        'Ryzyko skrajnych strat | VaR i ES',
        'Jednodniowe ryzyko na 30.10.2026 • poziom ufności 99%',
        (1, 2),
        (15, 7)
    )

    methods = [
        'HISTORICAL',
        'NORMAL',
        'EWMA_NORMAL'
    ]

    labels = [
        'Historical',
        'Normal',
        'EWMA'
    ]

    x = np.arange(10)

    for ax, col, title in [
        (
            a[0],
            'var_return',
            'Value at Risk'
        ),
        (
            a[1],
            'es_return',
            'Expected Shortfall'
        )
    ]:

        for j, (
            method,
            label,
            color
        ) in enumerate(
            zip(
                methods,
                labels,
                [NAVY, TEAL, GOLD]
            )
        ):

            y = risk[
                (risk.confidence == 99)
                & (risk.method == method)
            ].set_index(
                'ticker'
            ).loc[TICKERS, col]

            ax.bar(
                x + (j - 1) * .25,
                y,
                width=.24,
                label=label,
                color=color
            )

        ax.set_xticks(
            x,
            TICKERS,
            rotation=45,
            ha='right'
        )

        ax.set_title(title)

        pct(ax)

        ax.legend(fontsize=8)

    save(
        f,
        '10_var_es',
        'Źródło: var_es_results.csv.',
        'Dodatnie wartości oznaczają stratę; VaR nie jest maksymalną możliwą stratą.'
    )


    # ========================================================
    # 12. FINAL VISUALIZATION AUDIT
    # ========================================================

    require(
        len(manifest) == 30,
        'Expected 30 chart figures'
    )

    report = dict(
        status='PASS',

        created_utc=datetime.now(
            timezone.utc
        ).isoformat(),

        analysis_cutoff='2026-10-31',

        parent_audit_sha256=sha(AUDIT),

        source_sha256=sources,

        charts=len(manifest),

        graphic_files=2 * len(manifest),

        dpi=300,

        error_count=0,

        matplotlib_version=matplotlib.__version__,

        manifest=manifest
    )

    DEST.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False
        ),
        encoding='utf-8'
    )

    print(
        '\nFINANCIAL VISUALIZATION SUMMARY'
    )

    print(
        f'Verified source files: {len(sources)}/10\n'
        f'Figures: {len(manifest)}/30\n'
        'PNG: 30/30\n'
        'SVG: 30/30\n'
        'Errors: 0\n'
        'Audit status: PASS'
    )


# ============================================================
# EXECUTION
# ============================================================

if __name__ == '__main__':

    try:

        main()

    except Exception as e:

        DEST.write_text(
            json.dumps(
                dict(
                    status='FAIL',
                    error_count=1,
                    error_message=str(e)
                ),
                indent=2
            ),
            encoding='utf-8'
        )

        plt.close('all')

        raise
