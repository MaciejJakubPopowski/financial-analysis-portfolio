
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

from matplotlib.ticker import PercentFormatter


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

R = ROOT / 'results'

OUT = ROOT / 'charts/15B_econometric'

PARENT = R / 'consolidated_results_audit.json'

DEST = R / 'econometric_visualization_audit.json'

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

METHODS = [
    'HISTORICAL',
    'NORMAL',
    'EWMA_NORMAL'
]

MODELS = [
    'CAPM',
    'FF3',
    'FF5',
    'APT_A',
    'APT_B',
    'APT_C'
]

PANEL = [
    'POOLED_OLS',
    'FIXED_EFFECTS',
    'RANDOM_EFFECTS'
]

COLORS = [
    NAVY,
    TEAL,
    GOLD
]

SOURCES, MANIFEST = {}, []


# ============================================================
# PROFESSIONAL VISUAL STYLE
# ============================================================

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'text.color': NAVY,
    'axes.labelcolor': NAVY,
    'axes.titlecolor': NAVY,
    'axes.titleweight': 'bold',
    'axes.edgecolor': '#D8E0E8',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.color': GRAY,
    'ytick.color': GRAY,
    'axes.grid': True,
    'grid.alpha': .22,
    'axes.axisbelow': True,
    'legend.frameon': False,
    'svg.fonttype': 'path'
})


# ============================================================
# SOURCE VERIFICATION
# ============================================================

def check(ok, msg):

    if not ok:

        raise ValueError(msg)


def sha(p):

    return hashlib.sha256(
        p.read_bytes()
    ).hexdigest()


def read(name, n, keys):

    p = R / (name + '.csv')

    rel = p.relative_to(ROOT).as_posix()

    check(
        rel in HASHES
        and sha(p) == HASHES[rel],
        'SHA-256: ' + rel
    )

    d = pd.read_csv(
        p,
        encoding='utf-8-sig',
        float_precision='round_trip'
    )

    check(
        len(d) == n
        and not d.duplicated(keys).any()
        and not d[keys].isna().any().any(),
        'Rows/keys: ' + name
    )

    check(
        not np.isinf(
            d.select_dtypes(
                include=np.number
            ).to_numpy()
        ).any(),
        'Infinity: ' + name
    )

    SOURCES[rel] = HASHES[rel]

    return d


# ============================================================
# COMMON CHART ENGINE
# ============================================================

def fig(
    title,
    sub,
    shape=(1, 1),
    size=(11, 6.6)
):

    f, a = plt.subplots(
        *shape,
        figsize=size,
        squeeze=False
    )

    f.subplots_adjust(
        left=.16,
        right=.94,
        top=.80,
        bottom=.18,
        hspace=.6,
        wspace=.36
    )

    f.text(
        .07,
        .96,
        title,
        fontsize=20,
        weight='bold',
        va='top'
    )

    f.text(
        .07,
        .90,
        sub,
        fontsize=10,
        color=GRAY,
        va='top'
    )

    return f, a.ravel()


def save(f, name, source, note):

    f.text(
        .07,
        .075,
        'Źródło: ' + source,
        fontsize=8,
        color=GRAY
    )

    f.text(
        .07,
        .045,
        note,
        fontsize=8,
        color=GRAY
    )

    f.text(
        .97,
        .045,
        'FAP | 15B',
        ha='right',
        fontsize=8,
        color=GRAY
    )

    files = {}

    for ext in ['png', 'svg']:

        p = OUT / f'{name}.{ext}'

        f.savefig(
            p,
            dpi=300 if ext == 'png' else None
        )

        check(
            p.stat().st_size > 1000,
            'Chart: ' + p.name
        )

        files[
            p.relative_to(ROOT).as_posix()
        ] = sha(p)

    plt.close(f)

    MANIFEST.append(
        dict(
            chart=name,
            source=source,
            note=note,
            sha256=files
        )
    )

    print(
        f'{len(MANIFEST):02d} | {name} | PASS',
        flush=True
    )


def pct(ax, axis='y'):

    (
        ax.yaxis
        if axis == 'y'
        else ax.xaxis
    ).set_major_formatter(
        PercentFormatter(1)
    )


# ============================================================
# FOREST PLOTS
# ============================================================

def forest(
    ax,
    d,
    v,
    lo,
    hi,
    labels,
    ref=0,
    sign=None,
    percent=False
):

    check(
        np.isfinite(
            d[[v, lo, hi]].to_numpy()
        ).all(),
        'Forest nonfinite'
    )

    for i, (_, r) in enumerate(d.iterrows()):

        check(
            r[lo] <= r[v] <= r[hi],
            'Invalid CI'
        )

        ax.errorbar(
            r[v],
            i,
            xerr=[
                [r[v] - r[lo]],
                [r[hi] - r[v]]
            ],
            fmt='o',
            color=(
                TEAL
                if sign is None or r[sign]
                else GRAY
            ),
            capsize=3
        )

    ax.set_yticks(
        range(len(d)),
        list(labels)
    )

    ax.invert_yaxis()

    ax.axvline(
        ref,
        color=RED,
        ls='--',
        lw=1
    )

    if percent:

        pct(ax, 'x')


# ============================================================
# HEATMAPS
# ============================================================

def heat(
    f,
    ax,
    m,
    title,
    stars=None,
    symmetric=True
):

    v = m.to_numpy(float)

    check(
        np.isfinite(v).all(),
        'Heatmap nonfinite'
    )

    lim = max(
        float(np.abs(v).max()),
        1e-10
    )

    im = ax.imshow(
        v,
        aspect='auto',
        cmap='RdBu' if symmetric else 'Blues',
        vmin=-lim if symmetric else 0,
        vmax=lim if symmetric else 1
    )

    ax.grid(False)

    ax.set_title(title)

    ax.set_xticks(
        range(len(m.columns)),
        m.columns,
        rotation=25,
        ha='right',
        fontsize=8
    )

    ax.set_yticks(
        range(len(m.index)),
        m.index,
        fontsize=9
    )

    for i in range(v.shape[0]):

        for j in range(v.shape[1]):

            shade = im.norm(v[i, j])

            white = (
                shade > .8
                or (symmetric and shade < .18)
            )

            ax.text(
                j,
                i,
                f'{v[i, j]:.2f}' + (
                    '*'
                    if stars is not None
                    and stars.iloc[i, j]
                    else ''
                ),
                ha='center',
                va='center',
                fontsize=8,
                color='white' if white else NAVY
            )

    f.colorbar(
        im,
        ax=ax,
        fraction=.035,
        pad=.03
    )


def matrix(d, v, params):

    return d.pivot(
        index='ticker',
        columns='parameter',
        values=v
    ).loc[TICKERS, params]


# ============================================================
# MAIN PROGRAM
# ============================================================

def main():

    global HASHES

    OUT.mkdir(
        parents=True,
        exist_ok=True
    )

    a = json.loads(
        PARENT.read_text(
            encoding='utf-8-sig'
        )
    )

    check(
        a['status'] in [
            'PASS',
            'PASS_WITH_WARNINGS',
            'PASS_WITH_LIMITATIONS'
        ]
        and a['error_count'] == 0
        and a['consolidation_completed']
        and a['analysis_cutoff'] == '2026-10-31',
        'Parent audit'
    )

    HASHES = {
        **a['source_sha256'],
        **a['output_sha256']
    }


    # ========================================================
    # 01. LOAD 18 VERIFIED SOURCE TABLES
    # ========================================================

    cap = read(
        'capm_results',
        60,
        ['model_id']
    )

    ff = read(
        'fama_french_coefficients',
        140,
        ['model_id', 'parameter']
    )

    apt = read(
        'apt_coefficients',
        190,
        ['model_id', 'parameter']
    )

    cm = read(
        'consolidated_common_sample_models',
        60,
        ['ticker', 'specification']
    )

    ms = read(
        'consolidated_model_comparison',
        6,
        ['specification']
    ).set_index('specification').loc[MODELS]

    pc = read(
        'panel_model_coefficients',
        25,
        ['model_id', 'parameter']
    )

    pt = read(
        'panel_specification_tests',
        10,
        ['specification', 'test']
    )

    risk = read(
        'var_es_rolling_forecasts',
        15000,
        ['ticker', 'method', 'confidence', 'forecast_date']
    )

    rb = read(
        'consolidated_risk_backtesting',
        6,
        ['method', 'confidence']
    )

    ar = read(
        'event_abnormal_returns',
        420,
        ['ticker', 'benchmark', 'relative_day']
    )

    car = read(
        'event_cumulative_abnormal_returns',
        80,
        ['ticker', 'benchmark', 'window']
    )

    aar = read(
        'event_average_abnormal_returns',
        42,
        ['benchmark', 'relative_day']
    )

    caar = read(
        'event_caar_window_results',
        8,
        ['benchmark', 'window']
    )

    esg = read(
        'esg_company_results',
        10,
        ['ticker']
    )

    er = read(
        'esg_regression_results',
        4,
        ['specification']
    )

    ec = read(
        'esg_correlation_results',
        12,
        ['specification', 'method']
    )

    loo = read(
        'esg_leave_one_out',
        10,
        ['excluded_ticker']
    )

    inf = read(
        'esg_influence_diagnostics',
        38,
        ['specification', 'ticker']
    )


    # ========================================================
    # 02. CAPM
    # FOUR FIGURES
    # ========================================================

    d = cap[
        (cap.frequency == 'monthly')
        & (cap.benchmark == 'SP500')
    ].set_index(
        'ticker'
    ).loc[TICKERS].reset_index()

    for v, ref, title in [
        ('beta', 1, 'Beta rynkowa'),
        ('alpha', 0, 'Alfa miesięczna')
    ]:

        f, a = fig(
            'CAPM | ' + title,
            'S&P 500 • 59 miesięcy • przedziały HAC 95%'
        )

        forest(
            a[0],
            d,
            v,
            v + '_ci_low',
            v + '_ci_high',
            d.ticker,
            ref,
            percent=v == 'alpha'
        )

        save(
            f,
            '01_capm_' + v,
            'capm_results.csv',
            'Przedziały indywidualne; bez korekty wielokrotnego testowania.'
        )


    # --------------------------------------------------------
    # SECURITY MARKET LINE
    # --------------------------------------------------------

    f, a = fig(
        'CAPM | Security Market Line',
        'Średnie miesięczne stopy zwrotu • S&P 500'
    )

    check(
        np.ptp(d.mean_risk_free_return) < 1e-12
        and np.ptp(d.mean_market_risk_premium) < 1e-12,
        'SML common market'
    )

    x = np.linspace(
        min(0, d.beta.min()) - .1,
        max(1, d.beta.max()) + .1,
        100
    )

    a[0].plot(
        x,
        d.mean_risk_free_return.iloc[0]
        + x * d.mean_market_risk_premium.iloc[0],
        color=NAVY,
        label='Linia CAPM'
    )

    a[0].scatter(
        d.beta,
        d.observed_mean_return,
        color=TEAL,
        label='Średnia obserwowana'
    )

    for r in d.itertuples():

        a[0].annotate(
            r.ticker,
            (r.beta, r.observed_mean_return),
            xytext=(4, 4),
            textcoords='offset points',
            fontsize=8
        )

    a[0].set(
        xlabel='Beta',
        ylabel='Miesięczna stopa zwrotu'
    )

    pct(a[0])

    a[0].legend()

    save(
        f,
        '01_capm_sml',
        'capm_results.csv',
        'Linia ex post; nie prognozuje przyszłych zwrotów.'
    )


    # --------------------------------------------------------
    # CAPM R-SQUARED
    # --------------------------------------------------------

    f, a = fig(
        'CAPM | dopasowanie',
        'Trzy benchmarki • dzienne i miesięczne R²',
        (1, 2),
        (14, 7)
    )

    for ax, freq in zip(
        a,
        ['daily', 'monthly']
    ):

        m = cap[
            cap.frequency == freq
        ].pivot(
            index='ticker',
            columns='benchmark',
            values='r_squared'
        ).loc[
            TICKERS,
            ['SP500', 'SPY', 'FF_MARKET']
        ]

        heat(
            f,
            ax,
            m,
            freq,
            symmetric=False
        )

    save(
        f,
        '01_capm_r2',
        'capm_results.csv',
        'Próby dzienne i miesięczne różnią się; dopasowanie historyczne.'
    )


    # ========================================================
    # 03. FAMA-FRENCH
    # THREE FIGURES
    # ========================================================

    for spec, freq in [
        ('FF3', 'daily'),
        ('FF3', 'monthly'),
        ('FF5', 'monthly')
    ]:

        q = ff[
            (ff.specification == spec)
            & (ff.frequency == freq)
        ]

        params = [
            'mkt_rf',
            'smb',
            'hml'
        ] + (
            ['rmw', 'cma']
            if spec == 'FF5'
            else []
        )

        f, a = fig(
            spec + ' | ekspozycje czynnikowe',
            freq + ' • współczynniki oraz istotność po FDR'
        )

        heat(
            f,
            a[0],
            matrix(q, 'estimate', params),
            'Współczynniki',
            matrix(q, 'significant_fdr_bh', params)
        )

        save(
            f,
            f'02_{spec}_{freq}',
            'fama_french_coefficients.csv',
            '* p po korekcie BH < 0,05; alfa pominięta w macierzy.'
        )


    # ========================================================
    # 04. APT
    # THREE FIGURES
    # ========================================================

    names = {
        'inflation_log': 'CPI',
        'industrial_production_log': 'INDPRO',
        'term_spread_change': 'Term spread',
        'credit_spread_change': 'Credit spread',
        'wti_log_change': 'WTI',
        'ff3_mkt_rf': 'Market'
    }

    for spec in [
        'APT_A',
        'APT_B',
        'APT_C'
    ]:

        q = apt[
            (apt.specification == spec)
            & (apt.parameter != 'alpha')
        ]

        params = (
            q.parameter.drop_duplicates().tolist()
        )

        m = matrix(
            q,
            'standardized_design_estimate',
            params
        ) * 100

        s = matrix(
            q,
            'significant_fdr_bh',
            params
        )

        m.columns = s.columns = [
            names[p.replace('_innovation', '')]
            for p in params
        ]

        f, a = fig(
            spec + ' | ekspozycje makro',
            '57 miesięcy • zmiana zwrotu w p.p. na 1 SD czynnika'
        )

        heat(
            f,
            a[0],
            m,
            'Współczynniki standaryzowanego projektu',
            s
        )

        save(
            f,
            '03_' + spec,
            'apt_coefficients.csv',
            '* p po BH < 0,05; APT_B: innowacje; APT_C: dodatkowy rynek.'
        )


    # ========================================================
    # 05. COMMON-SAMPLE MODEL COMPARISON
    # TWO FIGURES
    # ========================================================

    check(
        cm.observations.eq(57).all(),
        'Common sample'
    )

    f, a = fig(
        'Modele czynnikowe | wspólna próba',
        '57 miesięcy • skorygowane R²'
    )

    heat(
        f,
        a[0],
        cm.pivot(
            index='ticker',
            columns='specification',
            values='adjusted_r_squared'
        ).loc[TICKERS, MODELS],
        'Adj. R²'
    )

    save(
        f,
        '04_common_adj_r2',
        'consolidated_common_sample_models.csv',
        'Ujemne wartości są dopuszczalne; dopasowanie wewnątrz próby.'
    )

    f, a = fig(
        'Modele czynnikowe | kryteria',
        '57 miesięcy • średnie po 10 spółkach',
        (2, 2),
        (13, 8)
    )

    for ax, col, title in zip(
        a,
        [
            'mean_adjusted_r_squared',
            'mean_aic',
            'mean_bic',
            'mean_rmse'
        ],
        [
            'Adj. R² ↑',
            'AIC ↓',
            'BIC ↓',
            'RMSE ↓'
        ]
    ):

        ax.bar(
            MODELS,
            ms[col],
            color=TEAL
        )

        ax.set_title(title)

        ax.tick_params(
            axis='x',
            labelsize=8
        )

        ax.axhline(
            0,
            color=GRAY,
            lw=.7
        )

        if col in [
            'mean_adjusted_r_squared',
            'mean_rmse'
        ]:

            pct(ax)

    save(
        f,
        '04_common_metrics',
        'consolidated_model_comparison.csv',
        'Średnie miary dopasowania, nie wyniki out-of-sample.'
    )


    # ========================================================
    # 06. PANEL MODELS
    # THREE FIGURES
    # ========================================================

    for spec in [
        'BASE',
        'FUNDAMENTAL'
    ]:

        q = pc[
            (pc.specification == spec)
            & (pc.parameter != 'alpha')
        ]

        params = (
            q.parameter.drop_duplicates().tolist()
        )

        f, a = fig(
            'Panel | ' + spec,
            'Pooled OLS, FE, RE • 95% CI klastrowane po spółkach',
            (len(params), 1),
            (11, 4 + 2 * len(params))
        )

        for ax, param in zip(a, params):

            z = q[
                q.parameter == param
            ].set_index(
                'model'
            ).loc[PANEL].reset_index()

            forest(
                ax,
                z,
                'estimate',
                'entity_cluster_ci_low',
                'entity_cluster_ci_high',
                ['Pooled', 'FE', 'RE']
            )

            ax.set_title(
                param,
                fontsize=10
            )

        save(
            f,
            '05_panel_' + spec,
            'panel_model_coefficients.csv',
            'Tylko 10 klastrów; oddzielna skala dla każdego regresora.'
        )


    # --------------------------------------------------------
    # PANEL SPECIFICATION TESTS
    # --------------------------------------------------------

    f, a = fig(
        'Panel | testy specyfikacji',
        'Próg istotności 5% • wartości p'
    )

    tests = [
        'POOLED_VS_FE_F',
        'BREUSCH_PAGAN_LM',
        'HONDA_ONE_SIDED',
        'HAUSMAN_CLASSICAL',
        'MUNDLAK_CLUSTER_ROBUST'
    ]

    m = pt.pivot(
        index='test',
        columns='specification',
        values='p_value'
    ).loc[
        tests,
        ['BASE', 'FUNDAMENTAL']
    ]

    x = np.arange(len(m))

    for j, c in enumerate(m):

        a[0].bar(
            x + (j - .5) * .34,
            m[c],
            width=.34,
            label=c,
            color=COLORS[j]
        )

    a[0].axhline(
        .05,
        color=RED,
        ls='--',
        label='0,05'
    )

    a[0].set_xticks(
        x,
        [
            'F-test',
            'LM',
            'Honda',
            'Hausman',
            'Mundlak'
        ]
    )

    a[0].legend()

    a[0].set_ylabel('p-value')

    save(
        f,
        '05_panel_tests',
        'panel_specification_tests.csv',
        'Testy klasyczne i odporne mają różne założenia.'
    )


    # ========================================================
    # 07. VAR AND EXPECTED SHORTFALL
    # TEN COMPANY FIGURES
    # ========================================================

    risk['forecast_date'] = pd.to_datetime(
        risk.forecast_date
    )

    for ticker in TICKERS:

        f, a = fig(
            ticker + ' | VaR i ES',
            'Jednodniowe prognozy kroczące • 250 sesji poza próbą',
            (2, 2),
            (14, 8)
        )

        for i, conf in enumerate([95, 99]):

            for j, col in enumerate([
                'var_return',
                'es_return'
            ]):

                ax = a[2 * i + j]

                for method, color in zip(
                    METHODS,
                    COLORS
                ):

                    q = risk[
                        (risk.ticker == ticker)
                        & (risk.confidence == conf)
                        & (risk.method == method)
                    ].sort_values('forecast_date')

                    check(
                        len(q) == 250,
                        'Risk sample'
                    )

                    if method == METHODS[0]:

                        ax.plot(
                            q.forecast_date,
                            q.actual_loss,
                            color=GRAY,
                            lw=.65,
                            alpha=.55,
                            label='Strata'
                        )

                    ax.plot(
                        q.forecast_date,
                        q[col],
                        color=color,
                        lw=1.15,
                        label=method.replace('_NORMAL', '')
                    )

                    if j == 0:

                        b = q[q.var_breach == 1]

                        ax.scatter(
                            b.forecast_date,
                            b.actual_loss,
                            s=12,
                            facecolors='none',
                            edgecolors=color,
                            linewidths=.8
                        )

                ax.set_title(
                    ('VaR' if j == 0 else 'ES')
                    + f' {conf}%'
                )

                pct(ax)

                ax.xaxis.set_major_locator(
                    mdates.MonthLocator(
                        interval=3
                    )
                )

                ax.xaxis.set_major_formatter(
                    mdates.DateFormatter(
                        '%m.%y'
                    )
                )

        a[0].legend(
            ncol=2,
            fontsize=8
        )

        save(
            f,
            '06_risk_' + ticker,
            'var_es_rolling_forecasts.csv',
            'Kółka: przekroczenia VaR; ES nie jest progiem kwantylowym.'
        )


    # ========================================================
    # 08. VAR BACKTESTING COMPARISON
    # TWO FIGURES
    # ========================================================

    for conf in [95, 99]:

        q = rb[
            rb.confidence == conf
        ].set_index(
            'method'
        ).loc[METHODS]

        f, a = fig(
            f'Backtesting | {conf}%',
            '10 spółek • 250 sesji każda',
            (1, 2),
            (13, 6.5)
        )

        a[0].bar(
            ['Historical', 'Normal', 'EWMA'],
            q.actual_breaches,
            color=COLORS
        )

        a[0].axhline(
            q.expected_breaches.iloc[0],
            color=RED,
            ls='--',
            label='Oczekiwana'
        )

        a[0].legend()

        a[0].set_title(
            'Liczba przekroczeń'
        )

        a[1].bar(
            ['Historical', 'Normal', 'EWMA'],
            q.mean_quantile_loss,
            color=COLORS
        )

        a[1].set_title(
            'Średni pinball loss ↓'
        )

        save(
            f,
            f'07_backtest_{conf}',
            'consolidated_risk_backtesting.csv',
            'Sumy przekroczeń są opisowe; spółki nie są niezależnymi próbami.'
        )


    # ========================================================
    # 09. INDIVIDUAL EVENT STUDY
    # TEN COMPANY FIGURES
    # ========================================================

    for ticker in TICKERS:

        q = ar[
            ar.ticker == ticker
        ]

        p = q[
            q.benchmark == 'SP500'
        ].sort_values('relative_day')

        s = q[
            q.benchmark == 'SPY'
        ].sort_values('relative_day')

        check(
            len(p) == len(s) == 21,
            'Event sample'
        )

        f, a = fig(
            ticker + ' | Event Study',
            'Dzień reakcji: ' + p.event_trading_date.iloc[0],
            (1, 2),
            (13, 6.5)
        )

        a[0].bar(
            p.relative_day,
            p.abnormal_return,
            color=np.where(
                p.abnormal_return >= 0,
                GREEN,
                RED
            )
        )

        a[0].set_title(
            'AR – S&P 500'
        )

        for z, color in [
            (p, NAVY),
            (s, TEAL)
        ]:

            a[1].plot(
                z.relative_day,
                z.car_from_minus_10,
                color=color,
                label=z.benchmark.iloc[0]
            )

        a[1].set_title(
            'CAR od sesji −10'
        )

        a[1].legend()

        for ax in a:

            ax.axvspan(
                -1,
                1,
                color=GOLD,
                alpha=.13
            )

            ax.axvline(
                0,
                color=GRAY,
                ls='--'
            )

            ax.axhline(
                0,
                color=GRAY,
                lw=.7
            )

            ax.set_xlabel(
                'Sesja względem zdarzenia'
            )

            pct(ax)

        save(
            f,
            '08_event_' + ticker,
            'event_abnormal_returns.csv',
            'Zacienienie: [−1,+1]; CAR na wykresie zaczyna się w −10.'
        )


    # ========================================================
    # 10. AGGREGATE EVENT STUDY
    # THREE FIGURES
    # ========================================================

    q = aar[
        aar.benchmark == 'SP500'
    ].sort_values('relative_day')

    f, a = fig(
        'Event Study | AAR i CAAR',
        'S&P 500 • 10 spółek • 7 różnych dat',
        (1, 2),
        (13, 6.5)
    )

    a[0].bar(
        q.relative_day,
        q.aar,
        color=np.where(
            q.aar >= 0,
            GREEN,
            RED
        )
    )

    a[0].set_title('AAR')

    x = q.relative_day.to_numpy()

    y = q.caar_from_minus_10.to_numpy()

    se = q.caar_calendar_covariance_se.to_numpy()

    a[1].plot(
        x,
        y,
        color=NAVY
    )

    a[1].fill_between(
        x,
        y - 1.959963984540054 * se,
        y + 1.959963984540054 * se,
        color=TEAL,
        alpha=.19,
        label='95% CI punktowy'
    )

    a[1].set_title(
        'CAAR od −10'
    )

    a[1].legend()

    for ax in a:

        ax.axvline(
            0,
            color=GRAY,
            ls='--'
        )

        ax.axhline(
            0,
            color=GRAY,
            lw=.7
        )

        ax.set_xlabel('Sesja')

        pct(ax)

    save(
        f,
        '09_event_aggregate',
        'event_average_abnormal_returns.csv',
        'CI uwzględnia kowariancję kalendarzową przy założeniach modelu.'
    )


    # --------------------------------------------------------
    # PRIMARY CAR WINDOW
    # --------------------------------------------------------

    q = car[
        (car.benchmark == 'SP500')
        & (car.primary_window == 1)
    ].sort_values(
        'car',
        ascending=False
    )

    f, a = fig(
        'Event Study | indywidualny CAR',
        'S&P 500 • [−1,+1] • przedziały indywidualne 95%'
    )

    forest(
        a[0],
        q,
        'car',
        'car_ci_low',
        'car_ci_high',
        q.ticker,
        sign='significant_holm',
        percent=True
    )

    save(
        f,
        '09_event_car',
        'event_cumulative_abnormal_returns.csv',
        'Turkus: istotność po Holm; szary: brak odrzucenia; CI bez korekty Holm.'
    )


    # --------------------------------------------------------
    # AGGREGATE CAAR WINDOWS
    # --------------------------------------------------------

    q = caar.sort_values([
        'window_end',
        'benchmark'
    ])

    f, a = fig(
        'Event Study | zbiorcze okna CAAR',
        'Dwa benchmarki • 95% CI z kowariancją kalendarzową'
    )

    forest(
        a[0],
        q,
        'caar',
        'calendar_covariance_ci_low',
        'calendar_covariance_ci_high',
        q.window + ' | ' + q.benchmark,
        percent=True
    )

    save(
        f,
        '09_event_caar',
        'event_caar_window_results.csv',
        'Przedziały punktowe; dłuższe okna mogą obejmować inne informacje.'
    )


    # ========================================================
    # 11. ESG ANALYSIS
    # FOUR FIGURES
    # ========================================================

    primary = 'PRIMARY_ALL_ARITHMETIC'

    r = er[
        er.specification == primary
    ].iloc[0]

    c = ec[
        (ec.specification == primary)
        & (ec.method == 'SPEARMAN')
    ].iloc[0]


    # --------------------------------------------------------
    # ESG REGRESSION
    # --------------------------------------------------------

    f, a = fig(
        'ESG | ryzyko a średni zwrot',
        f'Spearman = {c.correlation:.3f} • '
        f'dokładne p = {c.reported_p_value:.4f} • n = 10'
    )

    x = np.linspace(
        esg.esg_risk_score.min(),
        esg.esg_risk_score.max(),
        100
    )

    a[0].plot(
        x,
        r.intercept + r.esg_risk_beta * x,
        color=NAVY,
        label='OLS'
    )

    a[0].scatter(
        esg.esg_risk_score,
        esg.mean_monthly_return,
        color=TEAL
    )

    for e in esg.itertuples():

        a[0].annotate(
            e.ticker,
            (
                e.esg_risk_score,
                e.mean_monthly_return
            ),
            xytext=(4, 4),
            textcoords='offset points',
            fontsize=8
        )

    a[0].set(
        xlabel='ESG Risk Score (mniej = lepiej)',
        ylabel='Średni miesięczny zwrot'
    )

    pct(a[0])

    a[0].legend()

    save(
        f,
        '10_esg_regression',
        'esg_company_results.csv; esg_regression_results.csv; esg_correlation_results.csv',
        'Retrospektywna migawka ESG; brak wniosku przyczynowego.'
    )


    # --------------------------------------------------------
    # ESG RANK COMPARISON
    # --------------------------------------------------------

    f, a = fig(
        'ESG | porównanie rankingów',
        '1 = najlepsza pozycja w każdej kategorii'
    )

    for e in esg.itertuples():

        a[0].plot(
            [0, 1],
            [
                e.esg_quality_rank,
                e.return_performance_rank
            ],
            color=TEAL,
            alpha=.65,
            marker='o'
        )

        a[0].text(
            -.04,
            e.esg_quality_rank,
            e.ticker,
            ha='right',
            va='center',
            fontsize=9
        )

        a[0].text(
            1.04,
            e.return_performance_rank,
            e.ticker,
            va='center',
            fontsize=9
        )

    a[0].set(
        xlim=(-.28, 1.28),
        ylim=(10.7, .3),
        xticks=[0, 1],
        xticklabels=[
            'Ranking ESG',
            'Ranking zwrotu'
        ],
        yticks=range(1, 11)
    )

    a[0].grid(
        axis='x',
        visible=False
    )

    save(
        f,
        '10_esg_ranks',
        'esg_company_results.csv',
        'Ranking średniej arytmetycznej miesięcznych stóp zwrotu.'
    )


    # --------------------------------------------------------
    # LEAVE-ONE-OUT
    # --------------------------------------------------------

    q = loo.sort_values('spearman')

    f, a = fig(
        'ESG | Leave-one-out',
        'Korelacja Spearmana po wyłączeniu pojedynczej spółki'
    )

    a[0].barh(
        q.excluded_ticker,
        q.spearman,
        color=TEAL
    )

    a[0].axvline(
        c.correlation,
        color=RED,
        ls='--',
        label='Pełna próba'
    )

    a[0].axvline(
        0,
        color=GRAY
    )

    a[0].legend()

    a[0].set_xlabel(
        'Spearman rho'
    )

    save(
        f,
        '10_esg_loo',
        'esg_leave_one_out.csv; esg_correlation_results.csv',
        'Etykieta oznacza wyłączoną spółkę; n = 9.'
    )


    # --------------------------------------------------------
    # COOK DISTANCE
    # --------------------------------------------------------

    q = inf[
        inf.specification == primary
    ].sort_values(
        'cooks_distance'
    )

    f, a = fig(
        'ESG | wpływ obserwacji',
        'Odległość Cooka • regresja podstawowa'
    )

    a[0].barh(
        q.ticker,
        q.cooks_distance,
        color=np.where(
            q.influential_cook_heuristic == 1,
            RED,
            TEAL
        )
    )

    a[0].axvline(
        q.cook_threshold.iloc[0],
        color=GRAY,
        ls='--',
        label='4/n'
    )

    a[0].legend()

    save(
        f,
        '10_esg_cook',
        'esg_influence_diagnostics.csv',
        'Próg heurystyczny; nie jest automatyczną regułą usuwania obserwacji.'
    )


    # ========================================================
    # 12. FINAL VISUALIZATION AUDIT
    # ========================================================

    check(
        len(SOURCES) == 18
        and len(MANIFEST) == 44
        and len({
            m['chart']
            for m in MANIFEST
        }) == 44,
        'Expected coverage'
    )

    report = dict(
        status='PASS',

        created_utc=datetime.now(
            timezone.utc
        ).isoformat(),

        analysis_cutoff='2026-10-31',

        parent_audit_sha256=sha(PARENT),

        source_sha256=SOURCES,

        charts=len(MANIFEST),

        graphic_files=2 * len(MANIFEST),

        dpi=300,

        error_count=0,

        matplotlib_version=matplotlib.__version__,

        manifest=MANIFEST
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
        f'\nECONOMETRIC VISUALIZATION SUMMARY\n'
        f'Verified source files: {len(SOURCES)}/18\n'
        f'Figures: {len(MANIFEST)}/44\n'
        'PNG: 44/44\n'
        'SVG: 44/44\n'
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
