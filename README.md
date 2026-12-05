# Financial Research & Data Science

**US Equity Research | Financial Statement Analysis | Econometrics | Risk Management**

Developed and authored by **Maciej Jakub Popowski** · University of Warsaw, Faculty of Management · 2026

> Individually developed research project, formally submitted as a group academic assignment at the University of Warsaw. Historical educational research, not investment advice.

## Executive overview

An integrated study of ten US-listed companies representing ten equity sectors, combining corporate financial statements, market performance, macroeconomic variables, asset pricing models, risk measurement, earnings announcement event studies and ESG analytics.

**Research period:** November 2021 – October 2026  
**Market-data cutoff:** 31 October 2026 · USD  
**ESG snapshot:** 29 November 2026 (retrospective analysis)

| Research scope | Reported coverage |
| --- | ---: |
| Companies / sectors | 10 / 10 |
| Daily stock-return observations | 2,500 |
| Monthly stock-return observations | 600 |
| Annual company reporting periods | 50 |
| Main regression models | 150 |
| Numerical checks | 31,429 |
| Streamlit dashboard modules | 14 |
| Research figures | 74 |

The figures above describe the original project's reported scope and audit results, not an independent rerun of the models in this repository.

## Selected research findings

| Finding | Historical result |
| --- | --- |
| Highest five-year cumulative equity return in the sample | ExxonMobil: 246.08% |
| Highest annualised Sharpe ratio in the sample | Caterpillar: 0.873 |
| Lowest annualised monthly-return volatility in the sample | Johnson & Johnson: 17.71% |
| Common-sample average adjusted R² | CAPM: 24.74%; FF3: 33.10%; FF5: 35.69% |
| Model selection | FF5 had the highest average adjusted R²; FF3 had the lowest average BIC |
| Earnings announcement event study | CAAR (−1,+1): −1.06%; p = 0.2671 |
| ESG analysis | No statistically significant relationship between better ESG ratings and higher returns |

The common-sample model comparison uses 57 monthly observations per company. Model fit is in-sample, not evidence of forecasting performance. Results are specific to the selected sample.

## Analytical coverage

| Workstream | Methods |
| --- | --- |
| Corporate financial analysis | Revenue, net income, assets, liabilities, operating cash flow, FCF, ROA, ROE and margin analysis |
| Market and sector research | Benchmark comparisons, sector ETFs, return and volatility analysis |
| Asset pricing | CAPM, Fama–French three- and five-factor models, macroeconomic APT specifications |
| Panel econometrics | Pooled OLS, fixed and random effects; specification tests including Hausman and Mundlak |
| Market risk | Historical, normal and EWMA VaR/ES; Kupiec and Christoffersen backtesting |
| Event study | AR, CAR, AAR, CAAR; multiple-testing adjustments and calendar covariance |
| ESG | Rank correlation, permutation testing, regression and sensitivity analysis |
| Quality assurance | Numerical consistency checks, SHA-256 file integrity and documented limitations |

**Research universe:** AAPL, AMZN, CAT, GOOGL, JNJ, JPM, NEE, NEM, WMT and XOM.

## Individual contribution

Maciej Jakub Popowski was responsible for the complete analytical and technical implementation, including:

- Development of the Python research pipeline and implementation of financial and econometric calculations.
- Data preparation, model estimation, numerical validation and visualisation.
- Development of the interactive Streamlit research dashboard (V2.1).
- Interpretation of results and preparation of the complete 52-page research report.

## Technical stack

Python · NumPy · pandas · SciPy · statsmodels · Matplotlib · Plotly · Streamlit

The research pipeline covers data acquisition, cleaning, validation, model estimation, consolidation, visualisation and reporting. The separate Streamlit V2.1 application displays precomputed research outputs and checks their integrity; it is not the full model-estimation pipeline.

## AI-Assisted Research & Development

Artificial intelligence tools were extensively used throughout the project to support Python code development, debugging, analytical workflows, data visualisation, technical documentation and research report preparation.

The project demonstrates the practical integration of AI-assisted development with financial analysis, econometric modelling, structured data validation and research methodology.

## Project resources

This repository is being prepared for portfolio publication.

- Research reports: [English edition (PDF)](reports/Financial_Research_Report_MaciejJakubPopowski_EN.pdf) · [Polish original (PDF)](reports/Financial_Research_Report_MaciejJakubPopowski_PL.pdf). Both editions contain 52 pages; public release remains subject to review.
- [Source code](scripts/): 34 Python scripts and [dependencies](requirements.txt). Full reproduction requires separately obtained inputs; security and rights review remains pending.
- Research figures and results: pending redistribution review.
- [Launch interactive Streamlit dashboard V2.1](https://financial-analytics-research.streamlit.app/): 14 analytical modules. Hosted separately; access depends on the application's sharing settings.
- Portfolio website: planned GitHub Pages presentation.

See [Data sources and publication policy](DATA_SOURCES.md) for source provenance and publication constraints.

## Methodological limitations

The sample is deliberately selected, with one company per sector, so company and sector effects cannot be fully separated. The S&P 500 price index differs from dividend-adjusted equity series; SPY is used in sensitivity analyses. Macroeconomic data may be revised. Some financial statement measures are not comparable or available. Panel inference relies on only ten company clusters. Event windows overlap, and ESG scores were collected after the return observation period. Statistical association does not establish causation.

## Attribution and use

The project was formally submitted as a group academic assignment. The analytical implementation, dashboard and report were completed individually by Maciej Jakub Popowski. This description reflects the author's account of his contribution. Publication remains subject to applicable academic requirements and third-party data rights.

No third-party data or code rights are granted by this repository. Historical results are for educational and research purposes only.
