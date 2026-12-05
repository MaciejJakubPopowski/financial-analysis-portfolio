# Research methodology and pipeline

This document describes the analytical workflow developed by Maciej Jakub Popowski for a formally group-submitted academic assignment. The portfolio is a publication edition, not a self-contained redistribution of the complete research dataset.

| Script numbers | Research stage |
| --- | --- |
| 01–10 | Source acquisition, SEC and ESG audits, sector fundamentals and corporate event preparation |
| 11–15 | Global data audit, financial data readiness, annual reports and verified statement extraction |
| 16–21 | Market returns, risk factors, macroeconomic variables, financial and sector data, panel and ESG preparation, final data audit |
| 22–29 | Descriptive statistics, CAPM, Fama–French, APT, VaR/ES, panel models, event study and ESG estimation |
| 30–31 | Consolidation of results and preparation of independent validation materials |
| 33–34 | Financial and econometric visualisation |
| 35 | Streamlit research dashboard V2.1 |

The original source archive contains 34 Python scripts. The numbering skips 32; no replacement script has been invented.

## Analytical interpretation

- Market performance and financial ratios are historical descriptions of the selected ten-company sample.
- Asset-pricing models are explanatory regressions, with common-sample comparisons used to distinguish model fit from differences in data coverage.
- Risk analysis combines VaR, Expected Shortfall and backtesting. VaR is not a maximum possible loss.
- Panel regression inference is limited by the small number of company clusters.
- Earnings announcement event studies evaluate abnormal returns over specified event windows; associations are not necessarily causal.
- ESG analysis is retrospective because ESG scores were collected after the return observation period.

## Reproduction and integrity

The source-only edition excludes raw datasets and precomputed research outputs pending review of publication rights. Consequently, the scripts cannot all run end-to-end from this edition alone. They require the original directory layout and appropriately authorised inputs. The pinned dependencies describe the original environment; installation and cross-platform compatibility have not been independently retested.

The separate dashboard checks SHA-256 integrity against the consolidated and visualisation audit manifests. Removing or altering its required inputs would invalidate those checks. The original dashboard repository is intentionally preserved.

See [DATA_SOURCES.md](DATA_SOURCES.md) for publication constraints.
