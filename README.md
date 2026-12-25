# Where Children Face the Highest Risk: Forecasting Child Mortality by Country

A machine learning model that forecasts under-five mortality one year ahead for 200 countries and ranks the ten at highest risk.

🏆 **Excellence Award, Veritas AI Hackathon 2026** (AI + Health track)

**Team:** [Andrew Bulkin](https://github.com/andrewbulkin), [Kirill Mityanin](https://github.com/kirughalaz) · **Notebook:** [`Veritas-AI.ipynb`](Veritas-AI.ipynb)

![Forecast of under-five mortality for 2025](images/map.png)

## Key results

Mean absolute error (MAE) on the held-out test years 2019–2024, in deaths per 1,000 live births. Lower is better.

| | Baseline 1: same as last year | Baseline 2: 5-year trend | **Our model** |
|---|---:|---:|---:|
| All rows (1,200) | 1.67 | 1.36 | **0.96** |
| Calm years (1,168) | 0.70 | 0.20 | **0.12** |
| Actual top-10 countries found, yearly average | 9.83 | 9.83 | 9.83 |

**Main finding.** In an ordinary year the model predicts the level of child mortality more accurately than both baselines. It does not improve the list of highest-risk countries, and it does not predict the onset of crises.

## Forecast for 2025

| # | Country | Estimate 2024 | Forecast 2025 | In top 10 |
|---:|---|---:|---:|---|
| 1 | Nigeria | 115.6 | 114.0 | firmly |
| 2 | Niger | 110.7 | 107.8 | firmly |
| 3 | Somalia | 101.1 | 97.9 | firmly |
| 4 | South Sudan | 96.7 | 96.9 | firmly |
| 5 | Chad | 97.3 | 94.0 | firmly |
| 6 | Guinea | 92.1 | 89.3 | probably |
| 7 | DR Congo | 89.7 | 87.7 | probably |
| 8 | Sierra Leone | 90.5 | 87.4 | probably |
| 9 | Central African Republic | 89.7 | 86.5 | probably |
| 10 | Liberia | 86.4 | 85.0 | probably |

Contenders just outside the list: Benin, Burkina Faso, Mali.

The groups come from 1,000 simulated runs: 40 refits on random sets of countries × 25 draws of a 10% error in the mortality estimates. "Firmly" means at least 95% of runs, "probably" 50–95%, "contenders" 10–50%. The 10% error size is our assumption.

![How often each country lands in the 2025 top 10](images/top10_stability.png)

## Problem

Every year humanitarian organisations decide where to scale up child-health programmes, and there are not enough resources for every country. An analyst needs a list of the countries at highest risk next year and a sense of how far that list can be trusted.

**How to use the forecast**

1. Read the ranking in groups ("firmly", "probably", "contenders"), not by position.
2. Flag countries with an ongoing war or famine by hand. For them, treat last year's level as the lower bound of the risk.
3. Do not drop countries with gaps in the indicators.

## Data

One outcome and six indicators from [Our World in Data](https://ourworldindata.org), merged on country code and year.

| Variable | Original source | OWID chart |
|---|---|---|
| Under-five mortality (target) | UN IGME | `child-mortality-igme` |
| DTP3 vaccination coverage | WHO/UNICEF | `share-of-children-immunized-dtp3` |
| Access to basic drinking water | WHO/UNICEF JMP | `population-using-at-least-basic-drinking-water` |
| Access to basic sanitation | WHO/UNICEF JMP | `share-using-at-least-basic-sanitation` |
| GDP per capita | World Bank | `gdp-per-capita-worldbank` |
| Fertility | UN WPP | `children-per-woman-un` |
| Years of schooling for women | UNDP | `mean-years-of-schooling-female` |

Aggregates (world, regions, income groups) are removed. Indicator gaps are filled with the country's last known value, no older than five years; remaining gaps stay empty and get a "no data" feature.

## Method

- **Model:** gradient boosting (`HistGradientBoostingRegressor`, scikit-learn), which handles missing values natively.
- **Target:** the one-year change in log mortality. The forecast starts from last year's value and corrects it.
- **Features:** mortality history (level, recent changes, trend, surprises), the six indicators, and World Bank region. All come from year *t−1* or earlier.
- **Split by time:** 3,600 training rows (2001–2018) and 1,200 test rows (2019–2024), with no random split.
- **Tuning:** loss, tree depth and leaf size chosen on time-based validation inside the training years. Absolute error with depth 5 won.

## Does it predict real crises?

We tested 13 well-known crises from 2008–2023, refitting the model each time on earlier years only.

![Actual values and one-year-ahead forecasts in four crises](images/crises.png)

- **Onset: never predicted.** Mortality spiked in 11 of the 13 crises, and the model named none in advance. Over 2006–2024 it missed all 25 spikes, with no false alarms.
- **After a one-off disaster, the model does well.** In 5 of 5 cases its next-year forecast was closer to the actual value than baseline 1.
- **In a protracted crisis, it understates the risk.** Baseline 1 was closer in 7 of 8 cases. In South Sudan in 2015 the forecast was 89 and the actual value 241.

## Limitations

- **The indicators barely help at a one-year horizon.** Without all six, MAE is 1.03 instead of 0.96, and the same 0.12 in calm years. They change slowly and are already reflected in last year's mortality.
- **One country drives 63% of the total error.** Estimates for the Central African Republic jump several-fold for a reason unknown to us. Without it, MAE is 0.36 for the model, 0.93 for baseline 1 and 0.46 for baseline 2.
- **Accuracy depends on the source estimates**, which are modelled by the UN and revised retrospectively. With a 2% error in last year's value the advantage over baseline 2 almost disappears (1.60 against 1.66); at 5% it is gone.
- **Dropping incomplete rows would hide the countries that matter most.** Only 180 of 200 countries would keep a forecast, and Somalia and South Sudan would vanish from the top 10.

## Ideas

- Add operational data on conflicts and disasters (ACLED, UCDP, EM-DAT) to tell a protracted war from a one-off disaster.
- Move to a 3–5-year forecast, where the baseline is weaker and slow indicators should be more useful.

## How to run

```bash
pip install "scikit-learn>=1.4" numpy pandas plotly threadpoolctl jupyter
jupyter notebook Veritas-AI.ipynb
```

Run all cells from top to bottom. On the first run the notebook downloads the tables from Our World in Data into `data/` and reuses them afterwards. It also runs in Google Colab. Because the source data are updated, a fresh download may give slightly different numbers.

## Tools

[scikit-learn](https://scikit-learn.org), [pandas](https://pandas.pydata.org), [Plotly](https://plotly.com/python).

*This project is a prototype and does not constitute medical advice.*
