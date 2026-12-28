# German electricity demand forecast

[![tests](https://github.com/thanuz-26/power-demand-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/thanuz-26/power-demand-forecast/actions/workflows/tests.yml)

Forecasts Germany's electricity demand for every hour, 24 hours ahead.
On two years of unseen data (2025 and 2026), the model is wrong by **2.54%** on average.
Copying the same hour from last week is wrong by 5.19%.

![Forecast for the Ascension Day week 2026](images/forecast_week.png)

*A deliberately difficult week: Thursday is a public holiday and many people take Friday off.*

## Why it matters

Electricity supply and demand must match at every moment. Grid operators and energy traders plan a day ahead, so a better demand forecast means fewer expensive corrections.

## Results

| Period | Baseline (same hour last week) | Model |
|---|---|---|
| 2025 and 2026 | 2,744 MWh (5.19%) | **1,344 MWh (2.54%)** |
| 2025 | 2,615 MWh (4.99%) | 1,259 MWh (2.38%) |
| 2026 (to 20 December) | 2,877 MWh (5.39%) | 1,432 MWh (2.70%) |

The numbers are the mean absolute error and the mean absolute percentage error.

## Data

- **Demand:** hourly grid load from [SMARD](https://www.smard.de/en), 2015 to 2026, about 105,000 hours
- **Temperature:** hourly mean of six weather stations from the [DWD](https://opendata.dwd.de/climate_environment/CDC/) (Berlin, Hamburg, Munich, Frankfurt, Cologne, Stuttgart)
- **Holidays:** all 16 federal states, from the Python package `holidays`

## Method

1. **Features:** demand 24 and 168 hours earlier, temperature, hour, weekday, month and seven holiday features. All demand features are at least 24 hours old, so the model never sees future demand.
2. **Model:** LightGBM (gradient boosted trees).
3. **Validation:** four half-year folds in 2023 and 2024. Each model trains only on earlier data. All decisions were made on these folds.
4. **Final test:** trained up to 2024, tested on 2025 and 2026. No decision was based on these two years.

| Change | Average validation error |
|---|---|
| Baseline | 4.89% |
| First model | 2.56% |
| Holiday features added after studying the errors | 2.47% |
| Tuning | 2.44% |

Two ideas did not help and were left out: training only on recent years, and adding the average demand of the last week.

## What the model learned

![SHAP values](images/shap.png)

Past demand matters most, followed by weekday, hour and holidays. Cold hours push the forecast up. If the same day last week was a holiday, the model corrects its forecast upwards.

## Limitations

- The model uses the measured temperature. A real forecast would use a weather forecast, so its error would probably be somewhat higher.
- Public holidays and bridge days are still harder than normal days.
- Sunshine is not included, although rooftop solar lowers the demand seen by the grid.

## Run it

Needs Python 3.12. The commands are for Windows.

```
git clone https://github.com/thanuz-26/power-demand-forecast.git
cd power-demand-forecast
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/power_forecast/smard.py
python src/power_forecast/dwd.py
python src/power_forecast/features.py
python src/power_forecast/train.py
```

New data is added over time, so your numbers can differ slightly.

## Tests

```
python -m pytest
```

The tests check the features on small made-up data. They also run on GitHub after every push.

## Project structure

- `src/power_forecast/`: the pipeline (download, features, training)
- `notebooks/`: data exploration, experiments and SHAP analysis
- `images/`: pictures for this page
- `tests/`: automatic tests for the features

## Data sources

Demand: Bundesnetzagentur | SMARD.de, CC BY 4.0. Temperature: Deutscher Wetterdienst (DWD), CC BY 4.0, averaged and gaps filled.

## License

The code is available under the MIT License. The data belongs to the providers named above.
