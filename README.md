# aqi-forecast

Forecasting tomorrow's PM2.5 for 11 Indian cities from government monitoring-station data and weather, with honest evaluation and a pipeline that updates itself every day.

> **Status: work in progress (Week 4 of 6: data collected, cleaned, explored and split by date, metrics written and tested, baselines measured, features built and tested, linear regression scored, CAMS forecast compared, weather rebuilt from ERA5, random forest scored, LightGBM scored, both tuned with time-series cross-validation, one model for all cities compared with one per city, a small neural network scored over 5 seeds, errors studied by city, season and AQI category, one final run on the 2026 test days, all data loaded into a SQLite database, a daily update, live forecasts for today and tomorrow, the weather forecast corrected to match the training weather).** This README describes what exists today and marks planned work as planned. Results will be added as they are measured.

## Why

PM2.5 is the pollutant behind most "Poor" to "Severe" AQI days in Indian cities. A one-day-ahead forecast helps people decide whether to exercise outdoors, send children to school or travel. The project asks a simple, measurable question: **can a model built from public station data beat "tomorrow will be like today" and the existing global forecast?**

**Answer so far: yes, on both counts.** On 2,663 city-days of 2026 that no model was trained or tuned on, LightGBM misses by 7.9 µg/m³ on average, against 8.7 for "tomorrow will be like today" (9% less) and 18.5 for the CAMS global forecast (57% less). It is still weak on Severe days. Details are in [Final test](#final-test).

## Data

| Source | What it gives | Used for |
| --- | --- | --- |
| [OpenAQ API v3](https://docs.openaq.org) | Readings from CPCB and state pollution control board reference monitors | The target: daily PM2.5 per station |
| [Open-Meteo](https://open-meteo.com) | Past weather from the ERA5 reanalysis, and weather forecasts | Features: daily temperature, humidity, rain, wind and sunshine per city |
| [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) | CAMS global air-quality forecast | A baseline to beat (done, see [CAMS forecast](#cams-forecast)) |

Only **reference monitors** (`monitor=true`) are used. Low-cost sensors drift and over-read in humid weather, so they are left out.

Weather is taken at each city centre, with days cut at midnight IST (timezone=Asia/Kolkata) so they line up with OpenAQ's daily averages. Past weather comes from ERA5 alone (`models=era5`), ECMWF's reanalysis: one fixed version of a weather model run back over every past year, so all years are worked out the same way. Open-Meteo's default mixes in a forecast model that changed in November 2024 and made the wind look weaker from then on (see [Linear regression](#linear-regression), finding 3). ERA5 arrives about 5 days late, which doesn't matter for training.

### Cities and stations

For each city, the 5 closest stations (within 25 km of the centre) that reported in the last 7 days were kept, with every PM2.5 sensor at those stations. The list is in [`data/stations.csv`](data/stations.csv).

| City | PM2.5 sensors | Sensors with data before 2025 |
| --- | ---: | ---: |
| Ahmedabad | 10 | 5 |
| Bathinda | 2 | 1 |
| Bengaluru | 6 | 3 |
| Chennai | 9 | 5 |
| Delhi | 9 | 5 |
| Hyderabad | 10 | 5 |
| Jodhpur | 6 | 1 |
| Kolkata | 10 | 5 |
| Lucknow | 9 | 4 |
| Mumbai | 7 | 3 |
| Patna | 10 | 5 |
| **Total** | **88** | **42** |

### Finding: a 27-month gap in the public data

Most CPCB stations on OpenAQ have **two** PM2.5 sensors:

- an **old** sensor with data from about 2018 until **October 2022**
- a **new** sensor with data from **19 February 2025** to today

There is **no CPCB data on OpenAQ from November 2022 to February 2025**. The stations appear to have been re-registered with new sensor ids in February 2025. The exceptions are the three US diplomatic monitors (AirNow): New Delhi (sensor 23534) and Mumbai (23320) report continuously from 2016, and Chennai (5077812) from October 2022.

How the project handles it:

- Both sensors are kept for each station, giving about 4 years of history before the gap and almost 2 years after it.
- The baselines and the lag features leave any value empty when its earlier days are missing or fall inside the gap, instead of filling them with guesses.
- The chronological split stays the same: train before July 2025, validate July to December 2025, test from January 2026.

### Cleaning

`src/clean.py` checks every sensor-day against six rules, in this order:

| Rule | Why | Days dropped |
| --- | --- | ---: |
| No value | OpenAQ returned no daily mean | 373 |
| Too few hours | Under 75% of the day was measured (see below) | 22,044 |
| Error code in the day | An hourly reading above 1,000 µg/m³, such as the 9,999.9 error code, is already mixed into the daily mean | 120 |
| Stuck sensor | Highest and lowest reading less than 0.01 apart | 187 |
| Too low to be real | Daily mean under 2 µg/m³ | 41 |
| Far above the other stations | Over 5 times the median of the city's other stations that day and over 100 µg/m³. Real events hit every station at once, so one station alone that high is a faulty sensor | 84 |

42,636 of 65,485 sensor-days remain. A city's value for a day is the **median** of its stations, so one faulty station cannot move it, and `n_stations` records how many reported. The result is 16,460 city-days, each joined with that day's weather.

**Hours stored twice.** Before 24 October 2024, OpenAQ's daily counts reach 48 readings a day, even for the US embassy monitors, which measure once an hour. Odd counts such as 47 are common, so only some hours were doubled, and a day's real number of hours cannot be recovered from the daily data. Days before that date need at least 36 readings, which guarantees 18 real hours (75%) even if every hour was doubled. Later days need 18. This keeps 16,460 city-days instead of 20,847 with a plain 18-reading rule. Whether the extra days would help the model is tested later.

## What the data shows
 
The plots come from [`explore.ipynb`](explore.ipynb), which reads `data/processed/city_days.csv`.
 
![PM2.5 in 11 cities, monthly median](figures/01_cities_over_time.png)
 
1. **The north is far dirtier.** Delhi's typical day is 67 µg/m³, above India's own 24-hour standard of 60 and 2.8 times Bengaluru's 24. The three dirtiest cities, Delhi, Lucknow and Patna, are all on the Indo-Gangetic Plain.
 
![Median PM2.5 by city and month](figures/02_monthly_pattern.png)
 
2. **The season matters more than anything else.** Almost every city is worst from November to January and cleanest in July and August, during the monsoon. Delhi's typical November day (184) is 6.5 times its typical August day (28). Cities in the south and west swing less: Ahmedabad 2.7 times, Bengaluru 2.9 times. The month will be a key feature, and errors will be reported by season.
 
![PM2.5 around Diwali compared with the week before](figures/03_diwali.png)
 
3. **Diwali doubles PM2.5 for a day or two.** Over 60 city-Diwalis, the worse of Diwali and the day after was a median 2.0 times the week before, and 82% rose by more than 20%. The peak is usually the day after (1.9 times, against 1.7 on Diwali itself), because the fireworks happen at night. The jump is biggest in Chennai (3.9 times) and smallest in Delhi (1.3 times), where crop-burning smoke has already raised the week before. Yesterday's PM2.5 can't warn a model about this, so the features include a Diwali flag (see [Features](#features)).
 
![PM2.5 against wind speed](figures/04_wind.png)
 
4. **Wind looks powerful, but most of that is the season.** Over all days, PM2.5 falls from 53 on calm days (under 5 km/h) to 17 on windy ones (over 20 km/h). But windy days are mostly monsoon days. Compared with a typical day in the same city and month, calm days are only 4% dirtier and the windiest days 12% cleaner. Rain does more: days with over 20 mm of rain are 20% cleaner than usual. Weather features need the month next to them, and their effect will be modest.
 
5. **A disagreement in Mumbai came from faulty CPCB sensors, not the US consulate monitor.** On days when both reported, they correlated at only 0.44. On the 9 worst days, old CPCB sensors read 300 to 600 µg/m³ while the consulate read normal values, for example 421 against 9 on 13 July 2022, in the middle of the monsoon. The sixth cleaning rule removes 84 such station-days across all cities, and Mumbai's correlation then rises to 0.76. So the 753 gap days when the consulate is Mumbai's only monitor are kept.

## Approach

1. **Clean (done):** join each station's old and new sensor, drop days with under 75% hourly coverage, remove impossible values, average to one value per city per day.
2. **Split by time, never randomly (done, see [the split](#train-validation-and-test-split)):** a random split would let the model see the future of the days it is tested on.
3. **Baselines first (done, see [Baselines](#baselines)):** tomorrow = today, the 7-day mean, same day last week, and the CAMS forecast (done, see [CAMS forecast](#cams-forecast)).
4. **Features (done, see [Features](#features)):** PM2.5 lags (1, 2, 3, 7 days), 3- and 7-day means, weather, wind direction as sine and cosine, month, weekday and a Diwali flag. A test checks that no feature uses the target day's value or any later day.
5. **Models:** linear regression (done, see [Linear regression](#linear-regression)), random forest (done, see [Random forest](#random-forest)), LightGBM (done, see [LightGBM](#lightgbm)) and an MLP (done, see [Neural network](#neural-network)). The trees are tuned with time-series cross-validation (done for the forest and LightGBM, see [Tuning](#tuning)). One model serves all 11 cities (see [One model or one per city](#one-model-or-one-per-city)). MLP results are reported as mean and spread over several seeds.
6. **Metrics (done, see [Metrics](#metrics)):** MAE, RMSE, and how often the CPCB AQI category is right.
7. **Ship:** a FastAPI service, a dashboard, a daily GitHub Actions job, weekly retraining that only replaces the model if the new one is better, and alerts when live error drifts.

## Train, validation and test split

[`src/split.py`](src/split.py) cuts the 16,460 city-days by date, at the same dates for all 11 cities:

| Part | Dates | City-days | Share | Used for |
| --- | --- | ---: | ---: | --- |
| Train | 23 Mar 2016 to 30 Jun 2025 | 11,112 | 67.5% | Fitting the models |
| Validation | 1 Jul to 31 Dec 2025 | 1,982 | 12.0% | Comparing models and choosing their settings |
| Test | 1 Jan to 8 Dec 2026 | 3,366 | 20.4% | One final score, measured once, at the end |

**Why by date and not at random.** The model will be used in the morning to forecast days that aren't over yet, knowing only the past, so the test has to work the same way. In the training data, PM2.5 on two days in a row correlates at 0.87. In a random split, most test days would have the day before and the day after in training, so the model would nearly know the answer and its score would look far better than it really is. It could also learn from 2026 and be tested on 2025, which no real forecast can do.

**Why one date for all cities.** Nearby cities move together (Delhi and Lucknow correlate at 0.72 on the same day), so a day in Lucknow's training data would give away the same day in Delhi's test data.

**Why these dates.**

- Validation and test both come after the 2022 to 2025 gap, so they are measured on the new CPCB sensors, the ones the live forecast will use. Training still has February to June 2025 from those sensors.
- Validation covers the monsoon, Diwali (20 October 2025) and the start of winter. Test covers almost a full year.
- Every city has at least 167 days in validation and 260 in test.

**The test set stays locked.** `split()` returns only train and validation. The test days come from a separate function, `test_part()`. Only [`src/final.py`](src/final.py) scores them, once (see [Final test](#final-test)). Checking test scores while choosing a model would quietly turn the test set into a second validation set.

## Metrics

[`src/metrics.py`](src/metrics.py) scores every forecast the same way, from the baselines to the final model:

| Metric | What it says | Why it's here |
| --- | --- | --- |
| MAE | The average miss, in µg/m³ | Easy to read: "off by 15 on a typical day" |
| RMSE | Like MAE, but each miss is squared before averaging | Punishes big misses, such as a missed Diwali or smog day |
| Category accuracy | How often the forecast falls in the same CPCB AQI category as the real value | It is what a person reading the forecast acts on |

Reporting both MAE and RMSE shows whether the errors are steady or come as a few large misses. Two forecasts that both miss by 5 on average can have an RMSE of 5 (off by 5 every day) or 10 (perfect on three days, off by 20 on the fourth). One of the tests checks exactly this.

**AQI categories.** CPCB's National AQI bands for 24-hour PM2.5, with how the city-days fall into them:

| Category | PM2.5 (µg/m³) | Train days | Validation days |
| --- | ---: | ---: | ---: |
| Good | 0 to 30 | 31.7% | 49.4% |
| Satisfactory | 31 to 60 | 32.5% | 26.9% |
| Moderate | 61 to 90 | 17.9% | 15.5% |
| Poor | 91 to 120 | 8.3% | 4.2% |
| Very Poor | 121 to 250 | 8.3% | 3.5% |
| Severe | above 250 | 1.3% | 0.4% |

CPCB's table uses whole numbers, but daily means are decimals, so each band includes its upper limit: 30.0 is Good and 30.5 is Satisfactory.

Half of the validation days are Good, because validation includes the monsoon. A forecast that always said "Good" would be right about half the time, so category accuracy is only ever reported next to the baselines. As a floor, always forecasting the training median (44.7) scores an MAE of 26.6, an RMSE of 37.6 and 26.9% category accuracy on validation.

**Tests.** [`tests/test_metrics.py`](tests/test_metrics.py) checks each metric on small examples worked out by hand, every category edge (30, 30.5, 60, 61 and so on), and that bad input (different lengths, a single number, missing values) raises an error instead of returning a wrong score.

## Baselines

Before any model, [`src/baselines.py`](src/baselines.py) measures four simple forecasts on the validation days. Every model has to beat the best of them.

| Baseline | Tomorrow's forecast | MAE | RMSE | Category accuracy |
| --- | --- | ---: | ---: | ---: |
| Persistence | Today's value | **9.3** | **18.0** | **74.9%** |
| 7-day mean | The mean of the last 7 days | 11.1 | 19.6 | 69.2% |
| Same day last week | The value 7 days earlier | 15.3 | 27.1 | 61.3% |
| Training median | Always 44.7 | 26.8 | 38.1 | 27.0% |

All four are scored on the same 1,887 of the 1,982 validation days, the days where every one of them has a forecast. Scores for each city are in [`results/baselines_val.csv`](results/baselines_val.csv).

1. **Persistence is the one to beat.** It wins in 10 of the 11 cities, because PM2.5 changes slowly from one day to the next. The exception is Bathinda (7-day mean 14.6 against 15.0), which has a single station, so one bad reading moves the whole city.
2. **Errors are more than twice as large in winter.** Persistence misses by about 5 to 7 µg/m³ on a typical July to September day and by about 13 from October to December, when pollution is higher and changes faster. Delhi is the hardest city (MAE 18.6), Bengaluru the easiest (5.7).
3. **Persistence is always one day late.** Its biggest misses come in pairs: it misses a spike on the day it happens, then forecasts the spike again the day after it has gone. Lucknow read 100 on Diwali (20 October 2025), 242 the day after and 72 the day after that, giving two misses of 142 and 170. Misses like these are why RMSE (18.0) is almost twice MAE (9.3), and they are where weather and festival dates should help a model most.

**No peeking at the day being forecast.** Each forecast uses only the days before it. Missing days are kept as gaps rather than skipped over, so "yesterday" always means the calendar day before. When the earlier days are missing, or fall in the 2022 to 2025 gap, there is no forecast for that day. [`tests/test_baselines.py`](tests/test_baselines.py) checks this on small examples worked out by hand: a missing day leaves a gap, the weekly baselines use the right days, two cities never mix, and changing a day's real value never changes its own forecast.

## Features

[`src/features.py`](src/features.py) turns each city-day into the 17 numbers a model will get. Each row is the day being forecast, and the forecast is made that morning, when the day before is the newest complete day.

| Group | Features | Why |
| --- | --- | --- |
| Recent PM2.5 | `lag_1`, `lag_2`, `lag_3`, `lag_7`: the value 1, 2, 3 and 7 days before | Yesterday is the best single clue. Older days show the trend, and 7 days back can catch a weekly cycle |
| Smoothed PM2.5 | `mean_3d`, `mean_7d`: the mean of the 3 and 7 days before | Less thrown off by one odd day |
| Weather | Mean temperature, humidity, rain, mean and highest wind speed, sunshine | Wind and rain clear the air, and cold, still days trap it |
| Wind direction | `wind_sin`, `wind_cos` | Wind from 350° and from 10° is almost the same wind, but as plain numbers they are 340 apart. Sine and cosine put the directions on a circle, so they come out close |
| Calendar | `month` (1 to 12), `weekday` (0 = Monday), `diwali` (1 on Diwali and the day after) | The season is the biggest pattern in the data, and Diwali doubles PM2.5 for a day or two |

**Weather is for the day being forecast.** The live forecast uses a weather forecast for that day. Training uses the weather that actually happened, which is like having a perfect weather forecast, so the scores here assume better weather than a live forecast gets. [Weather mismatch](#weather-mismatch) measures what that costs. `n_stations` is left out on purpose: how many stations report on the day being forecast isn't known that morning.

1. **Yesterday is the strongest clue.** On the training days, `lag_1` correlates with the day's PM2.5 at 0.87, `mean_3d` at 0.85 and `lag_7` at 0.69. Temperature (-0.44) and the highest wind speed (-0.31) are the strongest weather links: cold, still days are dirtier.
2. **Correlation misses the season.** `month` correlates at only 0.06, even though the season is the biggest pattern in the data (finding 2 above). Correlation only measures straight-line links. PM2.5 falls from January to August and rises again by November, so a straight line through it is almost flat. A tree model can still split on it, for example "November to January".
3. **One missing day leaves gaps in later rows too.** A missing day takes `lag_1` away from the next day, `lag_2` from the day after, and so on up to `lag_7`. Only 6,502 of the 11,112 training days (59%) have every feature, against 1,812 of 1,982 validation days (91%), because the old sensors before 2022 have more scattered missing days. Gaps stay empty rather than being filled with guesses. Each model will either use only complete rows or handle the gaps itself, and the looser cleaning rule, which keeps more days, is worth testing.
4. **The Diwali flag is the only warning of the jump.** In Lucknow on 21 October 2025, the day after Diwali, PM2.5 was 242 while `lag_1` was 100 and `mean_7d` 77. Every PM2.5 feature pointed low. Only `diwali = 1` said the day was unusual.

**No feature sees the day it forecasts, or any day after it.** [`tests/test_features.py`](tests/test_features.py) builds the features for 20 made-up days. Then, for each day, it changes that day's PM2.5 and every later day's to 999 and checks that the day's own features stay exactly the same. If any feature used the target day or the future (for example a rolling mean without the one-day shift, or a centred window), its value would change and the test would fail. Three more tests check the lags and means on numbers worked out by hand, that wind from 350° and from 10° comes out close together, and that the Diwali flag is set on Diwali and the day after only.

## Linear regression

[`src/linear.py`](src/linear.py) fits the first real model. Linear regression forecasts with one formula: a starting value plus a weight times each feature. It picks the weights that make the squared misses on the training days as small as possible. Each feature is first scaled to a mean of 0 and a standard deviation of 1, using the training days only, so that all the weights are in the same units and can be compared.

Linear regression can't use a day with a missing feature, so it trains on the 6,502 complete training days and is scored on the 1,812 complete validation days (of 1,982). Persistence and the 7-day mean are scored again on exactly those days, so every row below is measured on the same days. Two versions are compared: all 17 features, and the 9 that are left without the weather.

| Forecast | MAE | RMSE | Category accuracy | Average error |
| --- | ---: | ---: | ---: | ---: |
| Persistence (today's value) | 9.3 | 18.2 | 74.9% | -0.4 |
| 7-day mean | 11.0 | 19.6 | 69.5% | -1.5 |
| Linear, all 17 features | 10.0 | 16.9 | 72.6% | +3.0 |
| Linear, without weather (9 features) | **9.2** | **16.6** | **75.1%** | +1.5 |

The average error is the forecast minus the real value, averaged over the days, so above 0 means the forecasts run high. Persistence's RMSE is 18.2 here against 18.0 in the Baselines table because these are 75 fewer days. Scores for each city are in [`results/linear_val.csv`](results/linear_val.csv).

1. **Without weather, linear regression beats persistence, but only just.** The clear gain is RMSE (16.6 against 18.2). MAE is 9.2 against 9.3, and category accuracy is a tie. It wins in 6 of the 11 cities, most in Delhi (17.3 against 18.6) and Patna (8.0 against 9.1), and loses in the other 5, most in Bengaluru (6.7 against 5.7). One formula has to fit all 11 cities. One model per city is tested in Week 3.
2. **The full model is better on RMSE but worse on MAE.** Linear regression is trained to make squared misses small, and RMSE is the score built on squared misses, so RMSE is what it improves (16.9 against 18.2). But its forecasts also run 3.0 µg/m³ high on average, which costs it on the many ordinary days, and MAE counts every day equally (10.0 against 9.3). Its lowest forecast is -3.2: a straight line doesn't know that PM2.5 can't go below zero.
3. **Weather made it worse, and wind was one reason.** With Open-Meteo's default weather, the full model scored an MAE of 10.4 and ran 4.7 µg/m³ high. It had learned that calm days are dirtier: 0.67 µg/m³ more for each km/h less wind. But in that data all 11 cities are calmer in 2025 than their average over earlier years. Delhi's mean wind speed was between 8.9 and 10.0 km/h every year from 2016 to 2024, then 6.6 in 2025. So on the validation days the model expects dirtier air than there is. The drop is in the data, not in the weather. It starts in November 2024, in all 11 cities at once. Open-Meteo's default blends ECMWF's IFS model (from 2017) with the ERA5 reanalysis, and ECMWF changed how IFS computes the wind at 10 m on 12 November 2024. ERA5 alone, one fixed model for every year, gives Delhi between 8.6 and 9.1 km/h every year from 2017 to 2025, and 8.9 in 2025 ([`src/check_wind.py`](src/check_wind.py)). So the weather is now downloaded from ERA5 alone, and the table above uses it. The weight on mean wind falls to almost nothing (0.01 per km/h), the MAE improves from 10.4 to 10.0, and the average error from +4.7 to +3.0. The model without weather is still better.
4. **How to read the weights.** Scaled, `lag_1` has by far the largest weight: 34 µg/m³ for each standard deviation it rises. The Diwali flag looks small when scaled (2.2), but unscaled it adds 29 µg/m³ on Diwali and the day after. It is 1 on so few days that one standard deviation is a tiny step. A scaled weight shows how much a feature moves the forecast on ordinary days, not how big its effect is when it happens. `lag_2` gets a negative weight (-7.9) because it moves together with `lag_1` and `mean_3d`. The weights of features that overlap like this can't be read one at a time.

**Tests.** [`tests/test_linear.py`](tests/test_linear.py) checks that the model learns an exact rule from made-up days (PM2.5 = 0.8 × `lag_1` + 2 × `month` + 5) and that undoing the scaling gives back the weights 0.8 and 2. A second test checks that every feature a model uses is one of the 17 that the leak test in `test_features.py` covers, so a model can't be handed the day's own PM2.5 by mistake.

## CAMS forecast

The Copernicus Atmosphere Monitoring Service (CAMS) runs a global air-quality model twice a day and forecasts PM2.5 on a grid of about 45 km. [Open-Meteo](https://open-meteo.com/en/docs/air-quality-api) serves it for free and keeps the past values. [`src/download_cams.py`](src/download_cams.py) downloads the hourly values at each city centre. The first hour with a value is 05:00 IST on 4 August 2022, so every validation day is covered. [`src/cams.py`](src/cams.py) averages each day's 24 hours (in IST, like the station data) and scores CAMS on the same 1,812 validation days as the linear models.

A second version, "CAMS × city factor", multiplies CAMS by one number per city: the city's mean PM2.5 divided by the mean of CAMS, on the 3,648 training days that have both. It tests whether CAMS is only steadily too high or too low in each city.

| Forecast | MAE | RMSE | Category accuracy | Average error |
| --- | ---: | ---: | ---: | ---: |
| Persistence (today's value) | 9.3 | 18.2 | 74.9% | -0.4 |
| Linear, without weather (9 features) | **9.2** | **16.6** | **75.1%** | +1.5 |
| CAMS | 19.1 | 30.3 | 56.8% | -0.3 |
| CAMS × city factor | 18.9 | 30.3 | 54.4% | +7.0 |

Scores for each city are in [`results/cams_val.csv`](results/cams_val.csv).

1. **CAMS misses by about twice as much as persistence.** That holds in both halves of the validation period: an MAE of 12.1 against 5.6 from July to September, and 26.7 against 13.3 from October to December. It comes close only in Bengaluru (5.9 against 5.7). Linear regression without weather already has half the MAE of CAMS (9.2 against 19.1).
2. **An average error near zero hides large errors in each city.** CAMS reads too high in the north and east (Bathinda +30 µg/m³ on average, Patna +22, Lucknow +13, Kolkata +10) and too low in the west and south (Ahmedabad, Hyderabad, Chennai and Jodhpur, about -12 each). Over all cities these cancel out.
3. **One factor per city doesn't fix it.** It helps where CAMS is steadily off: Kolkata drops from 13.7 to 9.3, Chennai from 12.6 to 8.2, and Bengaluru from 5.9 to 5.3, below persistence. But it makes Ahmedabad worse (14.8 to 22.0). Most of Ahmedabad's training days with CAMS are from February to June (121 of 149), and the factor learned there (1.97) doesn't hold from July to December. The error of CAMS changes with the season, not only with the city.
4. **CAMS doesn't see local events.** On Diwali 2025 Chennai read 118 and CAMS forecast 6. The day after, Lucknow read 242 and CAMS forecast 89. Its day-to-day changes follow the real ones only weakly (correlation 0.34). A 45 km grid square can't see one city's firecrackers.
5. **If anything, the comparison favours CAMS.** Open-Meteo's docs don't say which CAMS run fills each past hour. If it works like Open-Meteo's other archives, which join up the first hours of each new run, each day's value comes from a run made less than a day earlier, and for the later hours of the day after ours, which is made that morning. That would be a head start for CAMS, so a true day-ahead CAMS forecast could only do worse.

**Tests.** [`tests/test_cams.py`](tests/test_cams.py) checks that a day counts only when all 24 of its hours have a value, and that the city factor is the ratio of the two means.

## Random forest

[`src/forest.py`](src/forest.py) fits a random forest: 300 decision trees whose forecasts are averaged. Each tree learns from a random resample of the training days, and at each split it may look at only a random third of the features, so the trees come out different and their mistakes partly cancel. Every final box of a tree holds at least 5 training days. These are the usual starting values for a regression forest. [Tuning](#tuning) checks them on earlier years: 300 trees is enough, and other leaf sizes and feature shares do no better on validation. A tree asks questions like "is `lag_1` above 85?", so it can learn jumps and seasonal patterns that one straight line can't, and it needs no scaling. Both versions are scored on the same 1,812 validation days as the linear models, with the ERA5 weather.

| Forecast | MAE | RMSE | Category accuracy | Average error |
| --- | ---: | ---: | ---: | ---: |
| Persistence (today's value) | 9.3 | 18.2 | 74.9% | -0.4 |
| Linear, all 17 features | 10.0 | 16.9 | 72.6% | +3.0 |
| Linear, without weather (9 features) | 9.2 | 16.6 | 75.1% | +1.5 |
| Random forest, all 17 features | **9.1** | **16.5** | **75.3%** | +1.7 |
| Random forest, without weather (9 features) | 9.4 | 17.3 | 75.1% | +0.9 |

Scores for each city are in [`results/forest_val.csv`](results/forest_val.csv).

1. **The forest ties the best linear model. It doesn't beat it.** Its MAE is 9.15 against 9.17, and its RMSE 16.5 against 16.6. Refitting it with `random_state` set to 1, 2 or 3 moves its MAE by up to 0.02, as much as the gap itself, so the gap is luck, not a win. Both are only a little better than persistence. By city, the forest gains most in Bathinda (14.3 against 15.9 for persistence) and loses most in Delhi (17.9 against 16.7 for linear regression with weather).
2. **Weather helps the forest, unlike the linear model.** The forest scores 9.4 without weather and 9.1 with it. Linear regression goes the other way: 9.2 without and 10.0 with. A straight line gives each feature one weight for every day. A tree can let a feature count only in some situations, for example heavy rain only when PM2.5 is already high.

![What the random forest relies on](figures/05_forest_importance.png)

3. **It relies on recent PM2.5, and on the weather as a group.** Shuffling one feature's values across the validation days and measuring how much the MAE rises shows what the forest needs: `lag_1` (+9.0 µg/m³), `mean_3d` (+2.8) and `mean_7d` (+1.0). Each weather feature on its own adds under 0.05, and shuffling temperature even makes the forest slightly better (-0.10). Yet shuffling all 8 weather features together adds 1.2. They overlap: humidity, rain, sunshine and temperature all follow the monsoon, so when one is scrambled the others still carry most of the same information. Shuffling one feature at a time underrates a group of related features, so a feature can't be dropped just because its own score is near zero.
4. **It ignores the Diwali flag.** Its built-in importance is 0.000. Only 38 of the 6,502 training days are flagged. Once the trees have split the days by their PM2.5, each box probably holds too few flagged days for a leaf of 5, so the trees never split them off. Linear regression adds 29 µg/m³ on those days. Smaller leaves don't fix it: in [Tuning](#tuning), leaves of 1 or 2 days score worse on earlier years than leaves of 5.

**Tests.** [`tests/test_forest.py`](tests/test_forest.py) checks that the forest learns a sudden jump (PM2.5 of 20 when `lag_1` is below 50, and 80 above it) that a straight line can't, and that training twice on the same days gives the same forecasts, so every score here can be reproduced.

## LightGBM

[`src/boosting.py`](src/boosting.py) fits LightGBM, a boosted tree model. A random forest grows its trees separately and averages them. Boosting grows them one after another: each new tree learns the error that the trees before it still make, and a tenth of its answer is added on (the learning rate). The forecast is the sum of 100 trees, with LightGBM's default settings (31 leaves per tree, at least 20 days per leaf). [Tuning](#tuning) tries 144 other settings. The three versions below change one thing at a time, and all are scored on the same 1,812 validation days as the models above.

| Forecast | Trained on | Loss | MAE | RMSE | Category accuracy | Average error |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Persistence (today's value) | | | 9.3 | 18.2 | 74.9% | -0.4 |
| Linear, without weather (9 features) | 6,502 complete days | squared | 9.2 | 16.6 | 75.1% | +1.5 |
| Random forest, all 17 features | 6,502 complete days | squared | 9.1 | 16.5 | **75.3%** | +1.7 |
| LightGBM | 6,502 complete days | squared | 9.4 | 17.4 | 74.4% | +1.8 |
| LightGBM | all 11,112 days | squared | 9.3 | 17.1 | 74.3% | +2.1 |
| LightGBM | all 11,112 days | absolute | **8.7** | **15.4** | 75.1% | +1.1 |

Scores for each city are in [`results/boosting_val.csv`](results/boosting_val.csv).

1. **With its default settings, LightGBM is the weakest tree model here.** Its MAE is 9.42, against 9.15 for the forest and 9.31 for persistence.
2. **It can learn from days with gaps, and that helps a little.** 4,610 training days have a gap in their PM2.5 history (one of the days before them is missing, most often from the old sensors' scattered gaps), so the other models leave them out. LightGBM accepts blank values: at each split it learns which side a blank should go. Training on all 11,112 days lowers its MAE from 9.42 to 9.32. Validation still uses only the 1,812 complete days, so every row is scored on the same days.
3. **Training on absolute error is the big gain. It makes LightGBM the first model clearly ahead of persistence.** With squared error, the default, a model aims at the average of similar past days. With absolute error it aims at their median. We score with MAE, and the median is the single guess with the lowest MAE. PM2.5 has a long tail of very bad days that pulls the average above the median, so a model that aims at the average runs high on ordinary days. With absolute error the average error falls from +2.1 to +1.1, and the MAE from 9.32 to 8.73: 0.58 µg/m³ (6%) better than persistence, far more than the 0.02 that a random seed moved the forest. RMSE improves too, 15.4 against 18.2. It wins in 8 of the 11 cities, most in Delhi (16.3 against 18.6) and Bathinda (13.7 against 15.9), and loses in Hyderabad (6.8 against 5.9), Jodhpur (7.2 against 7.0) and, by 0.03, Kolkata. The loss was chosen to match the metric, not picked from a list by its validation score. Cross-validation on earlier years agrees: absolute error wins in all three blocks (see [Tuning](#tuning)).
4. **More trees keep fitting the training days, but not new days.** The script fits 500 trees with absolute error and scores the forecast made by the first 30, 50, 100, 200 and all 500:

   | Trees | 30 | 50 | 100 | 200 | 500 |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | MAE on training days | 13.64 | 12.69 | 11.86 | 10.58 | 9.32 |
   | MAE on validation days | 8.70 | 8.68 | 8.73 | 8.76 | 8.86 |

   Every extra tree lowers the training MAE, but from about 50 trees the validation MAE creeps up: the later trees learn quirks of the training days that don't repeat. Adding trees to a random forest doesn't do this, because its trees are averaged, not added up. So for LightGBM the number of trees has to be chosen, which [Tuning](#tuning) does on the training years only. (Training MAE is higher than validation MAE at every point only because the training years hold more smoggy winters: average PM2.5 60 against 44.) These numbers come from a Mac. On Linux the first 100 trees give exactly the same forecasts, but past that the numbers differ a little (500 trees: 9.25 and 8.83), because tiny rounding differences between computers make later trees pick slightly different splits.

**Tests.** [`tests/test_boosting.py`](tests/test_boosting.py) checks that LightGBM still learns the 20-to-80 jump when every 10th day has no `lag_1`, and still gives a forecast for a day with no `lag_1`. It also checks that, on 80 days of 10 and 20 days of 100, squared error forecasts their mean (28) and absolute error their median (10).

## Tuning

[`src/tune.py`](src/tune.py) chooses the settings of the random forest and LightGBM without looking at the validation days. It uses **time-series cross-validation** on the training years: three blocks, each forecast by models trained only on the days before it. A setting's score is its MAE averaged over the three blocks.

| Block | Trains on | Forecasts | Complete days forecast | Persistence MAE |
| --- | --- | --- | ---: | ---: |
| 1 | Mar 2016 to Jun 2021 (5,242 days) | Jul 2021 to Jun 2022 | 1,132 | 14.85 |
| 2 | Mar 2016 to Jun 2022 (7,176 days) | Jul 2022 to Jun 2024 | 1,485 | 13.72 |
| 3 | Mar 2016 to Jun 2024 (9,129 days) | Jul 2024 to Jun 2025 | 1,641 | 11.83 |

Each block covers about 2,000 days, like validation. The middle one is two years long because during the 2022 to 2025 gap only the US diplomatic monitors in Delhi, Mumbai and Chennai report. The blocks are cut at calendar dates, not by row count as scikit-learn's `TimeSeriesSplit` does, so all 11 cities' values for one date always fall on the same side, for the same reason the main split uses one date for all cities. Only complete days are scored, as on validation, so both models are scored on the same days. The training-day counts are for LightGBM, which learns from days with gaps; the forest uses the complete ones. Every setting tried is one line in [`results/runs.csv`](results/runs.csv), with its MAE on each block and their mean.

1. **300 trees is enough for the forest.** With Day 13's other settings:

   | Trees | 50 | 100 | 200 | 300 | 500 |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | Cross-validated MAE | 12.74 | 12.69 | 12.63 | 12.62 | 12.61 |

   From 300 to 500 trees the MAE moves by 0.01, less than a different random seed moves the forest (0.02). Adding trees to a forest never makes it worse, only slower, so 300 stays.

2. **The forest's other settings gain little.** Cross-validated MAE with 300 trees:

   | At least this many days per leaf | A third of the features per split | Half | All 17 |
   | ---: | ---: | ---: | ---: |
   | 1 | 12.802 | 12.768 | 12.863 |
   | 2 | 12.705 | 12.685 | 12.732 |
   | 5 (Day 13) | 12.620 | 12.524 | 12.565 |
   | 10 | 12.645 | **12.520** | 12.530 |
   | 20 | 12.836 | 12.595 | 12.558 |

   Half the features (8 of 17) instead of a third (5) gains about 0.1. Leaves of 5 or 10 days are best. Leaves of 1 or 2 days are worse, so smaller leaves won't make the forest use the Diwali flag. The lowest is 10 days per leaf with half the features (12.520), a hair ahead of 5 days (12.524).

3. **Absolute error beats squared error on earlier years too.** With LightGBM's default settings, absolute error wins in all three blocks: 13.57, 12.47 and 10.67 against 14.37, 13.38 and 11.08 (12.24 against 12.94 on average). Day 14 chose it to match the metric, and the earlier years agree.

4. **LightGBM's settings matter far less than its loss.** The grid tries 7, 15, 31 or 63 leaves per tree, a learning rate of 0.03 or 0.1, at least 20, 50 or 100 days per leaf, and 50 to 800 trees: 144 settings, all with absolute error and trained on every day. The best is 300 trees of 31 leaves at a learning rate of 0.03, with at least 20 days per leaf (12.10). The 10 best are within 0.04 of each other and all use the smaller learning rate, which takes smaller steps and needs more trees. The default settings score 12.24, 57th of 144. Tuning gains 0.13, against 0.71 for the switch to absolute error.

5. **Both models beat persistence in every block.** Persistence averages 13.47 over the three blocks, the tuned forest 12.52 and the tuned LightGBM 12.10, 10% better than persistence.

6. **On validation, tuning is a tie.** The chosen settings were refitted on all the training days and scored once on the same 1,812 validation days as the models above:

   | Forecast | Settings | Cross-validated MAE | MAE | RMSE | Category accuracy |
   | --- | --- | ---: | ---: | ---: | ---: |
   | Persistence (today's value) | | 13.47 | 9.31 | 18.2 | 74.9% |
   | Random forest | Day 13: 5 days per leaf, a third of the features | 12.62 | 9.15 | 16.5 | 75.3% |
   | Random forest | tuned: 10 days per leaf, half the features | 12.52 | 9.15 | 16.7 | **75.6%** |
   | LightGBM, absolute error | Day 14: 100 trees, learning rate 0.1 | 12.24 | **8.73** | **15.4** | 75.1% |
   | LightGBM, absolute error | tuned: 300 trees, learning rate 0.03 | **12.10** | 8.77 | 15.7 | 75.1% |

   Scores for each city are in [`results/tuned_val.csv`](results/tuned_val.csv).

   Tuning moved the validation MAE by 0.004 for the forest and 0.03 the wrong way for LightGBM. Both are within the noise. On a Linux machine the same code moves single settings by up to 0.1 in cross-validation, only from tiny rounding differences, and picks 500 trees instead of 300, so the best few settings are really a tie. The tuned settings are kept for the rest of the project anyway, because they were chosen on days the validation set never saw. Switching back because validation likes the defaults by 0.03 would quietly make validation a second tuning set, and its score would stop being an honest check. The big gains came from choices about the problem, the loss that matches the metric and keeping days with gaps, not from turning the knobs.

**Tests.** [`tests/test_tune.py`](tests/test_tune.py) checks on made-up days that each block is forecast only from the days before it, that training keeps days with gaps while a block scores only complete days, and that every run adds exactly one line to the log, with the column names only once.

## One model or one per city

So far one LightGBM learns from all 11 cities together and is never told which city a day belongs to. [`src/cities.py`](src/cities.py) compares it with two other versions: the same model with the city added as an 18th feature, and 11 separate models that each learn only from their own city's days. All use absolute error. The two shared models use the settings chosen in [Tuning](#tuning). The per-city models have far fewer days (568 to 1,969 each), so they get their own search over 18 settings, on the same three blocks.

| Forecast | Block 1 | Block 2 | Block 3 | Cross-validated MAE | Validation MAE | RMSE | Category accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence (today's value) | 14.85 | 13.72 | 11.83 | 13.47 | 9.31 | 18.2 | 74.9% |
| **One model, without the city (kept)** | 13.24 | 12.50 | **10.57** | 12.10 | **8.77** | **15.7** | 75.1% |
| One model, city as a feature | **13.17** | **12.36** | 10.60 | **12.04** | 8.93 | 15.8 | 73.9% |
| One model per city | 14.13 | 12.87 | 11.23 | 12.74 | 9.12 | 16.2 | **75.4%** |

Scores for each city are in [`results/cities_val.csv`](results/cities_val.csv), and every setting tried is in [`results/runs.csv`](results/runs.csv).

1. **One model per city loses.** Even with its own best settings (200 trees of 7 leaves, at least 10 days per leaf), its MAE is 0.64 worse in cross-validation, and it loses in all three blocks. On validation it loses too, 9.12 against 8.77, and wins in only 4 of the 11 cities. It does beat persistence, but a single city has too few days to learn from.
2. **Telling the shared model the city is a tie, so the simpler model stays.** The city lowers the cross-validated MAE by only 0.06, and in the most recent block it doesn't help. [Tuning](#tuning) found that the same code moves by up to 0.1 between two computers, so a more complicated version has to win by more than that.
3. **On validation the city's name hurts, because it goes stale.** The MAE rises from 8.77 to 8.93, most of all in Patna (8.8 to 10.6), Jodhpur (7.1 to 7.9) and Hyderabad (6.7 to 7.4). In July to December, Patna averaged 87 µg/m³ in the training years and 44 in 2025. Jodhpur went from 73 to 36. A model that knows the name has learned that Patna is smoggy, so it forecasts 7.0 too high there on average. Without the name it relies on the last few days, which already show the new level, and it is 3.3 too high. Part of the change comes from the stations: Jodhpur had one sensor with data before 2025 and has five from 2025 (see [Cities and stations](#cities-and-stations)), so its average now describes a different mix of places. The name does help in some cities, most in Bathinda (13.8 to 12.7).
4. **The shared model works for a city it has never seen.** As a check, each city was forecast by a model trained only on the other 10. That scores 9.07 on validation, better than persistence (9.31) and as good as the models trained on the city itself (9.12). So the model has learned how PM2.5 moves from day to day, not facts about these 11 cities, and a new city could be added without retraining.

**Tests.** [`tests/test_cities.py`](tests/test_cities.py) checks, on two made-up cities where one is always 100 µg/m³ higher, that each city is forecast by its own model and that every forecast lands on the right row. It also checks that a shared model forecasts the middle of the two without the city's name, and gets both right with it.

## Neural network

[`src/mlp.py`](src/mlp.py) fits a small neural network, scikit-learn's `MLPRegressor`: the 17 features, one hidden layer of 64 neurons with ReLU, one output, 1,217 weights in total. Three things are added that the tree models don't need:

- **Scaling.** Every input and the target are shifted and scaled to mean 0 and standard deviation 1, learned from the training days only.
- **A log scale for PM2.5.** The six PM2.5 inputs and the target go through log(1 + x), and the forecast is turned back into µg/m³. PM2.5 has a long tail of very bad days (skewness 2.7, and 0.1 after the log). `MLPRegressor` can't train on absolute error, but squared error on the log scale aims close to the median, which is what absolute error does for LightGBM.
- **Early stopping.** A random 10% of the training days is held out. Training stops when 10 passes in a row bring no real improvement on it, and the best weights are kept. The held-out days only decide when to stop. The scores below come from later blocks and from validation.

A network starts from random weights, so two runs that differ only in their seed give different scores. Every version is run with 5 seeds and reported as mean ± standard deviation. It uses the same three blocks as [Tuning](#tuning), and only the 6,502 complete training days, because a network can't take blank values.

| Version | Cross-validated MAE, 5 seeds | Lowest | Highest |
| --- | ---: | ---: | ---: |
| **64 neurons, scaling, log and early stopping** | 12.59 ± 0.18 | 12.45 | 12.88 |
| Without scaling the inputs | 14.85 ± 0.30 | 14.43 | 15.19 |
| Without the log | 13.27 ± 0.11 | 13.11 | 13.40 |
| Without early stopping | 13.25 ± 0.36 | 12.77 | 13.77 |
| 16 neurons | 12.78 ± 0.14 | 12.61 | 12.99 |
| 256 neurons | 12.48 ± 0.16 | 12.26 | 12.69 |

| Forecast | Trained on | Cross-validated MAE | Validation MAE | RMSE | Category accuracy |
| --- | --- | ---: | ---: | ---: | ---: |
| Persistence (today's value) | | 13.47 | 9.31 | 18.2 | 74.9% |
| Neural network, mean of 5 seeds | 6,502 complete days | 12.59 ± 0.18 | 8.87 ± 0.12 | 16.1 ± 0.3 | 76.1% ± 0.5 |
| Neural network, forecasts of the 5 seeds averaged | 6,502 complete days | 12.25 | **8.67** | 15.8 | **76.2%** |
| LightGBM | 6,502 complete days | 12.51 | | | |
| **LightGBM (kept)** | all 11,112 days | **12.10** | 8.77 | **15.7** | 75.1% |

Scores for each city and seed are in [`results/mlp_val.csv`](results/mlp_val.csv), and every run is in [`results/runs.csv`](results/runs.csv).

1. **A single run could have told either story.** The best of the 5 seeds scores 8.70 on validation and the worst 9.02, with LightGBM at 8.77 in between. Reporting one seed would have meant reporting luck.
2. **Scaling, the log and early stopping all help, by more than the spread between seeds.** Without scaling the inputs the network (14.85) is worse than persistence (13.47).
3. **The size of the network matters little.** 256 neurons beat 64 by 0.11 in cross-validation, less than the spread between seeds, so the smaller network stays.
4. **Averaging the 5 networks' forecasts beats a typical single one,** 12.25 against 12.59 in cross-validation, and even the best of the 5 (12.45). Each network makes its own random mistakes, and averaging cancels part of them, as in a random forest.
5. **LightGBM stays the model, because it can use more of the data.** Trained on the same complete days, the averaged network is ahead of it (12.25 against 12.51, though LightGBM's settings were tuned on all the days). But LightGBM also learns from the 4,610 days with a gap in their PM2.5 history, and that takes it to 12.10. The averaged network was to replace it only if it won by more than 0.1 in cross-validation, and it is 0.14 behind. On validation the two are close: 8.67 against 8.77, with the network ahead in 7 of the 11 cities. LightGBM is also simpler to run: one model instead of five, no scaling, and it still gives a forecast when a recent day's reading is missing.

**Tests.** [`tests/test_mlp.py`](tests/test_mlp.py) checks that only the PM2.5 inputs are logged and the original table isn't changed, that forecasts come back in µg/m³, that the same seed gives the same forecast and another seed a different one, and that the averaged model is the mean of its 5 networks.

## Where the model fails

[`src/errors.py`](src/errors.py) splits the errors by city, season and AQI category, always next to persistence. Validation covers only July to December, so the main tables use the three blocks from [Tuning](#tuning): 4,258 days from July 2021 to June 2025, each forecast by a model trained only on the days before its block. Seasons are the four used by the India Meteorological Department.

| Days | Count | Average PM2.5 | Persistence MAE | LightGBM MAE |
| --- | ---: | ---: | ---: | ---: |
| Winter (January, February) | 420 | 99.5 | 22.6 | **18.5** |
| Pre-monsoon (March to May) | 1,528 | 46.1 | 10.6 | **9.6** |
| Monsoon (June to September) | 1,183 | 27.8 | 6.8 | **6.4** |
| Post-monsoon (October to December) | 1,127 | 92.8 | 20.3 | **18.5** |
| Good | 1,506 | 19.4 | 5.8 | **5.7** |
| Satisfactory | 1,277 | 43.1 | 10.0 | **8.6** |
| Moderate | 776 | 73.6 | 14.5 | **12.3** |
| Poor | 321 | 102.5 | 19.9 | **18.6** |
| Very Poor | 299 | 169.6 | 37.1 | **29.2** |
| Severe | 79 | 312.9 | **80.4** | 90.0 |

The same forecasts used as an alarm, warning whenever the forecast is above the limit:

| Alarm | Forecast | Bad days | Caught | Missed | False alarms |
| --- | --- | ---: | ---: | ---: | ---: |
| Above 120 (Very Poor or worse) | Persistence | 378 | **309** | **69** | 77 |
| Above 120 (Very Poor or worse) | LightGBM | 378 | 303 | 75 | **50** |
| Above 250 (Severe) | Persistence | 79 | **45** | **34** | 34 |
| Above 250 (Severe) | LightGBM | 79 | 13 | 66 | **7** |

1. **Severe days are the weak spot.** LightGBM forecast only 13 of the 79 Severe days as Severe, against 45 for persistence, and its MAE on them is higher (90.0 against 80.4). It is trained on absolute error, so it aims at the middle of similar past days, and the middle of a smog episode is lower than its worst day. Validation shows the same on far fewer days: 2 of 8 against 4 of 8.
2. **Everywhere else it is ahead.** It has the lower MAE in all four seasons and in the other five categories, most of all in winter (18.5 against 22.6) and on Very Poor days (29.2 against 37.1). As an alarm above 120 it catches almost as many days as persistence with a third fewer false alarms.
3. **It can't see a sudden jump coming.** Its largest errors are days when PM2.5 shot up overnight: Delhi's smog of November 2024 (470 one day, 665 the next, forecast 232) and the day after Diwali in Lucknow (100, then 242, forecast 127). Two August days in Bathinda (32, then 226) come from a single station in the middle of the monsoon and may be a sensor fault. The worst 5% of days hold 76% of the squared error.
4. **No city stands out as a failure.** Over these blocks LightGBM beats persistence in all 11 cities, most in Delhi (21.4 against 25.0). On validation it is behind in Hyderabad (6.7 against 5.9) and slightly behind in Kolkata and Jodhpur, but not in the earlier years, so this may be noise.

**How to read the category rows.** These days are grouped by how they turned out. On a day picked because it was extreme, almost any forecast looks too low: LightGBM is 89 too low on average on Severe days, and persistence 37. So the comparison between the two is the finding, not the error itself.

**Tests.** [`tests/test_errors.py`](tests/test_errors.py) checks the error tables and the alarm counts on small examples worked out by hand.

## Final test

No model has been trained, tuned or chosen on the 2026 days (1 January to 8 December). They are not completely unseen: the cleaning rules and the first plots were made on all the data, before the split existed. But no forecast had been scored on them before the one run below, made by [`src/final.py`](src/final.py) on 28 December 2026. These rules were written down and pushed before it, in commit [3ad43ad](https://github.com/Manmeetparmar/aqi-forecast/commit/3ad43ad):

1. **The model is LightGBM** with the settings chosen in [Tuning](#tuning), whatever the test says. The other models are scored next to it for comparison only.
2. It is trained on all 13,094 days before 2026, which now includes validation. The settings don't change.
3. The result is its MAE against persistence on the same days. It counts as better only if the 95% range of the gain is above 0. The range comes from drawing the weeks 2,000 times at random with repeats, because days in the same week are not independent.
4. One run. The model is not changed because of the result.

Without an argument, `src/final.py` runs a rehearsal: the same code on the validation days, which gives the same scores as the sections above.

**The result.** Scored on the 2,663 of 3,366 test days where all six forecasts are possible:

| Forecast | MAE | RMSE | Category accuracy | Average error |
| --- | ---: | ---: | ---: | ---: |
| Persistence (today's value) | 8.69 | 16.32 | 73.9% | 0.0 |
| CAMS | 18.53 | 29.79 | 56.1% | +4.8 |
| Linear, without weather (9 features) | 8.39 | 15.23 | 75.1% | +0.8 |
| Random forest | 8.18 | 14.49 | 74.8% | +1.7 |
| Neural network, forecasts of 5 seeds averaged | **7.91** | 14.34 | **77.0%** | +0.1 |
| **LightGBM (the chosen model)** | 7.92 | **14.28** | 76.9% | +0.5 |

Where the chosen model is better and where it isn't:

| Days | Count | Persistence MAE | LightGBM MAE |
| --- | ---: | ---: | ---: |
| Winter (January, February) | 268 | 16.1 | **15.0** |
| Pre-monsoon (March to May) | 850 | 7.6 | **7.0** |
| Monsoon (June to September) | 1,118 | 5.1 | **4.6** |
| Post-monsoon (October to 8 December) | 427 | 15.7 | **14.0** |
| Good | 1,264 | 5.0 | **4.7** |
| Satisfactory | 979 | 8.8 | **7.8** |
| Moderate | 295 | 14.2 | **12.1** |
| Poor | 71 | 21.9 | **19.7** |
| Very Poor | 47 | **37.6** | 38.2 |
| Severe | 7 | 109.9 | **92.5** |

Scores for each city are in [`results/test.csv`](results/test.csv), and every single forecast next to the real value is in [`results/test_forecasts.csv`](results/test_forecasts.csv).

1. **LightGBM beats persistence.** Its MAE is 0.77 lower (9%), and the 95% range of the gain is 0.50 to 1.08, all above 0. RMSE is 12.5% lower (14.28 against 16.32). It is ahead in all four seasons and in 9 of the 11 cities. Bathinda (9.4 against 9.3) and Hyderabad (4.6 against 4.4) are slightly behind.
2. **The neural network ties with it.** The difference is 0.007, and its 95% range is -0.13 to +0.13. By rule 1 LightGBM stays. All six forecasts finish in the same order as on validation, so choosing on validation and earlier years did not mislead.
3. **Very bad days are still the weak spot.** It forecast 1 of the 7 Severe days as Severe, and persistence 2. Above 120 it is no better as an alarm than persistence: both catch 36 of 54 days, with 15 false alarms against 16. On the earlier years it had a third fewer false alarms, and that did not hold in 2026. As it is, this model should not be used for health warnings.
4. **The largest misses often come from a single station.** On 5 of the 8 worst days only one station reported. Mumbai read 271 on 18 October, between 72 the day before and 50 the day after, which looks like a faulty sensor. The sixth cleaning rule can't catch this, because there is no other station to compare with. Days with one station are 9% of the test days and hold 37% of the squared error. Nothing was removed after seeing this.
5. **Days with gaps don't change the picture.** On all 3,210 days where yesterday's value is known, LightGBM scores 8.04 and persistence 8.67.

**What this score doesn't cover.** The model was given the weather that really happened. Live, it gets a weather forecast, which costs accuracy unless it is corrected (see [Weather mismatch](#weather-mismatch)). The test MAE is also lower than on validation (7.9 against 8.8) because the days are different, not because the model improved: persistence drops too (8.7 against 9.3).

**Tests.** [`tests/test_final.py`](tests/test_final.py) checks that no model's forecast changes when the real values of the forecast days change, and that the 95% range is right for a model that is always better and for one that is no better.

## Database

The daily pipeline needs one place it can add to every morning, without storing a day twice and without leaving half-written files behind. [`src/database.py`](src/database.py) defines a SQLite database: one file, `data/aqi.db` (about 10 MB, not in git), with five tables.

| Table | One row is | Key (can't repeat) | Rows loaded from the CSVs |
| --- | --- | --- | ---: |
| `stations` | a PM2.5 sensor, its station and its city | sensor | 88 |
| `readings` | one sensor's day as downloaded, before cleaning | sensor, date | 65,485 |
| `weather` | one city's real weather on one day (ERA5) | city, date | 37,326 |
| `forecasts` | one city's weather forecast for a coming day | city, date, day it was made | none, the [daily update](#daily-update) fills it |
| `predictions` | one model's PM2.5 forecast for one city and day | city, date, model, test or live | 15,978 |

The choices behind it:

1. **Readings are stored before cleaning.** The cleaning rules run when the data is read. If a rule changes, or a late reading arrives, nothing old has to be repaired.
2. **Saving a day twice leaves one row.** For readings and weather the newer value replaces the older one, because a day can be downloaded before it is complete. A saved weather forecast or prediction never changes, so the database always shows what was known that morning, and a live forecast can't be improved after the real value is known.
3. **Wrong rows are refused.** The tables are `STRICT`, so text can't land in a number column. A reading must belong to a known sensor, and a prediction can't be blank.
4. **A load is saved completely or not at all.** It runs in one transaction, so a crash halfway leaves the database as it was.

[`src/load_history.py`](src/load_history.py) loads the CSVs and then checks the result. The row counts match the CSVs, apart from 55 weather rows that are left out because ERA5 arrives about 5 days late and they were still blank. All 16,460 city-days, worked out again from the database, are the same as in `city_days.csv`. The stored forecasts give the same MAE for all six models as the table in [Final test](#final-test).

**Tests.** [`tests/test_database.py`](tests/test_database.py) checks on a database in memory that a day saved twice is one row with the newer value, that a saved prediction never changes, that four kinds of wrong rows are refused, that a crash halfway saves nothing, and that blank readings stay blank.

## Daily update

[`src/daily_update.py`](src/daily_update.py) brings the database up to date with one command: new readings from OpenAQ, the real weather from ERA5, and Open-Meteo's weather forecast for today and tomorrow. It makes 71 downloads and takes a few minutes.

1. **It fills every missing day, not only yesterday.** For each sensor and city it looks up the last day in the database and fetches everything after it. If the computer is off for a week, the next run repairs the week. The 39 sensors that stopped in 2022 are skipped: a sensor counts as switched off once it is 30 days behind the newest reading.
2. **The last two days before that are fetched again.** They may have been saved before they were complete, and the fuller day replaces the old one.
3. **Running it twice gives the same database as running it once.** The primary keys decide what happens to a row that is already there, so a repeated run can't add anything twice.
4. **One failed download doesn't lose the others.** Each download is saved in its own transaction. The failed ones are tried once more after a minute, and if any still fail, the script ends with an error so that a scheduled run shows up as failed. The next run fills the gap.
5. **ERA5's newest days are left out until they exist.** ERA5 arrives about 5 days late. Those days come back blank and are fetched again by a later run.
6. **The weather model is named, not left to Open-Meteo.** By default Open-Meteo picks a model itself, and its pick can change. This project asks for ECMWF's IFS on a 0.25° grid, because ERA5, the weather the model learned from, comes from the same centre on the same grid size. The two still differ. The database keeps both, so the difference can be measured.

**Tests.** [`tests/test_daily_update.py`](tests/test_daily_update.py) replaces the downloads with made-up answers, so it needs no network. It checks that a gap is filled up to yesterday and sensors that stopped are left alone, that a second run changes nothing in the whole database, that a failed download doesn't stop the others and is repaired by running it again, that blank ERA5 days are left out, and that a later run corrects the weather but keeps the morning's forecast.

## Live forecasts

[`src/train.py`](src/train.py) trains the live models and [`src/predict.py`](src/predict.py) uses them each morning, after the daily update. It forecasts PM2.5 for today and for tomorrow in every city and stores both in the `predictions` table.

**Why two models.** At 6 AM the newest complete day is yesterday. Today is one day ahead of it, which is the forecast tested in [Final test](#final-test). Tomorrow is two days ahead, so each PM2.5 feature has to be one day older, and a model trained on one-day-old values would trust them too much. `add_features(days, ahead=2)` moves the features back, and a second model learns from them. On validation, on all days whose newest value is known:

| Forecast for | Days | Persistence MAE | LightGBM MAE | |
| --- | ---: | ---: | ---: | ---: |
| today (1 day ahead) | 1,938 | 9.2 | **8.7** | 6% lower |
| tomorrow (2 days ahead) | 1,937 | 12.1 | **10.7** | 12% lower |

Tomorrow is harder for both, but persistence gets worse faster, so the model helps more there. For both, persistence means the newest complete day's value.

1. **The live models are trained on everything.** The settings are the ones from [Tuning](#tuning), and the training days now include validation and 2026, because the test is over. Nothing was chosen again.
2. **The tomorrow model has only been scored on validation.** The 2026 test days were already used once, for the today model, so its real test is the live forecasts.
3. **No forecast after 3 silent days.** If a city has no reading from the last 3 complete days, it is left out and named in the output. From 23 to 27 December 2026 almost every government sensor lost most of its hours, so on such a morning most cities would have no forecast.
4. **Only that morning's weather forecast is used.** If the daily update hasn't run, `predict.py` stops and says so.
5. **The first forecast of the day stays.** Running it again changes nothing, so a forecast can't be improved later in the day.

**Known weakness.** The models learned from ERA5, the weather that happened, but live they get ECMWF's forecast, which differs from it in a steady way (its air is drier, for example). That pushed the forecasts too high. The next section measures it and corrects it.

The models are saved as LightGBM's own text files in `models/` (about 0.9 MB each), not as pickles: a pickle can run code when it is opened, and a text file can't.

**Tests.** [`tests/test_predict.py`](tests/test_predict.py) uses made-up readings and a stand-in model that repeats the newest value. It checks that every city with recent readings gets both days, that a reading from today is never used, that it stops without that morning's weather or without any recent reading, that a saved model forecasts the same after loading and refuses columns in the wrong order, and that the live features are exactly the ones the model was trained on. A new test in `tests/test_features.py` checks that `ahead=2` never sees the day before.

## Weather mismatch

The models learn from ERA5, the weather that happened. Every morning they get ECMWF's weather forecast instead. If the two differ in a steady way, the model is used on weather it never learned from. This is called train/serve skew. [`src/download_forecasts.py`](src/download_forecasts.py) downloads the old forecasts, and [`src/weather_offsets.py`](src/weather_offsets.py) measures the difference and corrects it.

**The weather itself.** An offset is the average of (forecast - ERA5) in one city. Measured up to June 2025, then checked on July 2025 to December 2026:

| | Average gap | Typical error | After the correction | Corrected live |
| --- | ---: | ---: | ---: | --- |
| Humidity (points) | -4.4 | 5.3 | **4.1** | yes |
| Mean wind (km/h) | -1.5 | 1.7 | **1.1** | yes |
| Highest wind (km/h) | -1.9 | 2.5 | **1.9** | yes |
| Temperature (°C) | +0.1 | 0.7 | 0.6 | no |
| Rain (mm) | +0.3 | 2.3 | 2.3 | no |
| Sunshine (MJ/m²) | +0.3 | 2.0 | 1.9 | no |

**What it does to PM2.5.** The same model on the same validation days, with three kinds of weather:

| Weather given to the model | Today: MAE | Today: average error | Tomorrow: MAE | Tomorrow: average error |
| --- | ---: | ---: | ---: | ---: |
| ERA5 (never known live) | 8.66 | +1.0 | 10.72 | +1.5 |
| Forecast as it is | 8.95 | +2.1 | 11.44 | +3.3 |
| Forecast corrected | **8.53** | +0.2 | **10.59** | +0.4 |
| Persistence, for comparison | 9.21 | | 12.13 | |

1. **The mismatch ate half of the model's gain.** With the forecast as it is, the model beats persistence by 3% for today instead of 6%, and by 6% for tomorrow instead of 12%. The forecast has too little wind, the model has learned that calm days are dirtier, so its PM2.5 came out too high.
2. **Subtracting the offset brings it back.** The corrected forecast scores about the same as ERA5. Where it looks slightly better, that is not a real advantage: it also happens to cancel some of the model's own tendency to forecast too high.
3. **Only three columns are corrected,** the ones where the offset cut the weather's error by more than 20% on later days. That was decided on the weather alone, not on PM2.5 scores. Rain can't be fixed by subtracting: a day with too much rain and a day with too little need opposite corrections.
4. **Forecasts before 13 November 2024 are left out.** ECMWF changed its model on [12 November 2024](https://www.ecmwf.int/node/29231), and the gap in mean wind went from about 0 to about -1.5 km/h in the same week. The next such change will need new offsets.
5. **Both versions are saved every morning.** `boosting_today` uses the weather forecast as it is and `boosting_today_fixed` the corrected one, and the same for tomorrow, so real days will show whether the correction works.

**What this doesn't cover.** The archive joins the first hours of every model run. A real forecast for tomorrow is a day older, so its errors are larger. The correction removes the steady gap, not those errors.

**Tests.** [`tests/test_weather_offsets.py`](tests/test_weather_offsets.py) checks that each city gets its own average gap, that days without ERA5 are left out, that humidity stays at or below 100% and wind at or above 0, that a city without an offset is an error, and that swapping the weather keeps the PM2.5 values. `tests/test_predict.py` checks that only the `_fixed` forecasts get corrected weather.

## Project layout

```text
aqi-forecast/
  src/
    openaq_client.py      one get() helper: base URL, API key header, timeout, error check
    find_stations.py      finds active reference stations near each city, writes data/stations.csv
    download_days.py      downloads daily PM2.5 for every sensor into data/raw/, one CSV each
    download_weather.py   downloads daily ERA5 weather for each city into data/raw/weather_era5/
    download_cams.py      downloads the hourly CAMS PM2.5 forecast for each city into data/raw/cams/
    clean.py              applies the cleaning rules, one value per city per day, joins weather
    split.py              splits the city-days by date into train, validation and test
    metrics.py            MAE, RMSE and AQI category accuracy, used to score every forecast
    baselines.py          four simple forecasts and their scores, the bar every model must beat
    features.py           builds the 17 inputs for each day: PM2.5 lags and means, weather, calendar
    linear.py             linear regression, with and without weather, scored against persistence
    cams.py               scores the CAMS forecast, as it is and with one factor per city
    forest.py             random forest, with and without weather, and which features it relies on
    boosting.py           LightGBM: on complete days, on all days, and with absolute error
    tune.py               time-series cross-validation on the training years: tries 166 settings, logs each to results/runs.csv
    cities.py             one LightGBM for all cities, with and without the city's name, against one per city
    mlp.py                a small neural network over 5 seeds, without each of its parts, and against LightGBM
    errors.py             where the model fails: by city, season and AQI category, and as an alarm for very bad days
    final.py              the one-time test on the 2026 days, with a rehearsal on validation
    database.py           the SQLite tables, and how rows are saved and read
    load_history.py       loads the CSVs into the database and checks that nothing changed
    daily_update.py       adds new readings, weather and the weather forecast to the database, once a day
    train.py              checks the today and tomorrow models on validation, trains them on every day, saves them
    predict.py            forecasts today and tomorrow for every city and stores them in the database
    download_forecasts.py  downloads the old ECMWF weather forecasts for each city into data/raw/weather_forecasts/
    weather_offsets.py    measures how those forecasts differ from ERA5, and corrects them
    check_wind.py         compares Delhi's yearly wind and temperature from the default and from ERA5
    day1_first_call.py    first API call (one Delhi station)
  tests/
    test_metrics.py       hand-worked checks for metrics.py
    test_baselines.py     checks that baselines use the right days and never the day they forecast
    test_features.py      checks that no feature uses the day being forecast or any later day
    test_linear.py        checks the model learns a known rule and only uses checked features
    test_cams.py          checks that a CAMS day needs all 24 hours, and the city factor
    test_forest.py        checks the forest learns a jump a line can't, and gives the same result every run
    test_boosting.py      checks LightGBM learns with blank values, and that absolute error aims at the median
    test_tune.py          checks each block is forecast only from earlier days, and that every run adds one log line
    test_cities.py        checks each city gets its own model's forecast, and that a shared model can use the city's name
    test_mlp.py           checks the log is undone, that a seed repeats, and that the average is the mean of the 5 networks
    test_errors.py        checks the error tables and alarm counts on hand-worked examples
    test_final.py         checks that no forecast uses the real values, and the range of the gain
    test_database.py      checks that nothing is stored twice, wrong rows are refused and a crash saves nothing
    test_daily_update.py  checks that gaps are filled, a second run changes nothing and one failure doesn't stop the rest
    test_predict.py       checks that live features match training, and which cities get a forecast
    test_weather_offsets.py  checks the offsets, and that corrected weather stays possible
  data/
    stations.csv          the chosen stations and sensors
    raw/                  one CSV per sensor, plus weather_era5/, weather_forecasts/, weather/ (the old default, for check_wind) and cams/, one CSV per city (not in git)
    processed/            city_days.csv, the table the model uses (not in git)
    aqi.db                the SQLite database (not in git)
  explore.ipynb           the notebook behind the findings and plots
  figures/                the plots shown in this README
  results/
    baselines_val.csv     each baseline's MAE, RMSE and category accuracy per city, on validation
    linear_val.csv        linear regression and two baselines per city, on the same validation days
    cams_val.csv          CAMS, CAMS with a city factor, persistence and linear per city, on the same days
    forest_val.csv        both random forests, both linear models and persistence per city, on the same days
    boosting_val.csv      the three LightGBM versions, the forest, linear and persistence per city, on the same days
    cities_val.csv        one model with and without the city's name, one per city, and persistence per city, on the same days
    mlp_val.csv           each of the 5 networks, their average, LightGBM and persistence per city, on the same days
    runs.csv              every setting tune.py, cities.py and mlp.py tried: its MAE on each block and their mean, one line per run
    test.csv              the one final run on 2026: all six forecasts per city
    test_forecasts.csv    all six forecasts and the real value for each of the 2,663 test days
    tuned_val.csv         the tuned forest and LightGBM next to their old settings and persistence per city, on the same days
  models/                 the two live models, today.txt and tomorrow.txt, and weather_offsets.csv
  requirements.txt
```

## Run it

Needs Python 3 and a free OpenAQ API key from [explore.openaq.org](https://explore.openaq.org). On macOS, LightGBM also needs OpenMP: `brew install libomp`.

```bash
git clone https://github.com/Manmeetparmar/aqi-forecast.git
cd aqi-forecast
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
echo "OPENAQ_API_KEY=your-key-here" > .env
python3 -m src.find_stations
python3 -m src.download_days
python3 -m src.download_weather
python3 -m src.download_cams
python3 -m src.clean
python3 -m src.split
python3 -m src.metrics
python3 -m src.baselines
python3 -m src.features
python3 -m src.linear
python3 -m src.cams
python3 -m src.forest
python3 -m src.boosting
python3 -m src.tune
python3 -m src.cities
python3 -m src.mlp
python3 -m src.errors
python3 -m src.final
python3 -m src.load_history
python3 -m src.daily_update
python3 -m src.train
python3 -m src.download_forecasts
python3 -m src.weather_offsets
python3 -m src.predict
python3 -m pytest
```

To redo the plots, open explore.ipynb in VS Code (choose the .venv kernel) and run all cells.

download_days makes about 130 calls with a 1.5-second pause (4 to 5 minutes) and skips sensors already saved, so it is safe to re-run.

download_weather needs no key. It waits 60 seconds between cities to stay within Open-Meteo's free limits, so it takes about 11 minutes.

download_cams needs no key. It downloads about 1,600 days of hourly values per city and waits 20 seconds between cities, so it takes about 4 minutes.

clean needs no network and takes a few seconds. It prints how many days each rule removes.

split needs no network. It prints the three date ranges and how many days each city has in each part.

metrics needs no network. It prints the share of days in each AQI category and the score of a forecast that always says the training median.

baselines needs no network. It prints the scores of the four baselines and saves them per city to `results/baselines_val.csv`.

features needs no network. It prints how many days have every feature, each feature's correlation with PM2.5, and the features of one example day.

linear needs no network and takes a few seconds. It prints the scores of both linear models next to persistence and the 7-day mean, the MAE per city, and the weights of the 17-feature model. It saves the scores per city to `results/linear_val.csv`.

cams needs no network and takes a few seconds. It prints the scores of CAMS, CAMS with a city factor, persistence and linear regression without weather, then the MAE per city and each city's factor. It saves the scores per city to `results/cams_val.csv`.

forest needs no network and takes about 20 seconds. It prints the scores of both random forests next to persistence and both linear models, the MAE per city, how much each feature matters, and what shuffling all the weather together does. It saves the scores per city to `results/forest_val.csv` and the plot to `figures/05_forest_importance.png`.

boosting needs no network and takes about 10 seconds. It prints the scores of the three LightGBM versions next to persistence, linear regression without weather and the random forest, with each one's highest forecast, then the MAE per city and how the MAE changes as trees are added. It saves the scores per city to `results/boosting_val.csv`.

tune needs no network and takes about 8 minutes on a Mac, because it fits about 500 models. It prints the three blocks with persistence's MAE on each, the forest's cross-validated MAE as trees are added and for each leaf size and feature share, squared against absolute error for LightGBM, LightGBM's 10 best settings, the chosen settings and their one score on validation. Every run adds one line per setting to `results/runs.csv` (delete the file first for a fresh log). The validation scores per city go to `results/tuned_val.csv`.

cities needs no network and takes about 4 minutes on a Mac. It prints the cross-validated MAE of the per-city models for each setting, each version's MAE on the three blocks, their one score on validation, the MAE per city, and each city's average PM2.5 before and during validation next to each model's average error. It adds 20 lines to `results/runs.csv` and saves the validation scores per city to `results/cities_val.csv`.

mlp needs no network connection and takes about 30 seconds. It prints the cross-validated MAE of the neural network with and without each of its parts (mean and spread over 5 seeds), the averaged network next to LightGBM, their one score on validation, and the MAE per city. It adds 33 lines to `results/runs.csv` and saves the validation scores per city to `results/mlp_val.csv`.

errors needs no network connection and takes a few seconds. It prints two reports, one on the three cross-validation blocks and one on validation: persistence and LightGBM by city, by season and by AQI category, how well each works as an alarm, and LightGBM's 8 worst days.

final needs no network connection and takes under a minute. Without an argument it is a rehearsal on validation and saves nothing. `python3 -m src.final test` is the one-time run on 2026. It saves the scores per city to `results/test.csv` and every forecast to `results/test_forecasts.csv`, and refuses to run again while `results/test.csv` exists.

load_history needs no network connection and takes a few seconds. It loads the CSVs into `data/aqi.db`, prints the row counts, then works out the city-days and the test MAE again from the database. Running it again adds nothing twice. Run it only once, before the first daily update, because it would put the CSVs' older values back.

daily_update needs the network and takes a few minutes. It prints one line per download, then each table's rows before and after and its newest day. Run it once a day. A second run on the same day changes nothing unless a source has corrected a value.

train needs no network connection and takes under a minute. It prints both models' validation MAE next to persistence, then trains them on every day in the database and saves them in `models/`.

download_forecasts needs no key. It downloads about 780 days of old weather forecasts per city and waits 10 seconds between cities, so it takes about 2 minutes.

weather_offsets needs no network connection and takes a few seconds. It prints how far the forecasts are from ERA5 before and after the correction, the validation MAE with each kind of weather, and each city's offsets, which it saves to `models/weather_offsets.csv`.

predict needs no network connection and takes a few seconds. Run it after daily_update, on the same day. It prints today's and tomorrow's forecast for each city, highest first, with its AQI category, and names the cities without one.

`python3 -m src.check_wind` downloads Delhi's weather again from ERA5 alone and prints its yearly mean wind speed and temperature next to the default's.

`python3 -m pytest` runs the 71 tests in a few seconds. Run it as `python3 -m pytest`, not plain `pytest`, so that the tests can import `src`.

The key is read from `.env`, which git ignores, so it never reaches GitHub. `find_stations` pauses 1 second between sensor lookups to stay within OpenAQ's rate limits, so it takes about 2 minutes.

## Roadmap

- [x] Week 1: choose stations in 11 cities, download daily PM2.5 and weather, clean, explore
- [x] Week 2: chronological split, metrics, baselines, features, linear regression and the CAMS forecast as a baseline
- [x] Week 3: random forest, LightGBM, MLP, error analysis, one run on the test set
- [ ] Week 4: SQLite storage and the daily update and predict pipeline
- [ ] Week 5: API, dashboard, Docker, scheduled job, deployment
- [ ] Week 6: retraining, monitoring, results write-up, demo video

## Data credits

Air-quality data from [OpenAQ](https://openaq.org), originally collected by the Central Pollution Control Board (CPCB), state pollution control boards and the US Department of State. Check OpenAQ's licence terms for each provider before reusing the data.

Weather and the CAMS air-quality forecast from [Open-Meteo](https://open-meteo.com) (CC BY 4.0). The CAMS data contains modified Copernicus Atmosphere Monitoring Service information.

## Author

Manmeet Parmar, B.Tech CSE, IIT Jodhpur.
