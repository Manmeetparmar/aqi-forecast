# aqi-forecast

Forecasting tomorrow's PM2.5 for 11 Indian cities from government monitoring-station data and weather, with honest evaluation and a pipeline that updates itself every day.

> **Status: work in progress (Week 1 of 6, data collection).** This README describes what exists today and marks planned work as planned. Results will be added as they are measured.

## Why

PM2.5 is the pollutant behind most "Poor" to "Severe" AQI days in Indian cities. A one-day-ahead forecast helps people decide whether to exercise outdoors, send children to school or travel. The project asks a simple, measurable question: **can a model built from public station data beat "tomorrow will be like today" and the existing global forecast?**

## Data

| Source | What it gives | Used for |
| --- | --- | --- |
| [OpenAQ API v3](https://docs.openaq.org) | Readings from CPCB and state pollution control board reference monitors | The target: daily PM2.5 per station |
| [Open-Meteo](https://open-meteo.com) | Historical and forecast weather | Features: daily temperature, humidity, rain, wind and sunshine per city |
| [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api) | CAMS global air-quality forecast | A baseline to beat (planned) |

Only **reference monitors** (`monitor=true`) are used. Low-cost sensors drift and over-read in humid weather, so they are left out.

Weather is taken at each city centre, with days cut at midnight IST (timezone=Asia/Kolkata) so they line up with OpenAQ's daily averages.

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
- Lag features (planned) skip any day whose previous days fall inside the gap, instead of filling it with guesses.
- The chronological split stays the same: train before July 2025, validate July to December 2025, test from January 2026.

### Cleaning

`src/clean.py` checks every sensor-day against five rules, in this order:

| Rule | Why | Days dropped |
| --- | --- | ---: |
| No value | OpenAQ returned no daily mean | 373 |
| Too few hours | Under 75% of the day was measured (see below) | 22,044 |
| Error code in the day | An hourly reading above 1,000 µg/m³, such as the 9,999.9 error code, is already mixed into the daily mean | 120 |
| Stuck sensor | Highest and lowest reading less than 0.01 apart | 187 |
| Too low to be real | Daily mean under 2 µg/m³ | 41 |

42,720 of 65,485 sensor-days remain. A city's value for a day is the **median** of its stations, so one faulty station cannot move it, and `n_stations` records how many reported. The result is 16,460 city-days, each joined with that day's weather.

**Hours stored twice.** Before 24 October 2024, OpenAQ's daily counts reach 48 readings a day, even for the US embassy monitors, which measure once an hour. Odd counts such as 47 are common, so only some hours were doubled, and a day's real number of hours cannot be recovered from the daily data. Days before that date need at least 36 readings, which guarantees 18 real hours (75%) even if every hour was doubled. Later days need 18. This keeps 16,460 city-days instead of 20,847 with a plain 18-reading rule. Whether the extra days would help the model is tested later.

## Approach (planned)

1. **Clean:** join each station's old and new sensor, drop days with under 75% hourly coverage, remove impossible values, average to one value per city per day.
2. **Split by time, never randomly:** a random split would let the model see the future of the days it is tested on.
3. **Baselines first:** tomorrow = today, the 7-day mean, same day last week, and the CAMS forecast.
4. **Features:** PM2.5 lags (1, 2, 3, 7 days), rolling means, month, weekday, weather, and wind direction as sine and cosine. A test checks that no feature uses the target day's value.
5. **Models:** linear regression, random forest, LightGBM and an MLP, tuned with time-series cross-validation. MLP results are reported as mean and spread over several seeds.
6. **Metrics:** MAE, RMSE, and how often the CPCB AQI category is right.
7. **Ship:** a FastAPI service, a dashboard, a daily GitHub Actions job, weekly retraining that only replaces the model if the new one is better, and alerts when live error drifts.

## Project layout

```text
aqi-forecast/
  src/
    openaq_client.py      one get() helper: base URL, API key header, timeout, error check
    find_stations.py      finds active reference stations near each city, writes data/stations.csv
    download_days.py      downloads daily PM2.5 for every sensor into data/raw/, one CSV each
    download_weather.py   downloads daily weather for each city into data/raw/weather/
    clean.py              applies the cleaning rules, one value per city per day, joins weather
    day1_first_call.py    first API call (one Delhi station)
  data/
    stations.csv          the chosen stations and sensors
    raw/                  one CSV per sensor, plus weather/ with one CSV per city (not in git)
    processed/            city_days.csv, the table the model uses (not in git)
  requirements.txt
```

## Run it

Needs Python 3 and a free OpenAQ API key from [explore.openaq.org](https://explore.openaq.org).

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
python3 -m src.clean
```

download_days makes about 130 calls with a 1.5-second pause (4 to 5 minutes) and skips sensors already saved, so it is safe to re-run.

download_weather needs no key. It waits 60 seconds between cities to stay within Open-Meteo's free limits, so it takes about 11 minutes.

clean needs no network and takes a few seconds. It prints how many days each rule removes.

The key is read from `.env`, which git ignores, so it never reaches GitHub. `find_stations` pauses 1 second between sensor lookups to stay within OpenAQ's rate limits, so it takes about 2 minutes.


## Data credits

Air-quality data from [OpenAQ](https://openaq.org), originally collected by the Central Pollution Control Board (CPCB), state pollution control boards and the US Department of State. Check OpenAQ's licence terms for each provider before reusing the data.
