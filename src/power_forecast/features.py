from pathlib import Path

import holidays
import pandas as pd
from dateutil.easter import easter

LOAD_PATH = Path("data/raw/smard_load_hourly.parquet")
TEMPERATURE_PATH = Path("data/processed/national_temperature.parquet")
OUTPUT_PATH = Path("data/processed/features.parquet")

STATES = ["BB", "BE", "BW", "BY", "HB", "HE", "HH", "MV", "NI", "NW", "RP", "SH", "SL", "SN", "ST", "TH"]


def build_calendar(first_year: int, last_year: int) -> pd.DataFrame:
    """Return one row per day with all holiday features."""
    years = range(first_year, last_year + 1)
    state_calendars = [holidays.Germany(subdiv=state, years=years) for state in STATES]
    days = pd.DataFrame(index=pd.date_range(f"{first_year}-01-01", f"{last_year}-12-31", freq="D"))

    days["holiday_share"] = [
        sum(day in calendar for calendar in state_calendars) / len(STATES) for day in days.index.date
    ]

    weekday = days.index.day_of_week
    after_thursday = (weekday == 4) & (days["holiday_share"].shift(1) > 0.3)
    before_tuesday = (weekday == 0) & (days["holiday_share"].shift(-1) > 0.3)
    days["bridge_day"] = (after_thursday | before_tuesday) & (days["holiday_share"] < 1)

    month_day = days.index.month * 100 + days.index.day
    days["christmas"] = (month_day >= 1222) | (month_day <= 103)

    days["quiet_sunday"] = 0
    for year in years:
        easter_sunday = pd.Timestamp(easter(year))
        whit_sunday = easter_sunday + pd.Timedelta(days=49)
        days.loc[[easter_sunday, whit_sunday], "quiet_sunday"] = 1

    days["eve"] = ((days.index.month == 12) & days.index.day.isin([24, 31])).astype(int)
    days["holiday_yesterday"] = days["holiday_share"].shift(1)
    days["holiday_last_week"] = days["holiday_share"].shift(7)
    return days


def build_features(load: pd.DataFrame, temperature: pd.DataFrame) -> pd.DataFrame:
    """Join load, temperature and calendar into one row per hour."""
    features = load[["load_mwh"]].copy()
    features["lag_24"] = features["load_mwh"].shift(24)
    features["lag_168"] = features["load_mwh"].shift(168)
    features = features.join(temperature, how="inner")

    local = features.index.tz_convert("Europe/Berlin")
    features["hour"] = local.hour
    features["weekday"] = local.day_of_week
    features["month"] = local.month

    days = build_calendar(local.year.min() - 1, local.year.max() + 1)
    calendar = days.reindex(local.tz_localize(None).normalize())
    for column in days.columns:
        features[column] = calendar[column].to_numpy()

    return features.dropna()


def main() -> None:
    load = pd.read_parquet(LOAD_PATH)
    temperature = pd.read_parquet(TEMPERATURE_PATH)
    features = build_features(load, temperature)
    features.to_parquet(OUTPUT_PATH)
    print("rows and columns:", features.shape)
    print("from", features.index.min(), "to", features.index.max())
    print("blanks:", features.isna().sum().sum())
    print(list(features.columns))


if __name__ == "__main__":
    main()