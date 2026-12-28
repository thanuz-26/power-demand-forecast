import numpy as np
import pandas as pd

from power_forecast.features import build_calendar, build_features


def make_inputs():
    """Three weeks of fake data where the demand is simply 0, 1, 2, 3, ..."""
    hours = pd.date_range("2024-05-01", periods=21 * 24, freq="h", tz="UTC")
    load = pd.DataFrame({"load_mwh": np.arange(len(hours), dtype=float)}, index=hours)
    temperature = pd.DataFrame({"temp_c": 10.0}, index=hours)
    return load, temperature


def test_known_special_days():
    days = build_calendar(2024, 2024)
    assert days.loc["2024-05-01", "holiday_share"] == 1
    assert days.loc["2024-05-10", "bridge_day"]
    assert days.loc["2024-03-31", "quiet_sunday"] == 1
    assert days.loc["2024-12-24", "eve"] == 1


def test_normal_day_has_no_flags():
    day = build_calendar(2024, 2024).loc["2024-06-12"]
    assert day.sum() == 0


def test_lags_look_back_the_right_number_of_hours():
    features = build_features(*make_inputs())
    assert (features["load_mwh"] - features["lag_24"] == 24).all()
    assert (features["load_mwh"] - features["lag_168"] == 168).all()


def test_hour_is_berlin_time():
    features = build_features(*make_inputs())
    noon_utc = pd.Timestamp("2024-05-15 12:00", tz="UTC")
    assert features.loc[noon_utc, "hour"] == 14


def test_no_blanks():
    features = build_features(*make_inputs())
    assert len(features) == 14 * 24
    assert features.isna().sum().sum() == 0