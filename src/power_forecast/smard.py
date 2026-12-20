"""Download hourly German grid load (Netzlast) from the SMARD API."""

import time
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://www.smard.de/app/chart_data"
FILTER_GRID_LOAD = 410
REGION = "DE"
RESOLUTION = "hour"
OUTPUT_PATH = Path("data/raw/smard_load_hourly.parquet")


def fetch_timestamps(session: requests.Session) -> list[int]:
    url = f"{BASE_URL}/{FILTER_GRID_LOAD}/{REGION}/index_{RESOLUTION}.json"
    response = session.get(url, timeout=30)
    response.raise_for_status()
    return response.json()["timestamps"]


def fetch_week(session: requests.Session, ts: int) -> pd.DataFrame:
    url = f"{BASE_URL}/{FILTER_GRID_LOAD}/{REGION}/{FILTER_GRID_LOAD}_{REGION}_{RESOLUTION}_{ts}.json"
    response = session.get(url, timeout=30)
    response.raise_for_status()
    return pd.DataFrame(response.json()["series"], columns=["timestamp_ms", "load_mwh"])


def download_load(pause_seconds: float = 0.2) -> pd.DataFrame:
    frames = []
    with requests.Session() as session:
        for ts in fetch_timestamps(session):
            frames.append(fetch_week(session, ts))
            time.sleep(pause_seconds)

    load = pd.concat(frames, ignore_index=True)
    load["timestamp"] = pd.to_datetime(load["timestamp_ms"], unit="ms", utc=True)
    load = load.drop(columns="timestamp_ms").set_index("timestamp").sort_index()

    first = load["load_mwh"].first_valid_index()
    last = load["load_mwh"].last_valid_index()
    load = load.loc[first:last]

    if load["load_mwh"].isna().any():
        raise ValueError(f"{load['load_mwh'].isna().sum()} missing hours inside the series")
    return load


def main() -> None:
    load = download_load()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    load.to_parquet(OUTPUT_PATH)
    print(f"Saved {len(load)} hours ({load.index.min()} to {load.index.max()}) to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()