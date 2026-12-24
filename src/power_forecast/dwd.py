"""Build an hourly temperature for Germany from six DWD weather stations."""

import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

BASE_URL = (
    "https://opendata.dwd.de/climate_environment/CDC/observations_germany/"
    "climate/hourly/air_temperature/"
)
STATIONS = {
    "berlin": "00433",
    "hamburg": "01975",
    "munich": "01262",
    "frankfurt": "01420",
    "cologne": "02667",
    "stuttgart": "04931",
}
START = pd.Timestamp("2014-12-31 23:00", tz="UTC")
OUTPUT_PATH = Path("data/processed/national_temperature.parquet")


def load_tu_zip(session: requests.Session, url: str) -> pd.DataFrame:
    response = session.get(url, timeout=120)
    response.raise_for_status()
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    product = [name for name in archive.namelist() if name.startswith("produkt_")][0]
    data = pd.read_csv(
        io.BytesIO(archive.read(product)),
        sep=";",
        skipinitialspace=True,
        na_values=[-999],
    )
    data["timestamp"] = pd.to_datetime(data["MESS_DATUM"].astype(str), format="%Y%m%d%H", utc=True)
    return data.set_index("timestamp")[["TT_TU"]].rename(columns={"TT_TU": "temp_c"})


def load_station(session: requests.Session, station_id: str, listing: str) -> pd.Series:
    names = re.findall(rf'href="(stundenwerte_TU_{station_id}_[^"]+\.zip)"', listing)
    if not names:
        raise ValueError(f"No history file found for station {station_id}")
    hist = load_tu_zip(session, f"{BASE_URL}historical/{names[0]}")
    recent = load_tu_zip(session, f"{BASE_URL}recent/stundenwerte_TU_{station_id}_akt.zip")
    both = pd.concat([hist, recent])
    both = both[~both.index.duplicated(keep="first")].sort_index()
    return both.loc[START:, "temp_c"]


def fill_gaps(temps: pd.DataFrame) -> pd.DataFrame:
    filled = temps.copy()
    for city in temps.columns:
        others = temps.drop(columns=city).mean(axis=1)
        offset = (temps[city] - others).mean()
        filled[city] = temps[city].fillna(others + offset)
    return filled


def build_temperature() -> pd.DataFrame:
    with requests.Session() as session:
        response = session.get(f"{BASE_URL}historical/", timeout=30)
        response.raise_for_status()
        temps = pd.DataFrame(
            {city: load_station(session, sid, response.text) for city, sid in STATIONS.items()}
        )

    temps = temps.dropna(how="all")
    temps = temps.reindex(pd.date_range(START, temps.index.max(), freq="h", name="timestamp"))
    filled = fill_gaps(temps)
    if filled.isna().any().any():
        raise ValueError("Some hours have no temperature in any city")
    return filled.mean(axis=1).to_frame("temp_c")


def main() -> None:
    temperature = build_temperature()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temperature.to_parquet(OUTPUT_PATH)
    print(f"Saved {len(temperature)} hours, mean {temperature['temp_c'].mean():.1f} °C, to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()