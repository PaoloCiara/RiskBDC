import os
import pandas as pd
from dotenv import load_dotenv
from fredapi import Fred

from bdc_lab.config.settings import RATE_SERIES, RAW_DATA_DIR
from bdc_lab.utils.io import save_csv


def download_fred_series(fred: Fred, series_map: dict[str, str], start: str = "2018-01-01") -> pd.DataFrame:
    frames = []

    for name, series_id in series_map.items():
        series = fred.get_series(series_id, observation_start=start)

        if series.empty:
            print(f"No data returned for {name} ({series_id})")
            continue

        df = series.reset_index()
        df.columns = ["date", "value"]
        df["series_name"] = name
        df["series_id"] = series_id
        frames.append(df)

        print(f"Downloaded {name}: {len(df)} rows")

    if not frames:
        raise ValueError("No FRED data downloaded.")

    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    load_dotenv()

    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise ValueError("FRED_API_KEY not found in environment.")

    fred = Fred(api_key=api_key)
    rates = download_fred_series(fred, RATE_SERIES)

    save_csv(rates, RAW_DATA_DIR / "macro_rates.csv")

    print("Saved:")
    print(f"  {RAW_DATA_DIR / 'macro_rates.csv'}")