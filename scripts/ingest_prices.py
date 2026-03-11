import pandas as pd
import yfinance as yf

from bdc_lab.config.settings import BDC_TICKERS, RAW_DATA_DIR
from bdc_lab.utils.io import save_csv


def download_prices(tickers: list[str], start: str = "2018-01-01") -> pd.DataFrame:
    frames = []

    for ticker in tickers:
        df = yf.download(
            ticker,
            start=start,
            auto_adjust=False,
            progress=False,
        )

        if df.empty:
            print(f"No data returned for {ticker}")
            continue

        df = df.reset_index()

        # Flatten columns if yfinance returns MultiIndex
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]

        df["ticker"] = ticker
        frames.append(df)

        print(f"Downloaded {ticker}: {len(df)} rows")

    if not frames:
        raise ValueError("No price data downloaded.")

    combined = pd.concat(frames, ignore_index=True)

    expected_cols = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume", "ticker"]
    existing_cols = [c for c in expected_cols if c in combined.columns]
    combined = combined[existing_cols]

    combined.columns = [c.lower().replace(" ", "_") for c in combined.columns]

    return combined


def download_dividends(tickers: list[str]) -> pd.DataFrame:
    rows = []

    for ticker in tickers:
        stock = yf.Ticker(ticker)
        divs = stock.dividends

        if divs.empty:
            print(f"No dividends returned for {ticker}")
            continue

        div_df = divs.reset_index()
        div_df.columns = ["date", "dividend"]
        div_df["ticker"] = ticker
        rows.append(div_df)

        print(f"Downloaded dividends for {ticker}: {len(div_df)} rows")

    if not rows:
        return pd.DataFrame(columns=["date", "dividend", "ticker"])

    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    prices = download_prices(BDC_TICKERS)
    dividends = download_dividends(BDC_TICKERS)

    save_csv(prices, RAW_DATA_DIR / "bdc_prices.csv")
    save_csv(dividends, RAW_DATA_DIR / "bdc_dividends.csv")

    print("Saved:")
    print(f"  {RAW_DATA_DIR / 'bdc_prices.csv'}")
    print(f"  {RAW_DATA_DIR / 'bdc_dividends.csv'}")