import pandas as pd


def build_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.copy()

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    close_col = "adj_close" if "adj_close" in df.columns else "close"

    df["daily_return"] = df.groupby("ticker")[close_col].pct_change()
    df["rolling_vol_21d"] = (
        df.groupby("ticker")["daily_return"]
        .rolling(21)
        .std()
        .reset_index(level=0, drop=True)
    )

    df["price_ma_20"] = (
        df.groupby("ticker")[close_col]
        .rolling(20)
        .mean()
        .reset_index(level=0, drop=True)
    )

    df["price_ma_60"] = (
        df.groupby("ticker")[close_col]
        .rolling(60)
        .mean()
        .reset_index(level=0, drop=True)
    )

    df["drawdown_252d"] = (
        df.groupby("ticker")[close_col]
        .transform(lambda s: s / s.rolling(252, min_periods=1).max() - 1)
    )

    return df