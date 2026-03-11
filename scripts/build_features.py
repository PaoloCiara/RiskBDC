from bdc_lab.config.settings import RAW_DATA_DIR, PROCESSED_DATA_DIR
from bdc_lab.features.build_features import build_price_features
from bdc_lab.utils.io import load_csv, save_csv


if __name__ == "__main__":
    prices = load_csv(RAW_DATA_DIR / "bdc_prices.csv")
    features = build_price_features(prices)

    save_csv(features, PROCESSED_DATA_DIR / "bdc_price_features.csv")

    print("Saved:")
    print(f"  {PROCESSED_DATA_DIR / 'bdc_price_features.csv'}")