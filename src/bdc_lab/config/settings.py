from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

BDC_TICKERS = [
    "ARCC",  # Ares Capital
    "FSK",   # FS KKR Capital
    "GBDC",  # Golub Capital BDC
    "ORCC",  # Blue Owl Capital / Owl Rock
    "OBDC",  # Blue Owl Capital Corp
    "BXSL",  # Blackstone Secured Lending
    "MAIN",  # Main Street Capital
    "PSEC",  # Prospect Capital
    "CSWC",  # Capital Southwest
    "TCPC",  # BlackRock TCP Capital
]

RATE_SERIES = {
    "sofr": "SOFR",
    "fed_funds": "FEDFUNDS",
    "10y_treasury": "DGS10",
    "2y_treasury": "DGS2",
}