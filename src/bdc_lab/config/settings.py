from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
PROJECT_ROOT       = Path(__file__).resolve().parents[3]
DATA_DIR           = PROJECT_ROOT / "data"
RAW_DATA_DIR       = DATA_DIR / "raw"
INTERIM_DATA_DIR   = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR         = PROJECT_ROOT / "models"

for d in [RAW_DATA_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── BDC Universe ───────────────────────────────────────────────────────────
# 12-ticker universe: diversified by size, manager, strategy, and rate sensitivity
BDC_TICKERS = [
    "ARCC",   # Ares Capital — largest BDC, anchor position
    "FSK",    # FS KKR Capital — large, sponsor-backed
    "GBDC",   # Golub Capital BDC — conservative, senior secured
    "OBDC",   # Blue Owl Capital Corp — 2nd largest, successor to ORCC
    "BXSL",   # Blackstone Secured Lending — Blackstone-backed, high quality
    "MAIN",   # Main Street Capital — internally managed, monthly dividend payer
    "PSEC",   # Prospect Capital — high yield, more volatile (good signal diversity)
    "CSWC",   # Capital Southwest — growth-oriented, smaller cap
    "TCPC",   # BlackRock TCP Capital — rate-sensitive, legacy name
    "PFLT",   # PennantPark Floating Rate — 97% floating rate, ideal for rate models
    "HTGC",   # Hercules Capital — tech/venture BDC, distinct risk profile
    "TSLX",   # Sixth Street Specialty Lending — complex credit, strong underwriting
]

# ── FRED Macro Series ──────────────────────────────────────────────────────
RATE_SERIES = {
    "sofr":          "SOFR",           # Secured Overnight Financing Rate
    "fed_funds":     "FEDFUNDS",       # Federal Funds Effective Rate
    "10y_treasury":  "DGS10",          # 10-Year Treasury Constant Maturity
    "2y_treasury":   "DGS2",           # 2-Year Treasury Constant Maturity
    "hy_spread":     "BAMLH0A0HYM2EY", # ICE BofA High Yield OAS
    "ig_spread":     "BAMLC0A0CM",     # ICE BofA Investment Grade OAS
}

# ── Model Config ───────────────────────────────────────────────────────────
PRICE_START_DATE = "2015-01-01"   # Far enough back for 252-day rolling features
RANDOM_STATE   = 42
TEST_SIZE      = 0.2
ROLLING_VOL    = 21    # days
ROLLING_MA_SHORT = 20  # days
ROLLING_MA_LONG  = 60  # days
DRAWDOWN_WINDOW  = 252 # trading days (~1 year)