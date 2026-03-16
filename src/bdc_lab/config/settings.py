"""
bdc_lab/config/settings.py
Central configuration for the BDC analytics platform.
"""

from pathlib import Path

# ── Path resolution ────────────────────────────────────────────────────────────
# Walk up from this file: config/ -> bdc_lab/ -> src/ -> project root
# Using a named anchor makes this robust regardless of how deep the file sits.
_THIS_FILE = Path(__file__).resolve()

def _find_project_root(anchor: str = "pyproject.toml") -> Path:
    """Walk up the directory tree until we find the project root anchor file."""
    for parent in _THIS_FILE.parents:
        if (parent / anchor).exists():
            return parent
    # Fallback: 3 levels up from this file (original behaviour)
    return _THIS_FILE.parents[3]

PROJECT_ROOT     = _find_project_root()
DATA_DIR         = PROJECT_ROOT / "data"
RAW_DATA_DIR     = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Create directories on import so scripts never have to worry about it
for _d in (RAW_DATA_DIR, INTERIM_DATA_DIR, PROCESSED_DATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ── BDC Universe ───────────────────────────────────────────────────────────────
# ORCC removed — delisted after Blue Owl merger.
# Added: PFLT (floating-rate focus), HTGC (tech/growth lending), BLUE (Blue Owl
# Capital successor), which together add rate-sensitivity and sector diversity.
BDC_TICKERS: list[str] = [
    "ARCC",   # Ares Capital — largest BDC, liquid, 15+ yr history
    "FSK",    # FS KKR Capital — second-largest by AUM
    "GBDC",   # Golub Capital BDC — senior-secured focus
    "OBDC",   # Blue Owl Capital Corp (formerly Owl Rock) — direct lending
    "BXSL",   # Blackstone Secured Lending — first-lien heavy
    "MAIN",   # Main Street Capital — lower-middle market, monthly dividend
    "PSEC",   # Prospect Capital — long history, useful for backtesting
    "CSWC",   # Capital Southwest — small/mid-cap focus
    "TCPC",   # BlackRock TCP Capital — technology / specialty lending
    "PFLT",   # PennantPark Floating Rate — maximises floating rate signal
    "HTGC",   # Hercules Capital — venture/growth lending, different risk profile
    "BLUE",   # Blue Owl Capital Inc. — asset-light manager, NAV-premium name
]

# ── FRED Macro Series ──────────────────────────────────────────────────────────
# These feed the rate-sensitivity and macro features used in all three models.
RATE_SERIES: dict[str, str] = {
    "sofr":          "SOFR",      # Secured Overnight Financing Rate
    "fed_funds":     "FEDFUNDS",  # Effective Federal Funds Rate
    "10y_treasury":  "DGS10",     # 10-Year Treasury Constant Maturity
    "2y_treasury":   "DGS2",      # 2-Year Treasury Constant Maturity
    "hy_spread":     "BAMLH0A0HYM2EY",  # ICE BofA US High Yield OAS
    "ig_spread":     "BAMLC0A0CM",      # ICE BofA US Corp IG OAS
}

# ── Data ingestion defaults ────────────────────────────────────────────────────
PRICE_START_DATE = "2015-01-01"   # Far enough back for 252-day rolling features