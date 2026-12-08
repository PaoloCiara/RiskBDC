"""
viz/dashboard_app.py
────────────────────
BDC Credit Dislocation & Dividend Risk Engine — Dashboard

Run with:
  streamlit run viz/dashboard_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys
import json

# Allow imports from src/
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bdc_lab.config.settings import PROCESSED_DATA_DIR, RAW_DATA_DIR, MODELS_DIR
from bdc_lab.utils.io import load_csv

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BDC Risk Engine",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .metric-card {
        background: #1a1f2e;
        border: 1px solid #2d3748;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .risk-high    { color: #fc8181; font-weight: bold; }
    .risk-elevated{ color: #f6ad55; font-weight: bold; }
    .risk-moderate{ color: #faf089; font-weight: bold; }
    .risk-low     { color: #68d391; font-weight: bold; }
    h1, h2, h3 { color: #e2e8f0; }
    .stSelectbox label { color: #a0aec0; }
</style>
""", unsafe_allow_html=True)


# ── Data loaders (cached) ──────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def load_features():
    path = PROCESSED_DATA_DIR / "bdc_features.csv"
    if not path.exists():
        return None
    df = load_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df

@st.cache_data(ttl=3600)
def load_predictions():
    preds = {}
    for name, fname in [
        ("nav",      "nav_predictions.csv"),
        ("dividend", "dividend_predictions.csv"),
        ("discount", "discount_signals.csv"),
    ]:
        path = PROCESSED_DATA_DIR / fname
        if path.exists():
            preds[name] = load_csv(path)
    return preds

@st.cache_data(ttl=3600)
def load_model_metrics():
    path = MODELS_DIR / "model_metrics.json"
    return json.loads(path.read_text()) if path.exists() else None


def model_reliability():
    """Out-of-sample track record of each model vs its simple baseline."""
    metrics = load_model_metrics()
    if not metrics:
        return
    st.subheader("Model reliability (out-of-sample)")
    rows = []
    labels = {"nav": "NAV forecast", "dividend": "Dividend cut", "discount": "Discount signal"}
    for key, label in labels.items():
        m = metrics.get(key)
        if not m:
            continue
        primary = m.get("primary_metric") or ("auc" if m["task"] == "classification" else "spearman")
        best = m["models"][m["best_model"]].get(primary)
        base_name, base_val = max(
            ((n, b.get(primary)) for n, b in m["baselines"].items() if b.get(primary) is not None),
            key=lambda t: t[1], default=("—", None),
        )
        rows.append({
            "Model": label,
            "Metric": primary.upper() if primary != "spearman" else "Spearman",
            "Model score": None if best is None else round(best, 3),
            "Best baseline": base_name,
            "Baseline score": None if base_val is None else round(base_val, 3),
            "Edge?": "✅ yes" if m["beats_baseline"] else "❌ no",
            "Samples": m["n_out_of_fold"],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if any(not metrics[k]["beats_baseline"] for k in labels if k in metrics):
        st.caption(
            "Where a model shows no edge, NAV forecasts and discount signals fall back to the "
            "better baseline (see the `source` column). The dividend model is still shown — "
            f"treat it as a rough ranking. Trained {metrics.get('trained_at', '')}."
        )


@st.cache_data(ttl=3600)
def load_rates():
    path = RAW_DATA_DIR / "macro_rates.csv"
    if not path.exists():
        return None
    df = load_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ── Sidebar ────────────────────────────────────────────────────────────────

def sidebar():
    st.sidebar.markdown("## ⚙️ Controls")
    features = load_features()
    if features is None:
        st.sidebar.warning("Run `build_features.py` first")
        return None, None, None

    tickers = sorted(features["ticker"].unique().tolist())
    selected = st.sidebar.multiselect(
        "Select BDCs", tickers, default=tickers
    )
    date_min = features["date"].min().date()
    date_max = features["date"].max().date()
    date_range = st.sidebar.date_input(
        "Date range",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max,
    )
    start, end = (date_range[0], date_range[1]) if len(date_range) == 2 else (date_min, date_max)

    st.sidebar.markdown("---")
    if st.sidebar.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()
    st.sidebar.markdown("### 📁 Data Status")

    for label, fname in [
        ("Prices", "bdc_prices.csv"),
        ("Dividends", "bdc_dividends.csv"),
        ("Rates", "macro_rates.csv"),
        ("Features", "bdc_features.csv"),
        ("NAV Model", "nav_predictions.csv"),
        ("Div Model", "dividend_predictions.csv"),
        ("Discount Model", "discount_signals.csv"),
    ]:
        raw_path = RAW_DATA_DIR / fname
        proc_path = PROCESSED_DATA_DIR / fname
        model_path = MODELS_DIR / fname
        exists = raw_path.exists() or proc_path.exists() or model_path.exists()
        icon = "✅" if exists else "❌"
        st.sidebar.markdown(f"{icon} {label}")

    return features, selected, (pd.Timestamp(start), pd.Timestamp(end))


# ── Tab: Overview ──────────────────────────────────────────────────────────

def tab_overview(features, selected, date_range):
    st.header("📊 BDC Universe Overview")

    preds = load_predictions()

    if not preds:
        st.warning("No model predictions found. Run `python scripts/run_train.py` to generate them.")
    else:
        # Summary scorecard
        cols = st.columns(len(selected) if len(selected) <= 6 else 6)
        nav_df  = preds.get("nav")
        div_df  = preds.get("dividend")
        disc_df = preds.get("discount")

        for i, ticker in enumerate(selected[:6]):
            with cols[i]:
                nav_score  = nav_df[nav_df["ticker"] == ticker]["predicted_nav_change"].values[0]  if nav_df  is not None and ticker in nav_df["ticker"].values  else None
                div_prob   = div_df[div_df["ticker"] == ticker]["cut_probability"].values[0]        if div_df  is not None and ticker in div_df["ticker"].values  else None
                disc_signal = disc_df[disc_df["ticker"] == ticker]["alpha_signal"].values[0] if disc_df is not None and ticker in disc_df["ticker"].values else None

                cur_disc = disc_df[disc_df["ticker"] == ticker]["discount_to_nav"].values[0] if disc_df is not None and "discount_to_nav" in disc_df.columns and ticker in disc_df["ticker"].values else None

                st.markdown(f"**{ticker}**")
                if cur_disc is not None and pd.notna(cur_disc): st.metric("Price vs NAV", f"{cur_disc:+.1%}")
                if nav_score is not None and pd.notna(nav_score): st.metric("NAV Δ (fwd)", f"{nav_score:+.2%}")
                if div_prob  is not None: st.metric("Div Cut Prob", f"{div_prob:.1%}")
                if disc_signal is not None: st.metric("Discount signal", str(disc_signal))

        model_reliability()

    st.markdown("---")

    # Price chart
    close_col = "adj_close" if "adj_close" in features.columns else "close"
    df = features[
        (features["ticker"].isin(selected)) &
        (features["date"] >= date_range[0]) &
        (features["date"] <= date_range[1])
    ]

    fig = px.line(
        df, x="date", y=close_col, color="ticker",
        title="Price History — All Selected BDCs",
        template="plotly_dark",
        labels={close_col: "Price ($)", "date": ""},
    )
    fig.update_layout(legend_title="Ticker", height=400)
    st.plotly_chart(fig, width="stretch")

    # Volatility comparison
    vol_latest = (
        df.groupby("ticker")["rolling_vol_21d"]
        .last()
        .reset_index()
        .sort_values("rolling_vol_21d", ascending=False)
    )
    fig2 = px.bar(
        vol_latest, x="ticker", y="rolling_vol_21d",
        title="Current 21-Day Rolling Volatility",
        template="plotly_dark",
        color="rolling_vol_21d",
        color_continuous_scale="RdYlGn_r",
        labels={"rolling_vol_21d": "Volatility", "ticker": ""},
    )
    fig2.update_layout(showlegend=False, height=320)
    st.plotly_chart(fig2, width="stretch")


# ── Tab: Dividend Risk ─────────────────────────────────────────────────────

def tab_dividend(features, selected, date_range):
    st.header("💰 Dividend Risk Monitor")

    preds = load_predictions()
    div_df = preds.get("dividend")

    if div_df is not None:
        st.subheader("Dividend Cut Probability — Current Scores")
        display = div_df[div_df["ticker"].isin(selected)].copy()
        display["cut_probability"] = (display["cut_probability"] * 100).round(1)
        display = display.sort_values("cut_probability", ascending=False)

        fig = px.bar(
            display, x="ticker", y="cut_probability",
            color="cut_probability",
            color_continuous_scale="RdYlGn_r",
            range_color=[0, 60],
            title="Dividend Cut Probability (%)",
            template="plotly_dark",
            labels={"cut_probability": "Cut Probability (%)", "ticker": ""},
        )
        fig.add_hline(y=35, line_dash="dash", line_color="orange",
                      annotation_text="Elevated threshold (35%)")
        fig.update_layout(height=360, showlegend=False)
        st.plotly_chart(fig, width="stretch")

        st.dataframe(
            display[["ticker", "cut_probability", "div_risk_label"]]
            .rename(columns={"cut_probability": "Cut Prob (%)",
                             "div_risk_label": "Risk Label"}),
            width="stretch",
        )
    else:
        st.info("Train the dividend model to see predictions.")

    st.markdown("---")
    st.subheader("Dividend Yield History")

    df = features[
        (features["ticker"].isin(selected)) &
        (features["date"] >= date_range[0]) &
        (features["date"] <= date_range[1])
    ]
    if "trailing_div_yield" in df.columns:
        fig3 = px.line(
            df.dropna(subset=["trailing_div_yield"]),
            x="date", y="trailing_div_yield", color="ticker",
            title="Trailing 12-Month Dividend Yield",
            template="plotly_dark",
            labels={"trailing_div_yield": "Yield", "date": ""},
        )
        fig3.update_layout(height=360, yaxis_tickformat=".1%")
        st.plotly_chart(fig3, width="stretch")


# ── Tab: NAV & Discount ────────────────────────────────────────────────────

def tab_nav(features, selected, date_range):
    st.header("📉 NAV & Discount-to-NAV")

    preds = load_predictions()
    nav_df  = preds.get("nav")
    disc_df = preds.get("discount")

    col1, col2 = st.columns(2)

    with col1:
        if nav_df is not None:
            st.subheader("NAV Change Forecast")
            display = nav_df[nav_df["ticker"].isin(selected)].copy()
            display["predicted_nav_change"] = display["predicted_nav_change"] * 100
            display = display.sort_values("predicted_nav_change")
            fig = px.bar(
                display, x="ticker", y="predicted_nav_change",
                color="predicted_nav_change",
                color_continuous_scale="RdYlGn",
                title="Predicted NAV Change — Next Quarter (%)",
                template="plotly_dark",
                labels={"predicted_nav_change": "Predicted NAV Δ (%)", "ticker": ""},
            )
            fig.update_layout(height=360, showlegend=False)
            st.plotly_chart(fig, width="stretch")

    with col2:
        if disc_df is not None:
            st.subheader("Discount Alpha Signals")
            display2 = disc_df[disc_df["ticker"].isin(selected)].copy()
            if "discount_zscore" in display2.columns:
                display2 = display2.sort_values("discount_zscore")
                fig2 = px.bar(
                    display2, x="ticker", y="discount_zscore",
                    color="discount_zscore",
                    color_continuous_scale="RdYlGn",
                    title="Discount Z-Score (negative = trading cheap)",
                    template="plotly_dark",
                    labels={"discount_zscore": "Z-Score", "ticker": ""},
                )
                fig2.add_hline(y=-1.5, line_dash="dash", line_color="green",
                               annotation_text="Potential long zone")
                fig2.update_layout(height=360, showlegend=False)
                st.plotly_chart(fig2, width="stretch")

    st.markdown("---")

    df = features[
        (features["ticker"].isin(selected)) &
        (features["date"] >= date_range[0]) &
        (features["date"] <= date_range[1])
    ]

    # Premium / discount to the latest filed SEC NAV
    if "discount_to_nav" in df.columns:
        fig3 = px.line(
            df.dropna(subset=["discount_to_nav"]),
            x="date", y="discount_to_nav", color="ticker",
            title="Premium / Discount to Reported NAV (latest SEC filing)",
            template="plotly_dark",
            labels={"discount_to_nav": "Price / NAV − 1", "date": ""},
        )
        fig3.add_hline(y=0, line_dash="dot", line_color="#a0aec0")
        fig3.update_layout(height=380, yaxis_tickformat=".0%")
        st.plotly_chart(fig3, width="stretch")
        st.caption(
            "NAV is joined from the date each 10-Q/10-K was filed (no look-ahead). "
            "Gaps mean no quarterly NAV was available in XBRL (mostly pre-2022)."
        )

    # Reported NAV per share history
    if "nav_per_share" in df.columns:
        nav_hist = (
            df.dropna(subset=["nav_date"])
            .drop_duplicates(subset=["ticker", "nav_date"])
        )
        fig4 = px.line(
            nav_hist, x="nav_date", y="nav_per_share", color="ticker",
            markers=True, title="Reported NAV per Share (quarter-end)",
            template="plotly_dark",
            labels={"nav_per_share": "NAV / share ($)", "nav_date": ""},
        )
        fig4.update_layout(height=380)
        st.plotly_chart(fig4, width="stretch")


# ── Tab: Macro Environment ─────────────────────────────────────────────────

def tab_macro(features, selected, date_range):
    st.header("🌐 Macro Environment")

    rates = load_rates()
    if rates is None:
        st.warning("Run `python scripts/ingest_rates.py` first.")
        return

    rate_filtered = rates[
        (rates["date"] >= date_range[0]) &
        (rates["date"] <= date_range[1])
    ]

    col1, col2 = st.columns(2)

    with col1:
        rates_pivot = rate_filtered.pivot_table(
            index="date", columns="series_name", values="value"
        ).reset_index()

        fig = go.Figure()
        for col in ["sofr", "fed_funds", "10y_treasury", "2y_treasury"]:
            if col in rates_pivot.columns:
                fig.add_trace(go.Scatter(
                    x=rates_pivot["date"],
                    y=rates_pivot[col],
                    name=col.replace("_", " ").title(),
                    mode="lines",
                ))
        fig.update_layout(
            title="Interest Rates",
            template="plotly_dark",
            height=360,
            yaxis_title="Rate (%)",
        )
        st.plotly_chart(fig, width="stretch")

    with col2:
        fig2 = go.Figure()
        for col in ["hy_spread", "ig_spread"]:
            if col in rates_pivot.columns:
                fig2.add_trace(go.Scatter(
                    x=rates_pivot["date"],
                    y=rates_pivot[col],
                    name=col.replace("_", " ").upper(),
                    mode="lines",
                ))
        fig2.update_layout(
            title="Credit Spreads (OAS)",
            template="plotly_dark",
            height=360,
            yaxis_title="Spread (bps)",
        )
        st.plotly_chart(fig2, width="stretch")

    # Yield curve spread
    if "yield_curve_spread" in rate_filtered.columns or True:
        df_macro = features[
            (features["ticker"] == selected[0]) &
            (features["date"] >= date_range[0]) &
            (features["date"] <= date_range[1])
        ]
        if "yield_curve_spread" in df_macro.columns:
            fig3 = px.area(
                df_macro.dropna(subset=["yield_curve_spread"]),
                x="date", y="yield_curve_spread",
                title="Yield Curve Spread (10Y - 2Y) — Inversion = Credit Stress",
                template="plotly_dark",
                labels={"yield_curve_spread": "Spread (%)", "date": ""},
            )
            fig3.add_hline(y=0, line_color="red", line_dash="dash")
            fig3.update_layout(height=300)
            st.plotly_chart(fig3, width="stretch")


# ── Tab: Single BDC Deep Dive ──────────────────────────────────────────────

def tab_deep_dive(features, selected, date_range):
    st.header("🔍 Single BDC Deep Dive")

    ticker = st.selectbox("Select BDC", selected)
    df = features[
        (features["ticker"] == ticker) &
        (features["date"] >= date_range[0]) &
        (features["date"] <= date_range[1])
    ].copy()

    close_col = "adj_close" if "adj_close" in df.columns else "close"

    # Price + vol subplots
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        subplot_titles=("Price & Moving Averages", "21-Day Volatility", "Drawdown from 52W High"),
        vertical_spacing=0.08,
    )

    fig.add_trace(go.Scatter(x=df["date"], y=df[close_col], name="Price",
                             line=dict(color="#63b3ed")), row=1, col=1)
    if "nav_per_share" in df.columns:
        # Raw close vs NAV (adj_close would distort the comparison)
        fig.add_trace(go.Scatter(x=df["date"], y=df["close"], name="Close (unadjusted)",
                                 line=dict(color="#90cdf4", width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df["date"], y=df["nav_per_share"], name="Reported NAV",
                                 line=dict(color="#68d391", shape="hv")), row=1, col=1)
    if "price_ma_20" in df.columns:
        fig.add_trace(go.Scatter(x=df["date"], y=df["price_ma_20"], name="MA20",
                                 line=dict(color="#f6ad55", dash="dot")), row=1, col=1)
    if "price_ma_60" in df.columns:
        fig.add_trace(go.Scatter(x=df["date"], y=df["price_ma_60"], name="MA60",
                                 line=dict(color="#fc8181", dash="dot")), row=1, col=1)

    if "rolling_vol_21d" in df.columns:
        fig.add_trace(go.Scatter(x=df["date"], y=df["rolling_vol_21d"],
                                 fill="tozeroy", name="Volatility",
                                 line=dict(color="#9f7aea")), row=2, col=1)

    if "drawdown_252d" in df.columns:
        fig.add_trace(go.Scatter(x=df["date"], y=df["drawdown_252d"],
                                 fill="tozeroy", name="Drawdown",
                                 line=dict(color="#fc8181")), row=3, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=700,
        showlegend=True,
        title=f"{ticker} — Technical Overview",
    )
    st.plotly_chart(fig, width="stretch")

    # Stats table
    st.subheader(f"{ticker} — Latest Metrics")
    latest = df.sort_values("date").tail(1)
    metric_cols = [close_col, "nav_per_share", "nav_date", "discount_to_nav",
                   "nav_change_1q", "nii_div_coverage",
                   "daily_return", "rolling_vol_21d",
                   "drawdown_252d", "trailing_div_yield",
                   "div_growth_1q", "sofr", "hy_spread"]
    display_cols = [c for c in metric_cols if c in latest.columns]
    st.dataframe(
        # Mixed types (dates + numbers) in one column → render as text
        latest[display_cols].T.rename(columns={latest.index[-1]: "Value"}).astype(str),
        width="stretch",
    )


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    st.title("📊 BDC Credit Dislocation & Dividend Risk Engine")
    st.markdown(
        "Real-time analytics for the BDC universe — NAV prediction, "
        "dividend cut probability, and discount-to-NAV alpha signals."
    )

    result = sidebar()
    if result[0] is None:
        st.error("Features not found. Run the pipeline first.")
        st.code(
            "python scripts/ingest_prices.py\n"
            "python scripts/ingest_rates.py\n"
            "python scripts/build_features.py\n"
            "python scripts/run_train.py"
        )
        return

    features, selected, date_range = result

    if not selected:
        st.warning("Select at least one BDC from the sidebar.")
        return

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview",
        "💰 Dividend Risk",
        "📉 NAV & Discount",
        "🌐 Macro",
        "🔍 Deep Dive",
    ])

    with tab1: tab_overview(features, selected, date_range)
    with tab2: tab_dividend(features, selected, date_range)
    with tab3: tab_nav(features, selected, date_range)
    with tab4: tab_macro(features, selected, date_range)
    with tab5: tab_deep_dive(features, selected, date_range)


if __name__ == "__main__":
    main()