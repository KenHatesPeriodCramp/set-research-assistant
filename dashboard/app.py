"""
SET Research Assistant — Streamlit Dashboard
Run with:  streamlit run dashboard/app.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── make sure project root is on path ────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from data.scraper import (
    fetch_all_news, fetch_fundamentals, fetch_prices, get_announcements_from_db,
    get_fundamentals_from_db, get_prices_from_db, init_db, LIQUID_UNIVERSE,
)
from screener.engine import run_screener
from ai.news_analyst import analyze_deep, filter_by_sentiment

CONFIG_PATH = ROOT / "config.json"
UNIVERSE_PATH = ROOT / "universe.json"

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SET Research Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── load universe ─────────────────────────────────────────────────────────────
@st.cache_data
def load_universe() -> dict:
    return json.loads(UNIVERSE_PATH.read_text())

universe = load_universe()
SECTORS  = list(universe["sectors"].keys())
HOLDINGS = universe.get("holdings", [])


# ── helpers ───────────────────────────────────────────────────────────────────

def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())

def save_config(cfg: dict):
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))

def sentiment_badge(s: str) -> str:
    return {"bullish": "🟢 Bullish", "bearish": "🔴 Bearish", "neutral": "🟡 Neutral"}.get(s, s)

def fmt_cap(v) -> str:
    if v is None:
        return "N/A"
    if v >= 1e12:
        return f"{v/1e12:.1f}T"
    if v >= 1e9:
        return f"{v/1e9:.1f}B"
    return f"{v/1e6:.0f}M"


# ── sidebar — factor panel ────────────────────────────────────────────────────
st.sidebar.title("📊 SET Research Assistant")
st.sidebar.markdown("---")

cfg = load_config()
tc  = cfg["factors"]["technical"]
fc  = cfg["factors"]["fundamental"]
ac  = cfg["factors"]["ai_news"]

st.sidebar.subheader("📈 Technical Factors")

# Volume Spike
vol_on  = st.sidebar.checkbox("Volume Spike", value=tc["volume_spike"]["enabled"])
vol_mul = st.sidebar.slider("Spike multiplier (× avg)", 1.5, 8.0,
                             float(tc["volume_spike"]["multiplier"]), 0.5,
                             disabled=not vol_on)

# Price Breakout
brk_on  = st.sidebar.checkbox("Price Breakout (near 52w high)",
                               value=tc["price_breakout"]["enabled"])
brk_pct = st.sidebar.slider("Within % of 52w high", 0.5, 15.0,
                              float(tc["price_breakout"]["threshold_pct"]), 0.5,
                              disabled=not brk_on)

# MA Crossover
ma_on   = st.sidebar.checkbox("MA Crossover (EMA fast > slow)",
                               value=tc["ma_crossover"]["enabled"])
ma_fast = st.sidebar.selectbox("Fast EMA", [10, 20, 50],
                                index=[10, 20, 50].index(tc["ma_crossover"]["fast"]),
                                disabled=not ma_on)
ma_slow = st.sidebar.selectbox("Slow EMA", [50, 100, 200],
                                index=[50, 100, 200].index(tc["ma_crossover"]["slow"]),
                                disabled=not ma_on)

# MACD
macd_on = st.sidebar.checkbox("MACD Bullish Cross", value=tc["macd"]["enabled"])

# Bollinger Squeeze
bb_on   = st.sidebar.checkbox("Bollinger Band Breakout",
                               value=tc["bollinger_squeeze"]["enabled"])

st.sidebar.markdown("---")
st.sidebar.subheader("📋 Fundamental Factors")

pe_on  = st.sidebar.checkbox("P/E Ratio filter", value=fc["pe_ratio"]["enabled"])
pe_max = st.sidebar.slider("Max P/E", 5.0, 50.0,
                            float(fc["pe_ratio"]["max"]), 1.0, disabled=not pe_on)

pbv_on  = st.sidebar.checkbox("P/BV Ratio filter", value=fc["pbv_ratio"]["enabled"])
pbv_max = st.sidebar.slider("Max P/BV", 0.5, 5.0,
                             float(fc["pbv_ratio"]["max"]), 0.1, disabled=not pbv_on)

div_on  = st.sidebar.checkbox("Dividend Yield filter",
                               value=fc["dividend_yield"]["enabled"])
div_min = st.sidebar.slider("Min Dividend Yield %", 1.0, 10.0,
                             float(fc["dividend_yield"]["min_pct"]), 0.5,
                             disabled=not div_on)

mcap_on   = st.sidebar.checkbox("Market Cap filter",
                                 value=fc["market_cap"]["enabled"])
mcap_tier = st.sidebar.selectbox("Cap tier", ["all", "large", "mid", "small"],
                                  index=["all", "large", "mid", "small"].index(
                                      fc["market_cap"]["tier"]),
                                  disabled=not mcap_on)

sector_on  = st.sidebar.checkbox("Sector filter",
                                  value=fc["sector_filter"]["enabled"])
sector_sel = st.sidebar.multiselect("Sectors", SECTORS,
                                     default=fc["sector_filter"]["sectors"],
                                     disabled=not sector_on)

st.sidebar.markdown("---")
st.sidebar.subheader("🤖 AI News Layer")

ai_on       = st.sidebar.checkbox("Enable AI news analysis",
                                   value=bool(ac["sentiment_filter"]["enabled"] or
                                              ac["material_announcements"]["enabled"]))
ai_mode     = st.sidebar.radio("Sentiment filter",
                                ["bullish_only", "all", "flag_negative"],
                                index=["bullish_only", "all", "flag_negative"].index(
                                    ac["sentiment_filter"]["mode"]),
                                disabled=not ai_on)
ai_material = st.sidebar.checkbox("Flag material announcements",
                                   value=ac["material_announcements"]["enabled"],
                                   disabled=not ai_on)

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Settings")

min_factors = st.sidebar.slider("Min factors matched", 1, 5,
                                 cfg["output"]["min_factors_matched"])
lookback    = st.sidebar.slider("Lookback days", 1, 30,
                                 cfg["lookback_days"])

universe_choice = st.sidebar.selectbox(
    "Stock universe",
    ["Liquid (top ~60)", "All sectors", "My Holdings only"],
)

# ── save & run buttons ────────────────────────────────────────────────────────
st.sidebar.markdown("---")
col_save, col_run = st.sidebar.columns(2)
save_clicked = col_save.button("💾 Save Factors")
run_clicked  = col_run.button("▶ Run Screener", type="primary")

if save_clicked:
    cfg["lookback_days"] = lookback
    cfg["factors"]["technical"]["volume_spike"].update(
        {"enabled": vol_on, "multiplier": vol_mul})
    cfg["factors"]["technical"]["price_breakout"].update(
        {"enabled": brk_on, "threshold_pct": brk_pct})
    cfg["factors"]["technical"]["ma_crossover"].update(
        {"enabled": ma_on, "fast": ma_fast, "slow": ma_slow})
    cfg["factors"]["technical"]["macd"]["enabled"]             = macd_on
    cfg["factors"]["technical"]["bollinger_squeeze"]["enabled"] = bb_on
    cfg["factors"]["fundamental"]["pe_ratio"].update(
        {"enabled": pe_on, "max": pe_max})
    cfg["factors"]["fundamental"]["pbv_ratio"].update(
        {"enabled": pbv_on, "max": pbv_max})
    cfg["factors"]["fundamental"]["dividend_yield"].update(
        {"enabled": div_on, "min_pct": div_min})
    cfg["factors"]["fundamental"]["market_cap"].update(
        {"enabled": mcap_on, "tier": mcap_tier})
    cfg["factors"]["fundamental"]["sector_filter"].update(
        {"enabled": sector_on, "sectors": sector_sel})
    cfg["factors"]["ai_news"]["sentiment_filter"].update(
        {"enabled": ai_on, "mode": ai_mode})
    cfg["factors"]["ai_news"]["material_announcements"]["enabled"] = ai_material
    cfg["output"]["min_factors_matched"] = min_factors
    save_config(cfg)
    st.sidebar.success("Factors saved.")


# ── main area ─────────────────────────────────────────────────────────────────
st.title("📊 SET Research Assistant")
st.caption(f"Last run: {st.session_state.get('last_run', 'never')} | "
           f"Lookback: {lookback} days | Min factors: {min_factors}")

tab_results, tab_history, tab_lookup, tab_holdings = st.tabs(
    ["🔍 Screener Results", "📅 2-Week History", "🧪 Stock Lookup", "💼 My Holdings"]
)

# ── Tab 1: Screener Results ───────────────────────────────────────────────────
with tab_results:
    if run_clicked:
        # Determine universe
        if universe_choice == "My Holdings only":
            syms = HOLDINGS
        elif universe_choice == "All sectors":
            syms = [t for s in universe["sectors"].values() for t in s["tickers"]]
        else:
            syms = LIQUID_UNIVERSE

        with st.spinner(f"Fetching price data for {len(syms)} stocks..."):
            init_db()
            price_data = fetch_prices(syms, days=400)

        with st.spinner("Fetching fundamentals..."):
            fundamentals = fetch_fundamentals(syms)

        with st.spinner("Running screener..."):
            # Temporarily write updated config to disk before running
            cfg["lookback_days"] = lookback
            cfg["output"]["min_factors_matched"] = min_factors
            save_config(cfg)
            raw_results = run_screener(syms, price_data, fundamentals)

        if ai_on and raw_results:
            with st.spinner("Fetching news + AI analysis..."):
                news_db = fetch_all_news([r["symbol"] for r in raw_results], days=14)
                results = filter_by_sentiment(raw_results, news_db, ai_mode)
        else:
            results = raw_results
            for r in results:
                r.setdefault("sentiment", "neutral")
                r.setdefault("ai_summary", "")

        st.session_state["screener_results"] = results
        st.session_state["last_run"]         = datetime.now().strftime("%Y-%m-%d %H:%M")
        st.success(f"Found {len(results)} stocks matching ≥{min_factors} factors "
                   f"in the past {lookback} days.")

    results = st.session_state.get("screener_results", [])
    if results:
        rows = []
        for r in results:
            factor_names = list(r.get("factor_detail", {}).keys())
            rows.append({
                "Ticker":       r["symbol"],
                "Factors":      r["factors_matched"],
                "Signals":      " | ".join(factor_names),
                "Price (THB)":  f"{r.get('latest_close', 'N/A'):.2f}" if r.get("latest_close") else "N/A",
                "P/E":          f"{r.get('pe_ratio', 'N/A'):.1f}" if r.get("pe_ratio") else "N/A",
                "Sector":       r.get("sector", "N/A"),
                "Sentiment":    sentiment_badge(r.get("sentiment", "neutral")),
                "AI Summary":   r.get("ai_summary", "")[:120],
            })

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True,
                     column_config={
                         "Factors": st.column_config.ProgressColumn(
                             min_value=0, max_value=5, format="%d"),
                     })

        # Expandable detail per stock
        st.markdown("#### Factor Details")
        for r in results[:10]:
            with st.expander(f"{r['symbol']} — {r['factors_matched']} factors matched"):
                col1, col2 = st.columns(2)
                col1.markdown("**Technical Triggers:**")
                for factor, dates in r.get("factor_detail", {}).items():
                    col1.write(f"• {factor}: {', '.join(dates) if isinstance(dates, list) else dates}")
                col2.markdown("**Fundamentals:**")
                col2.write(f"P/E: {r.get('pe_ratio', 'N/A')}")
                col2.write(f"Sector: {r.get('sector', 'N/A')}")
                col2.write(f"Market Cap: {fmt_cap(r.get('market_cap'))}")
                if r.get("ai_summary"):
                    st.info(f"AI: {r['ai_summary']}")
                if r.get("key_events"):
                    st.success("Key events: " + " | ".join(r["key_events"]))
                if r.get("red_flags"):
                    st.warning("Red flags: " + " | ".join(r["red_flags"]))
    else:
        st.info("Press **▶ Run Screener** to find matching stocks.")


# ── Tab 2: 2-Week History ─────────────────────────────────────────────────────
with tab_history:
    st.subheader("Stocks that triggered your criteria in the past 2 weeks")
    results = st.session_state.get("screener_results", [])
    if results:
        # Build a heatmap: stocks × trigger dates
        all_dates: set[str] = set()
        for r in results:
            for factor, dates in r.get("factor_detail", {}).items():
                if isinstance(dates, list):
                    all_dates.update(d for d in dates if d != "current")

        sorted_dates = sorted(all_dates, reverse=True)
        if sorted_dates:
            heat_rows = []
            for r in results:
                row = {"Ticker": r["symbol"]}
                triggered_dates: set[str] = set()
                for dates in r.get("factor_detail", {}).values():
                    if isinstance(dates, list):
                        triggered_dates.update(d for d in dates if d != "current")
                for d in sorted_dates:
                    row[d] = "✅" if d in triggered_dates else ""
                heat_rows.append(row)

            heat_df = pd.DataFrame(heat_rows).set_index("Ticker")
            st.dataframe(heat_df, use_container_width=True)
            st.caption("✅ = at least one technical factor triggered on that date")
        else:
            st.write("No date-based trigger data available (only fundamental matches).")

        # Timeline chart
        if all_dates:
            st.subheader("Trigger frequency over time")
            date_counts: dict[str, int] = {}
            for r in results:
                for dates in r.get("factor_detail", {}).values():
                    if isinstance(dates, list):
                        for d in dates:
                            if d != "current":
                                date_counts[d] = date_counts.get(d, 0) + 1

            dc = pd.Series(date_counts).sort_index()
            fig = go.Figure(go.Bar(x=dc.index, y=dc.values,
                                   marker_color="steelblue"))
            fig.update_layout(title="Number of trigger events per day",
                              xaxis_title="Date", yaxis_title="Count",
                              height=300)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run the screener first to see historical triggers.")


# ── Tab 3: Stock Lookup ───────────────────────────────────────────────────────
with tab_lookup:
    st.subheader("Deep-dive any SET stock")
    col_sym, col_btn = st.columns([3, 1])
    lookup_sym = col_sym.text_input("Enter SET ticker (e.g. BDMS, PTT, KCE)").upper().strip()
    analyze_btn = col_btn.button("🔬 Deep Analyze", type="primary")

    if analyze_btn and lookup_sym:
        with st.spinner(f"Fetching data for {lookup_sym}..."):
            prices_1 = fetch_prices([lookup_sym], days=400)
            fund_1   = fetch_fundamentals([lookup_sym])
            news_1   = fetch_all_news([lookup_sym], days=14)
            df1      = prices_1.get(lookup_sym, pd.DataFrame())

        if not df1.empty:
            # Price chart
            fig = go.Figure(data=[
                go.Candlestick(
                    x=df1.index[-90:],
                    open=df1["open"].iloc[-90:],
                    high=df1["high"].iloc[-90:],
                    low=df1["low"].iloc[-90:],
                    close=df1["close"].iloc[-90:],
                )
            ])
            fig.update_layout(title=f"{lookup_sym} — Last 90 Days",
                              xaxis_title="Date", yaxis_title="Price (THB)",
                              height=350, xaxis_rangeslider_visible=False)
            st.plotly_chart(fig, use_container_width=True)

            # Run screener for this single stock
            raw = run_screener([lookup_sym], prices_1, fund_1)
            factor_detail = raw[0]["factor_detail"] if raw else {}

            # Find sector
            sym_sector = "Unknown"
            for sec_key, sec_val in universe["sectors"].items():
                if lookup_sym in sec_val["tickers"]:
                    sym_sector = f"{sec_key} — {sec_val['name']}"
                    break

        with st.spinner("Running deep AI analysis (Opus 4.6)..."):
            deep = analyze_deep(
                symbol=lookup_sym,
                sector=sym_sector,
                announcements=news_1.get(lookup_sym, []),
                fundamentals=fund_1.get(lookup_sym, {}),
                factor_detail=factor_detail if not df1.empty else {}
            )

        # Display research card
        st.markdown(f"### Research Card — {lookup_sym}")
        cols = st.columns(4)
        cols[0].metric("Sentiment",    sentiment_badge(deep.get("sentiment", "neutral")))
        cols[1].metric("Conviction",   f"{deep.get('conviction_score', 0)}/17")
        cols[2].metric("Catalyst",     f"{deep.get('catalyst_score', 0)}/9")
        cols[3].metric("Position Size", deep.get("position_size_pct", "0%"))

        st.info(deep.get("summary", ""))

        col_l, col_r = st.columns(2)
        col_l.markdown(f"**Growth Category:** {deep.get('growth_category','?')} — "
                       f"{deep.get('growth_category_reason','')}")
        col_l.markdown(f"**Macro fit:** {deep.get('macro_fit','')}")
        col_l.markdown(f"**Primary catalyst:** {deep.get('primary_catalyst','')}")
        col_l.markdown(f"**Entry note:** {deep.get('entry_note','')}")
        col_l.markdown(f"**Stop-loss:** {deep.get('stop_loss_note','')}")

        if deep.get("filters_passed"):
            col_r.success("Filters passed: " + " | ".join(deep["filters_passed"]))
        if deep.get("filters_failed"):
            col_r.warning("Filters failed: " + " | ".join(deep["filters_failed"]))
        if deep.get("key_events"):
            col_r.markdown("**Key events:**")
            for ev in deep["key_events"]:
                col_r.write(f"• {ev}")
        if deep.get("red_flags"):
            col_r.error("Red flags: " + " | ".join(deep["red_flags"]))

        # Raw news
        if news_1.get(lookup_sym):
            with st.expander("Recent news"):
                for item in news_1[lookup_sym][:8]:
                    st.write(f"**[{item['date']}]** {item['headline']}")
                    if item.get("content"):
                        st.caption(item["content"][:200])


# ── Tab 4: My Holdings ────────────────────────────────────────────────────────
with tab_holdings:
    st.subheader("My Holdings")
    st.caption("UVAN, SMO, NER, BTG, CBG, SAPPE, FM, KTC, BDMS, SKR, BEC, PSL, RCL, KCE")

    if st.button("Refresh Holdings Data"):
        with st.spinner("Fetching holdings data..."):
            h_prices = fetch_prices(HOLDINGS, days=60)
            h_fund   = fetch_fundamentals(HOLDINGS)
            h_news   = fetch_all_news(HOLDINGS, days=7)
            h_raw    = run_screener(HOLDINGS, h_prices, h_fund)
        st.session_state["holdings_data"] = {
            "prices": {s: df.to_dict() for s, df in h_prices.items() if not df.empty},
            "fund":   h_fund,
            "screen": h_raw,
        }

    h_data = st.session_state.get("holdings_data", {})
    h_screen = h_data.get("screen", [])
    h_fund   = h_data.get("fund", {})

    rows = []
    for sym in HOLDINGS:
        fund = h_fund.get(sym, {})
        match = next((r for r in h_screen if r["symbol"] == sym), {})
        rows.append({
            "Ticker":    sym,
            "P/E":       f"{fund.get('pe_ratio', 'N/A'):.1f}" if fund.get("pe_ratio") else "N/A",
            "P/BV":      f"{fund.get('pbv_ratio', 'N/A'):.2f}" if fund.get("pbv_ratio") else "N/A",
            "Div %":     f"{fund.get('dividend_yield', 'N/A'):.1f}" if fund.get("dividend_yield") else "N/A",
            "Mkt Cap":   fmt_cap(fund.get("market_cap")),
            "Factors":   match.get("factors_matched", 0),
            "Signals":   " | ".join(match.get("factor_detail", {}).keys()),
        })

    df_h = pd.DataFrame(rows)
    st.dataframe(df_h, use_container_width=True)

    if not h_screen:
        st.info("Click **Refresh Holdings Data** to check your holdings against current factors.")
