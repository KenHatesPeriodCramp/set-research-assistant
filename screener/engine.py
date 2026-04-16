"""
Screener engine — applies user-selected factors over a lookback window.
Returns stocks that matched criteria on ANY day in the past N days.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pandas_ta as ta

ROOT = Path(__file__).parent.parent
CONFIG_PATH = ROOT / "config.json"


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


# ---------------------------------------------------------------------------
# Technical factors
# ---------------------------------------------------------------------------

def check_volume_spike(df: pd.DataFrame, multiplier: float, avg_period: int, lookback_days: int) -> list[str]:
    """Return dates (within lookback) where volume spiked above multiplier * avg."""
    if df.empty or "volume" not in df.columns:
        return []
    df = df.copy()
    df["vol_avg"] = df["volume"].rolling(avg_period).mean()
    since = datetime.today() - timedelta(days=lookback_days)
    window = df[df.index >= since]
    triggered = window[window["volume"] > multiplier * window["vol_avg"]]
    return [str(d.date()) for d in triggered.index]


def check_price_breakout(df: pd.DataFrame, breakout_type: str, threshold_pct: float, lookback_days: int) -> list[str]:
    """Return dates where price broke out."""
    if df.empty or "close" not in df.columns:
        return []
    df = df.copy()
    since = datetime.today() - timedelta(days=lookback_days)

    if breakout_type == "52w_high":
        rolling_high = df["close"].rolling(252).max()
        near_high = df["close"] >= rolling_high * (1 - threshold_pct / 100)
        window = near_high[df.index >= since]
        return [str(d.date()) for d in window[window].index]

    elif breakout_type == "pct_gain":
        df["pct_change"] = df["close"].pct_change() * 100
        window = df[df.index >= since]
        triggered = window[window["pct_change"] >= threshold_pct]
        return [str(d.date()) for d in triggered.index]

    return []


def check_ma_crossover(df: pd.DataFrame, fast: int, slow: int, lookback_days: int) -> list[str]:
    """Return dates where fast MA crossed above slow MA."""
    if df.empty or len(df) < slow:
        return []
    df = df.copy()
    df["fast_ma"] = df["close"].rolling(fast).mean()
    df["slow_ma"] = df["close"].rolling(slow).mean()
    df["cross"] = (df["fast_ma"] > df["slow_ma"]) & (df["fast_ma"].shift(1) <= df["slow_ma"].shift(1))
    since = datetime.today() - timedelta(days=lookback_days)
    window = df[df.index >= since]
    return [str(d.date()) for d in window[window["cross"]].index]


def check_macd(df: pd.DataFrame, lookback_days: int) -> list[str]:
    """Return dates where MACD line crossed above signal line."""
    if df.empty or len(df) < 35:
        return []
    df = df.copy()
    macd = ta.macd(df["close"])
    if macd is None or macd.empty:
        return []
    df["macd"] = macd.iloc[:, 0]
    df["signal"] = macd.iloc[:, 1]
    df["cross"] = (df["macd"] > df["signal"]) & (df["macd"].shift(1) <= df["signal"].shift(1))
    since = datetime.today() - timedelta(days=lookback_days)
    window = df[df.index >= since]
    return [str(d.date()) for d in window[window["cross"]].index]


def check_bollinger_squeeze(df: pd.DataFrame, lookback_days: int) -> list[str]:
    """Return dates where price broke out of Bollinger Band squeeze."""
    if df.empty or len(df) < 20:
        return []
    df = df.copy()
    bb = ta.bbands(df["close"])
    if bb is None or bb.empty:
        return []
    df["bb_upper"] = bb.iloc[:, 2]
    df["bb_lower"] = bb.iloc[:, 0]
    df["bb_width"] = df["bb_upper"] - df["bb_lower"]
    df["squeeze"] = df["bb_width"] < df["bb_width"].rolling(50).mean() * 0.8
    df["breakout"] = df["squeeze"].shift(1) & (df["close"] > df["bb_upper"])
    since = datetime.today() - timedelta(days=lookback_days)
    window = df[df.index >= since]
    return [str(d.date()) for d in window[window["breakout"]].index]


# ---------------------------------------------------------------------------
# Fundamental factors (point-in-time check, not date-based)
# ---------------------------------------------------------------------------

def check_fundamentals(fund: dict, cfg: dict) -> list[str]:
    """Return list of fundamental factors passed."""
    passed = []

    pe_cfg = cfg["pe_ratio"]
    if pe_cfg["enabled"] and fund.get("pe_ratio") is not None:
        if 0 < fund["pe_ratio"] <= pe_cfg["max"]:
            passed.append(f"PE={fund['pe_ratio']:.1f}")

    pbv_cfg = cfg["pbv_ratio"]
    if pbv_cfg["enabled"] and fund.get("pbv_ratio") is not None:
        if 0 < fund["pbv_ratio"] <= pbv_cfg["max"]:
            passed.append(f"PBV={fund['pbv_ratio']:.2f}")

    div_cfg = cfg["dividend_yield"]
    if div_cfg["enabled"] and fund.get("dividend_yield") is not None:
        if fund["dividend_yield"] >= div_cfg["min_pct"]:
            passed.append(f"DIV={fund['dividend_yield']:.1f}%")

    mcap_cfg = cfg["market_cap"]
    if mcap_cfg["enabled"] and fund.get("market_cap") and mcap_cfg["tier"] != "all":
        mcap = fund["market_cap"]
        tier = mcap_cfg["tier"]
        if tier == "large" and mcap >= 50_000_000_000:
            passed.append("LargeCap")
        elif tier == "mid" and 10_000_000_000 <= mcap < 50_000_000_000:
            passed.append("MidCap")
        elif tier == "small" and mcap < 10_000_000_000:
            passed.append("SmallCap")

    sector_cfg = cfg["sector_filter"]
    if sector_cfg["enabled"] and sector_cfg["sectors"]:
        if fund.get("sector") in sector_cfg["sectors"]:
            passed.append(f"Sector:{fund['sector']}")

    return passed


# ---------------------------------------------------------------------------
# Main screener
# ---------------------------------------------------------------------------

def run_screener(symbols: list[str], price_data: dict, fundamentals: dict) -> list[dict]:
    cfg = load_config()
    lookback = cfg["lookback_days"]
    tech_cfg = cfg["factors"]["technical"]
    fund_cfg = cfg["factors"]["fundamental"]
    min_factors = cfg["output"]["min_factors_matched"]

    results = []

    for symbol in symbols:
        df = price_data.get(symbol, pd.DataFrame())
        fund = fundamentals.get(symbol, {})
        factor_hits = {}

        # --- Technical ---
        if tech_cfg["volume_spike"]["enabled"]:
            dates = check_volume_spike(
                df,
                tech_cfg["volume_spike"]["multiplier"],
                tech_cfg["volume_spike"]["avg_period_days"],
                lookback
            )
            if dates:
                factor_hits["Volume Spike"] = dates

        if tech_cfg["price_breakout"]["enabled"]:
            dates = check_price_breakout(
                df,
                tech_cfg["price_breakout"]["type"],
                tech_cfg["price_breakout"]["threshold_pct"],
                lookback
            )
            if dates:
                factor_hits["Price Breakout"] = dates

        if tech_cfg["ma_crossover"]["enabled"]:
            dates = check_ma_crossover(
                df,
                tech_cfg["ma_crossover"]["fast"],
                tech_cfg["ma_crossover"]["slow"],
                lookback
            )
            if dates:
                factor_hits["MA Crossover"] = dates

        if tech_cfg["macd"]["enabled"]:
            dates = check_macd(df, lookback)
            if dates:
                factor_hits["MACD Cross"] = dates

        if tech_cfg["bollinger_squeeze"]["enabled"]:
            dates = check_bollinger_squeeze(df, lookback)
            if dates:
                factor_hits["Bollinger Breakout"] = dates

        # --- Fundamental ---
        fund_passed = check_fundamentals(fund, fund_cfg)
        for f in fund_passed:
            factor_hits[f] = ["current"]

        # --- Filter by minimum matches ---
        if len(factor_hits) >= min_factors:
            latest_close = df["close"].iloc[-1] if not df.empty else None
            results.append({
                "symbol": symbol,
                "factors_matched": len(factor_hits),
                "factor_detail": factor_hits,
                "latest_close": latest_close,
                "pe_ratio": fund.get("pe_ratio"),
                "sector": fund.get("sector", "N/A"),
                "market_cap": fund.get("market_cap"),
            })

    results.sort(key=lambda x: x["factors_matched"], reverse=True)
    return results[:cfg["output"]["max_results"]]
