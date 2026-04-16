"""
SET data scraper — prices, fundamentals, and news for Thai stocks.

Price / fundamental data:  yfinance  (.BK suffix = Bangkok Stock Exchange)
News:                      Google News RSS (primary) + SET website scraper (secondary)
Storage:                   SQLite (set_data.db)
"""

import asyncio
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import feedparser
import pandas as pd
import requests
import yfinance as yf

DB_PATH = Path(__file__).parent / "set_data.db"


# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS prices (
            symbol TEXT,
            date   TEXT,
            open   REAL,
            high   REAL,
            low    REAL,
            close  REAL,
            volume REAL,
            PRIMARY KEY (symbol, date)
        );

        CREATE TABLE IF NOT EXISTS fundamentals (
            symbol         TEXT PRIMARY KEY,
            pe_ratio       REAL,
            pbv_ratio      REAL,
            dividend_yield REAL,
            market_cap     REAL,
            sector         TEXT,
            updated_at     TEXT
        );

        CREATE TABLE IF NOT EXISTS announcements (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol     TEXT,
            date       TEXT,
            headline   TEXT,
            content    TEXT,
            source     TEXT,
            fetched_at TEXT
        );

        CREATE TABLE IF NOT EXISTS screener_results (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            run_date        TEXT,
            symbol          TEXT,
            factors_matched INTEGER,
            factor_detail   TEXT,
            ai_summary      TEXT
        );
    """)
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Price data — yfinance with 400-day window (needed for 52-week high calc)
# ---------------------------------------------------------------------------

def fetch_prices(symbols: list[str], days: int = 400) -> dict[str, pd.DataFrame]:
    """Return dict[symbol → OHLCV DataFrame] for all symbols."""
    end   = datetime.today()
    start = end - timedelta(days=days)
    results: dict[str, pd.DataFrame] = {}

    bk_tickers = [f"{s}.BK" for s in symbols]

    try:
        if len(symbols) == 1:
            raw = yf.download(bk_tickers[0], start=start, end=end,
                              auto_adjust=True, progress=False)
            raw.columns = [c.lower() for c in raw.columns]
            raw.index   = pd.to_datetime(raw.index)
            raw.dropna(how="all", inplace=True)
            results[symbols[0]] = raw
        else:
            raw = yf.download(bk_tickers, start=start, end=end,
                              group_by="ticker", auto_adjust=True, progress=False)
            for sym, ticker in zip(symbols, bk_tickers):
                try:
                    df = raw[ticker].copy()
                    df.columns = [c.lower() for c in df.columns]
                    df.index   = pd.to_datetime(df.index)
                    df.dropna(how="all", inplace=True)
                    results[sym] = df
                except Exception:
                    results[sym] = pd.DataFrame()
    except Exception:
        for sym in symbols:
            results[sym] = pd.DataFrame()

    _save_prices_to_db(results)
    return results


def _save_prices_to_db(price_data: dict[str, pd.DataFrame]):
    conn = sqlite3.connect(DB_PATH)
    for symbol, df in price_data.items():
        if df.empty:
            continue
        rows = [
            (symbol, str(d.date()),
             row.get("open"), row.get("high"), row.get("low"),
             row.get("close"), row.get("volume"))
            for d, row in df.iterrows()
        ]
        conn.executemany("INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()


def get_prices_from_db(symbol: str, days: int = 400) -> pd.DataFrame:
    conn  = sqlite3.connect(DB_PATH)
    since = (datetime.today() - timedelta(days=days)).strftime("%Y-%m-%d")
    df    = pd.read_sql(
        "SELECT * FROM prices WHERE symbol=? AND date>=? ORDER BY date",
        conn, params=(symbol, since)
    )
    conn.close()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df.set_index("date", inplace=True)
    return df


# ---------------------------------------------------------------------------
# Fundamental data — yfinance .info
# ---------------------------------------------------------------------------

def fetch_fundamentals(symbols: list[str]) -> dict[str, dict]:
    results: dict[str, dict] = {}
    conn = sqlite3.connect(DB_PATH)

    for sym in symbols:
        try:
            info = yf.Ticker(f"{sym}.BK").info
            data = {
                "symbol":         sym,
                "pe_ratio":       info.get("trailingPE"),
                "pbv_ratio":      info.get("priceToBook"),
                "dividend_yield": (info.get("dividendYield") or 0) * 100,
                "market_cap":     info.get("marketCap"),
                "sector":         info.get("sector") or info.get("industry") or "Unknown",
                "updated_at":     datetime.now().isoformat(),
            }
            results[sym] = data
            conn.execute(
                "INSERT OR REPLACE INTO fundamentals VALUES (?,?,?,?,?,?,?)",
                (data["symbol"], data["pe_ratio"], data["pbv_ratio"],
                 data["dividend_yield"], data["market_cap"], data["sector"], data["updated_at"])
            )
        except Exception:
            results[sym] = {}

    conn.commit()
    conn.close()
    return results


def get_fundamentals_from_db(symbol: str) -> dict:
    conn = sqlite3.connect(DB_PATH)
    row  = conn.execute(
        "SELECT symbol,pe_ratio,pbv_ratio,dividend_yield,market_cap,sector,updated_at "
        "FROM fundamentals WHERE symbol=?", (symbol,)
    ).fetchone()
    conn.close()
    if not row:
        return {}
    keys = ["symbol", "pe_ratio", "pbv_ratio", "dividend_yield", "market_cap", "sector", "updated_at"]
    return dict(zip(keys, row))


# ---------------------------------------------------------------------------
# News via Google News RSS (primary source, no Playwright required)
# ---------------------------------------------------------------------------

def fetch_news_rss(symbol: str, days: int = 14) -> list[dict]:
    """
    Fetch recent SET news for a symbol via Google News RSS.
    Returns list of dicts: {symbol, date, headline, content, source}.
    """
    query   = quote(f"{symbol} SET Thailand stock")
    rss_url = (
        f"https://news.google.com/rss/search?q={query}"
        f"&hl=en-TH&gl=TH&ceid=TH:en&num=10"
    )
    since   = datetime.today() - timedelta(days=days)
    results = []

    try:
        feed = feedparser.parse(rss_url)
        for entry in feed.entries[:15]:
            pub = entry.get("published_parsed")
            if pub:
                pub_dt = datetime(*pub[:6])
                if pub_dt < since:
                    continue
                date_str = pub_dt.strftime("%Y-%m-%d")
            else:
                date_str = datetime.today().strftime("%Y-%m-%d")

            results.append({
                "symbol":   symbol,
                "date":     date_str,
                "headline": entry.get("title", "")[:300],
                "content":  entry.get("summary", "")[:500],
                "source":   "Google News",
            })
    except Exception:
        pass

    return results


def fetch_news_set_website(symbol: str, days: int = 14) -> list[dict]:
    """
    Fallback: scrape SET news page with requests+BeautifulSoup.
    Less reliable than RSS but hits the official source.
    """
    from bs4 import BeautifulSoup

    url = (
        f"https://www.set.or.th/en/market/product/stock/quote/{symbol}"
        f"/factsheet"
    )
    results = []
    try:
        r = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        soup = BeautifulSoup(r.text, "lxml")
        for item in soup.select(".news-item, .announcement-item")[:10]:
            headline = item.get_text(separator=" ", strip=True)[:300]
            if headline:
                results.append({
                    "symbol":   symbol,
                    "date":     datetime.today().strftime("%Y-%m-%d"),
                    "headline": headline,
                    "content":  "",
                    "source":   "SET",
                })
    except Exception:
        pass

    return results


def fetch_all_news(symbols: list[str], days: int = 14) -> dict[str, list[dict]]:
    """
    Fetch news for multiple symbols (RSS primary, SET fallback if RSS empty).
    Returns dict[symbol → list of news items].
    Saves to DB.
    """
    news_db: dict[str, list[dict]] = {}
    conn    = sqlite3.connect(DB_PATH)

    for sym in symbols:
        items = fetch_news_rss(sym, days)
        if not items:
            items = fetch_news_set_website(sym, days)
        news_db[sym] = items
        for item in items:
            conn.execute(
                "INSERT INTO announcements (symbol,date,headline,content,source,fetched_at) "
                "VALUES (?,?,?,?,?,?)",
                (item["symbol"], item["date"], item["headline"],
                 item["content"], item["source"], datetime.now().isoformat())
            )

    conn.commit()
    conn.close()
    return news_db


def get_announcements_from_db(symbol: str, days: int = 14) -> list[dict]:
    conn  = sqlite3.connect(DB_PATH)
    since = (datetime.today() - timedelta(days=days)).strftime("%Y-%m-%d")
    rows  = conn.execute(
        "SELECT symbol,date,headline,content,source FROM announcements "
        "WHERE symbol=? AND date>=? ORDER BY date DESC",
        (symbol, since)
    ).fetchall()
    conn.close()
    keys = ["symbol", "date", "headline", "content", "source"]
    return [dict(zip(keys, r)) for r in rows]


def save_screener_results(results: list[dict]):
    import json as _json
    conn     = sqlite3.connect(DB_PATH)
    run_date = datetime.today().strftime("%Y-%m-%d")
    conn.executemany(
        "INSERT INTO screener_results (run_date,symbol,factors_matched,factor_detail,ai_summary) "
        "VALUES (?,?,?,?,?)",
        [
            (run_date, r["symbol"], r.get("factors_matched", 0),
             _json.dumps(r.get("factor_detail", {})),
             r.get("ai_summary", ""))
            for r in results
        ]
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Compact SET universe for quick screener runs (most liquid names)
# ---------------------------------------------------------------------------

LIQUID_UNIVERSE = [
    # Energy (large cap, liquid)
    "PTT", "PTTEP", "GULF", "GPSC", "EGCO", "RATCH", "OR", "BANPU",
    "TOP", "BCP", "BGRIM", "BCPG", "EA",
    # Finance
    "BBL", "KBANK", "SCB", "KTB", "BAY", "TTB", "TISCO",
    "MTC", "SAWAD", "TIDLOR", "JMT", "KTC",
    # Healthcare
    "BDMS", "BH", "BCH", "RAM",
    # Commerce
    "CPALL", "CRC", "BJC", "HMPRO", "COM7",
    # Transport
    "AOT", "BEM", "BTS", "PSL", "RCL",
    # Tech
    "DELTA", "HANA", "KCE", "ADVANC", "TRUE",
    # Food & Agri
    "CPF", "TU", "CBG", "OSP", "BTG", "SAPPE",
    # Property
    "CPN", "LH", "WHA", "AMATA", "SPALI", "AP",
    # Industrial
    "SCC", "SCGP", "PTTGC", "IVL",
    # Media
    "VGI", "PLANB", "BEC",
    # Other
    "MINT", "GFPT", "NER", "KCE", "FM",
]


if __name__ == "__main__":
    init_db()
    print("Fetching prices for liquid universe (first 20)...")
    data = fetch_prices(LIQUID_UNIVERSE[:20], days=400)
    print(f"Got data for {sum(1 for df in data.values() if not df.empty)} symbols")
    print("Fetching fundamentals...")
    fund = fetch_fundamentals(LIQUID_UNIVERSE[:10])
    print(f"Got fundamentals for {sum(1 for v in fund.values() if v)} symbols")
    print("Fetching news for 3 symbols...")
    news = fetch_all_news(["PTT", "BDMS", "KCE"], days=7)
    for sym, items in news.items():
        print(f"  {sym}: {len(items)} news items")
    print(f"DB saved to {DB_PATH}")
