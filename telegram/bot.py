"""
SET Research Assistant — Telegram Bot
Sends a morning screener digest and responds to commands.

Commands:
  /screen   — Run screener now and send results
  /stock TICKER — Deep-analyze a single stock
  /holdings — Quick snapshot of your holdings
  /help     — Show commands

Setup:
  1. Create a bot via @BotFather, get TELEGRAM_BOT_TOKEN
  2. Start a chat with the bot, send /start, then check:
     curl https://api.telegram.org/bot<TOKEN>/getUpdates
  3. Copy your chat_id into TELEGRAM_CHAT_ID in .env
"""

import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from data.scraper import (
    fetch_all_news, fetch_fundamentals, fetch_prices,
    init_db, LIQUID_UNIVERSE,
)
from screener.engine import run_screener
from ai.news_analyst import filter_by_sentiment, analyze_deep

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BOT_TOKEN   = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT_ID     = os.environ.get("TELEGRAM_CHAT_ID", "")
UNIVERSE_PATH = ROOT / "universe.json"

HOLDINGS = json.loads(UNIVERSE_PATH.read_text()).get("holdings", [])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sentiment_icon(s: str) -> str:
    return {"bullish": "🟢", "bearish": "🔴", "neutral": "🟡"}.get(s, "⚪")


def _format_result(r: dict, idx: int) -> str:
    factors  = list(r.get("factor_detail", {}).keys())
    sentiment = _sentiment_icon(r.get("sentiment", "neutral"))
    price_str = f"  💰 Price: {r.get('latest_close','N/A'):.2f} THB\n" if r.get("latest_close") else ""
    pe_str    = f"  P/E: {r.get('pe_ratio','N/A'):.1f}  " if r.get("pe_ratio") else ""
    sector_str = f"  Sector: {r.get('sector', 'N/A')}\n"
    signals   = " + ".join(factors[:3]) if factors else "No signals"
    news_str  = f"  {sentiment} {r.get('ai_summary','')[:100]}\n" if r.get("ai_summary") else ""

    return (
        f"{idx}. *{r['symbol']}* — {r['factors_matched']} factors\n"
        f"  📌 {signals}\n"
        f"{price_str}{pe_str}{sector_str}"
        f"{news_str}"
    )


async def run_full_screener(cfg: dict) -> list[dict]:
    """Fetch data and run screener — reused by both /screen and morning job."""
    init_db()
    syms = LIQUID_UNIVERSE
    price_data   = fetch_prices(syms, days=400)
    fundamentals = fetch_fundamentals(syms)
    raw_results  = run_screener(syms, price_data, fundamentals)

    ai_cfg = cfg["factors"]["ai_news"]
    if ai_cfg["sentiment_filter"]["enabled"] and raw_results:
        news_db = fetch_all_news([r["symbol"] for r in raw_results], days=14)
        mode    = ai_cfg["sentiment_filter"]["mode"]
        return filter_by_sentiment(raw_results, news_db, mode)

    return raw_results


# ---------------------------------------------------------------------------
# Telegram command handlers
# ---------------------------------------------------------------------------

async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "👋 *SET Research Assistant*\n\n"
        "I scan Thai SET stocks for your selected technical + fundamental signals.\n\n"
        "Commands:\n"
        "/screen — Run screener now\n"
        "/stock TICKER — Deep analyze a stock\n"
        "/holdings — Check your holdings\n"
        "/help — Show this message",
        parse_mode="Markdown"
    )


async def cmd_help(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await cmd_start(update, ctx)


async def cmd_screen(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    cfg = json.loads((ROOT / "config.json").read_text())
    await update.message.reply_text("⏳ Running screener... this may take 30–60 seconds.")

    try:
        results = await asyncio.get_event_loop().run_in_executor(
            None, lambda: asyncio.run(run_full_screener(cfg))
        )
    except Exception:
        results = await asyncio.to_thread(
            lambda: __import__("asyncio").get_event_loop().run_until_complete(run_full_screener(cfg))
        )

    if not results:
        await update.message.reply_text("No stocks matched your current factors. Try lowering Min Factors in the dashboard.")
        return

    lines = [
        f"📊 *SET Screener — {datetime.today().strftime('%d %b %Y')}*\n",
        f"Active factors shown in dashboard\n",
        f"Found *{len(results)} stocks*:\n",
    ]
    for i, r in enumerate(results[:10], 1):
        lines.append(_format_result(r, i))

    msg = "\n".join(lines)
    # Telegram message limit is 4096 chars
    if len(msg) > 4000:
        msg = msg[:3990] + "\n…"

    await update.message.reply_text(msg, parse_mode="Markdown")


async def cmd_stock(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not ctx.args:
        await update.message.reply_text("Usage: /stock TICKER  (e.g. /stock BDMS)")
        return

    symbol = ctx.args[0].upper().strip()
    await update.message.reply_text(f"⏳ Analyzing {symbol} with Opus 4.6...")

    try:
        universe = json.loads(UNIVERSE_PATH.read_text())
        sym_sector = "Unknown"
        for sec_key, sec_val in universe["sectors"].items():
            if symbol in sec_val["tickers"]:
                sym_sector = f"{sec_key} — {sec_val['name']}"
                break

        prices   = fetch_prices([symbol], days=400)
        fund     = fetch_fundamentals([symbol])
        news     = fetch_all_news([symbol], days=14)
        raw      = run_screener([symbol], prices, fund)
        fd       = raw[0]["factor_detail"] if raw else {}

        deep = await asyncio.to_thread(
            analyze_deep,
            symbol, sym_sector,
            news.get(symbol, []),
            fund.get(symbol, {}),
            fd
        )

        icon = _sentiment_icon(deep.get("sentiment", "neutral"))
        msg  = (
            f"🔬 *{symbol} Deep Analysis*\n\n"
            f"{icon} {deep.get('summary','')}\n\n"
            f"*Category:* {deep.get('growth_category','?')} — {deep.get('growth_category_reason','')}\n"
            f"*Conviction:* {deep.get('conviction_score',0)}/17\n"
            f"*Catalyst:* {deep.get('catalyst_score',0)}/9\n"
            f"*Position:* {deep.get('position_size_pct','0%')}\n\n"
            f"*Catalyst:* {deep.get('primary_catalyst','')}\n"
            f"*Entry:* {deep.get('entry_note','')}\n"
            f"*Stop:* {deep.get('stop_loss_note','')}\n"
        )
        if deep.get("key_events"):
            msg += "\n*Key events:*\n" + "\n".join(f"• {e}" for e in deep["key_events"][:3])
        if deep.get("red_flags"):
            msg += "\n⚠️ *Flags:* " + " | ".join(deep["red_flags"][:2])

    except Exception as ex:
        msg = f"Error analyzing {symbol}: {str(ex)[:200]}"

    if len(msg) > 4000:
        msg = msg[:3990] + "\n…"

    await update.message.reply_text(msg, parse_mode="Markdown")


async def cmd_holdings(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        f"⏳ Checking {len(HOLDINGS)} holdings...")

    try:
        prices = fetch_prices(HOLDINGS, days=60)
        fund   = fetch_fundamentals(HOLDINGS)
        raw    = run_screener(HOLDINGS, prices, fund)
        screen = {r["symbol"]: r for r in raw}

        lines = [f"💼 *My Holdings — {datetime.today().strftime('%d %b %Y')}*\n"]
        for sym in HOLDINGS:
            r    = screen.get(sym, {})
            f    = fund.get(sym, {})
            icon = "🟢" if r.get("factors_matched", 0) >= 2 else "⚪"
            pe   = f"P/E:{f.get('pe_ratio','N/A'):.1f}  " if f.get("pe_ratio") else ""
            sig  = ", ".join(list(r.get("factor_detail", {}).keys())[:2])
            lines.append(f"{icon} *{sym}* {pe}{sig if sig else 'no signal'}")

        await update.message.reply_text("\n".join(lines), parse_mode="Markdown")

    except Exception as ex:
        await update.message.reply_text(f"Error: {str(ex)[:200]}")


# ---------------------------------------------------------------------------
# Morning digest (called by scheduler.py)
# ---------------------------------------------------------------------------

async def send_morning_digest(app: Application, chat_id: str):
    cfg     = json.loads((ROOT / "config.json").read_text())
    results = await run_full_screener(cfg)

    if not results:
        msg = (
            f"📊 *SET Morning Screener — {datetime.today().strftime('%d %b %Y')}*\n\n"
            "No stocks matched your current factors today."
        )
    else:
        lines = [
            f"📊 *SET Morning Screener — {datetime.today().strftime('%d %b %Y')}*\n",
            f"Found *{len(results)} stocks* matching your criteria in the past "
            f"{cfg.get('lookback_days',14)} days:\n",
        ]
        for i, r in enumerate(results[:8], 1):
            lines.append(_format_result(r, i))
        lines.append("\n_Open dashboard for full details._")
        msg = "\n".join(lines)

    if len(msg) > 4000:
        msg = msg[:3990] + "\n…"

    await app.bot.send_message(chat_id=chat_id, text=msg, parse_mode="Markdown")


# ---------------------------------------------------------------------------
# Standalone bot runner
# ---------------------------------------------------------------------------

def run_bot():
    if not BOT_TOKEN:
        raise ValueError("TELEGRAM_BOT_TOKEN not set in .env")

    app = (
        Application.builder()
        .token(BOT_TOKEN)
        .build()
    )

    app.add_handler(CommandHandler("start",    cmd_start))
    app.add_handler(CommandHandler("help",     cmd_help))
    app.add_handler(CommandHandler("screen",   cmd_screen))
    app.add_handler(CommandHandler("stock",    cmd_stock))
    app.add_handler(CommandHandler("holdings", cmd_holdings))

    logger.info("Bot started. Listening for commands...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    run_bot()
