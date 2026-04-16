"""
SET Research Assistant — Scheduler
Runs the screener every morning at 08:00 Bangkok time and sends Telegram digest.

Usage:
  python scheduler.py          # keep running in background
  python scheduler.py --now    # run immediately then start schedule
"""

import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import pytz
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from dotenv import load_dotenv
from telegram import Bot
from telegram.ext import Application

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from telegram.bot import run_full_screener, send_morning_digest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger   = logging.getLogger(__name__)
BANGKOK  = pytz.timezone("Asia/Bangkok")
BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT_ID   = os.environ.get("TELEGRAM_CHAT_ID", "")


async def scheduled_morning_run():
    """Called by APScheduler every morning at 08:00 Bangkok time."""
    logger.info("Morning screener run starting...")
    if not BOT_TOKEN or not CHAT_ID:
        logger.warning("TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set — skipping Telegram send.")
        return

    try:
        app = Application.builder().token(BOT_TOKEN).build()
        async with app:
            await send_morning_digest(app, CHAT_ID)
        logger.info("Morning digest sent successfully.")
    except Exception as ex:
        logger.error(f"Morning run failed: {ex}")


async def main(run_now: bool = False):
    scheduler = AsyncIOScheduler(timezone=BANGKOK)

    # Daily at 08:00 Bangkok time
    scheduler.add_job(
        scheduled_morning_run,
        trigger="cron",
        hour=8,
        minute=0,
        id="morning_screener",
        name="Morning SET Screener",
        misfire_grace_time=900,   # allow up to 15 min late
    )

    scheduler.start()
    logger.info("Scheduler started. Morning digest fires daily at 08:00 Bangkok (UTC+7).")

    if run_now:
        logger.info("--now flag set: running immediately...")
        await scheduled_morning_run()

    # Keep the event loop alive
    try:
        while True:
            await asyncio.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        scheduler.shutdown()
        logger.info("Scheduler stopped.")


if __name__ == "__main__":
    run_now = "--now" in sys.argv
    asyncio.run(main(run_now=run_now))
