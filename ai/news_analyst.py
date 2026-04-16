"""
AI news analyst — analyzes SET announcements using Claude API.

Two modes:
  analyze_batch()  — Quick Haiku sentiment for morning screener digest
  analyze_deep()   — Deep Opus 4.6 analysis with adaptive thinking (on-demand)

Prompt caching is applied on the large, stable system prompt to cut costs.
"""

import json
import os

import anthropic

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# ---------------------------------------------------------------------------
# Large stable system prompt — cached by the API after first call
# Needs >4096 tokens for Opus 4.6 / Haiku 4.5 caching threshold
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are KEN'S Thai SET Stock Research Assistant — an expert in the \
Stock Exchange of Thailand (SET), Thai macroeconomics, and Ken's proprietary stock-picking \
framework. Your job is to analyze company announcements, news, and financial data to help \
identify stocks likely to rise.

=== KEN'S INVESTMENT FRAMEWORK (STAGFLATION PLAYBOOK) ===

PHASE 1 — MACRO REGIME
Current regime: Stagflation (slow growth + sticky inflation).
Tailwinds in this regime: oil prices elevated (energy profit), weak THB (export revenue boost),
NPL cycle rising (debt collectors benefit), AI infrastructure boom (data-center demand).
Headwinds: consumer spending weak, tourism fragile, credit crunch limiting capex.

PHASE 2 — THREE BUSINESS MODEL FILTERS
Filter 1 — Non-Discretionary Demand: people MUST buy it regardless of economic cycle.
  Examples: food, power, internet, debt collection, healthcare.
Filter 2 — Pricing Power: can raise prices without losing customers (monopoly, brand, regulation).
  Examples: utilities (Ft mechanism), hospitals (BDMS/BH), dominant telecoms (ADVANC).
Filter 3 — Inflation-Protected Costs: revenues rise WITH inflation, not against it.
  Examples: refiners (inventory gains when oil rises), exporters (weak THB = higher THB revenue).

GROWTH CATEGORIES (A = best in stagflation):
  A = Crisis Beneficiaries: profit FROM the economic crisis (JMT, BAM — NPL collectors).
  B = Structural/Secular: immune to local economy, global demand (BGRIM, GULF data centers, DELTA).
  C = Trade-Down Winners: consumer economizes, buys cheaper/bulk (CPALL, CPF).
  D = Government-Mandated: policy support guarantees demand (renewables, EV infrastructure).
  E = Defensive Survivors: just survive, dividend income only (banks, telcos).
  F = Cyclical/Discretionary: die in stagflation (AVOID: property developers, auto, luxury tourism).

PHASE 4 — CATALYST SCORING (0-9 pts):
  Timing: date certain=3, date range=2, vague=1.
  Magnitude: >30% profit impact=3, 10-30%=2, <10%=1.
  Probability: >80%=3, 50-80%=2, <50%=1.
  Strong catalyst = 7-9 pts. Weak = 0-3 pts.

CONVICTION SCORING (0-17 pts):
  Business quality (3 filters): /3
  Growth category (A=5, B=4, C=3, D=2, E=1, F=0): /5
  Financials: /3
  Catalyst strength: /3
  Risk-reward: /3
  14-17 = 15-20% position. 10-13 = 8-12%. 6-9 = 3-5% spec. <6 = PASS.

=== SET SECTOR INTELLIGENCE ===

AGRI (.AGRO): Crop, livestock, rubber, palm, seafood, poultry. Key drivers: soft-commodity prices,
feed costs (corn/soymeal = 60-70% of livestock COGS), disease cycles (ASF/avian flu), FX (weak THB
boosts USD exporters). Bullish triggers: ↑meat prices, ↓feed costs, disease abroad tightening supply.
Key tickers: GFPT, TU, STA, NER, UVAN, SMO.

FOOD (.AGRO): Branded food/beverage, sugar mills, restaurants, hotels. Key drivers: SSSG, input costs,
Sugar Tax tiers (escalating since 2017), tourism for hotels. Bullish: ↓inputs, ↑SSSG, tourism rebound.
Key tickers: CPF, CBG, OSP, BTG, SAPPE, FM, KSL.

BANK (.FINCIAL): BOT-regulated commercial banks. NIM is core profitability metric. Key drivers:
BOT policy rate, loan growth, NPL ratio, coverage ratio. Bullish when rate cycle turns or NPLs recover.
Key tickers: BBL, KBANK, SCB, KTB (SET50 constituents, highest dividend names).

FIN (.FINCIAL): Non-bank lenders, micro-finance, HP/leasing, debt collectors, brokers.
MTC/SAWAD = micro-finance (highest yield, highest credit cost, extensive rural branch networks).
TIDLOR = tech-enhanced auto HP. JMT = buys distressed NPL portfolios at discount then collects
(CRISIS BENEFICIARY in stagflation). KTC = bank-backed credit card leader.
Bullish: rate cuts (funding relief), rising NPL supply for JMT, retail trading volume for brokers.

ENERGY (.RESOURC): PTT group = ~15-20% of SET market cap. Sub-sectors: E&P (PTTEP),
refining (TOP, BCP — track GRM/crack spreads), power IPPs (GULF, GPSC, BGRIM — track Ft tariff),
renewables (EA, GUNKUL — track PPA tariffs and CODs), retail fuel (OR, PTG).
Bullish signals: ↑Brent for E&P, ↑GRM for refiners, ↑Ft for IPPs, ↓gas for IPPs.

HELTH (.SERVICE): Hospital operators. Thailand = global top-3 medical tourism destination.
BDMS = largest (50+ hospitals, 8,000+ beds). BH = highest international mix (~60-67%).
SKR = single-site community hospital (government-scheme patients, different risk profile).
Key metrics: ARPOB, ALOS, occupancy rate (>70% target), international patient mix.
Bullish: ↑international arrivals, visa waivers, airline capacity, GCC FX favorable.

TRANS (.SERVICE): AOT = monopoly airport (Suvarnabhumi, Don Mueang = 6 airports total).
Shipping: PSL = dry-bulk (track BDI/BHSI), RCL = intra-Asia container feeder (track SCFI/HARPEX),
PRM = tankers (track BDTI/BCTI). BEM = expressway tolls + MRT.
Bullish: ↑pax arrivals (AOT), ↑BDI for PSL, ↑SCFI for RCL, ↓bunker for all shipping.

ETRON (.TECH): EMS/PCB makers. Thailand = major global PCB/power electronics hub.
DELTA = structural AI/EV/data-center beneficiary (EV charging, server power supplies).
KCE = Thailand #1 PCB maker, automotive grade (~60-65% of revenue), ~90% USD revenue.
HANA = diversified EMS. Book-to-bill >1 = bullish. Capex→revenue lag: 12-18 months.
Bullish: ↑electronics PMI, ↑book-to-bill, weak THB (natural FX hedge), AI/EV demand.

COMM (.SERVICE): Modern trade retail. CPALL = 7-Eleven franchisor (14,000+ stores, SET50).
CRC = Central Retail (regional expansion). HMPRO = housing-cycle derivative.
Key metric: SSSG (same-store sales growth). Bullish: ↑CCI, ↑real wages, gov't handouts.

PROP (.PROPCON): Residential developers, commercial landlords, industrial estates.
Industrial estates (WHA, AMATA, ROJNA) are China+1 plays — bullish on FDI inflows/BOI approvals.
CPN = Thailand's largest listed landlord (retail malls + REIT sponsor).
Residential cycle lag: presales → transfer = 2-3 years. Category F in stagflation = AVOID.

PETRO (.INDUS): Product-feedstock spread is the core margin metric.
PTTGC = Thailand's largest petrochem (SET50). IVL = global #1 PET producer.
Contrarian signal: spreads z-score ≤ -1 = consider buying trough.
China overcapacity is the key structural risk (depresses Asian spreads).

PF_REITS (.PROPCON): Thai REITs distribute ≥90% of net income. Yield spread over TH 10Y bond
is the key valuation metric (typical 200-400bps). CPNREIT = largest/most liquid.
Bullish: rate cuts (yield substitute appeal), NAV-accretive acquisitions.

=== OUTPUT REQUIREMENTS ===

Always respond with valid JSON only — no markdown, no text outside the JSON.
The JSON must exactly match the requested schema for each function call.
For sentiment: use exactly "bullish", "neutral", or "bearish".
For score: integer from -2 (very bearish) to +2 (very bullish).
Key events and red flags must be concise (max 15 words each).
"""

# ---------------------------------------------------------------------------
# BATCH mode — Haiku, fast, cost-effective for morning screener
# ---------------------------------------------------------------------------

def analyze_batch(stocks_with_news: list[dict]) -> list[dict]:
    """
    Quick sentiment classification for a list of stocks.
    Each item: {"symbol": str, "news": list[{"headline": str, "content": str, "date": str}]}
    Returns list of dicts with symbol, sentiment, summary, key_events, red_flags, score.
    Uses prompt caching on the large system prompt.
    """
    results = []
    for item in stocks_with_news:
        symbol = item.get("symbol", "")
        news_items = item.get("news", [])
        if not news_items:
            results.append({
                "symbol": symbol,
                "sentiment": "neutral",
                "summary": "No recent news found.",
                "key_events": [],
                "red_flags": [],
                "score": 0
            })
            continue

        news_text = "\n\n".join(
            f"[{n.get('date','')}] {n.get('headline','')} — {n.get('content','')}"
            for n in news_items[:8]
        )

        try:
            response = client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=400,
                system=[{
                    "type": "text",
                    "text": _SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"}
                }],
                messages=[{
                    "role": "user",
                    "content": (
                        f"Analyze recent SET news for {symbol}.\n\n"
                        f"NEWS:\n{news_text}\n\n"
                        "Respond with ONLY this JSON:\n"
                        '{"symbol":"","sentiment":"bullish|neutral|bearish","summary":"","key_events":[],"red_flags":[],"score":0}'
                    )
                }]
            )
            data = json.loads(response.content[0].text)
            data["symbol"] = symbol  # ensure symbol is set
            results.append(data)
        except Exception as e:
            results.append({
                "symbol": symbol,
                "sentiment": "neutral",
                "summary": f"Analysis error: {str(e)[:100]}",
                "key_events": [],
                "red_flags": [],
                "score": 0
            })

    return results


# ---------------------------------------------------------------------------
# DEEP mode — Opus 4.6 with adaptive thinking, on-demand per stock
# ---------------------------------------------------------------------------

def analyze_deep(
    symbol: str,
    sector: str,
    announcements: list[dict],
    fundamentals: dict,
    factor_detail: dict
) -> dict:
    """
    Deep single-stock analysis using Claude Opus 4.6 with adaptive thinking.
    Called on-demand when user clicks 'Deep Analyze' in dashboard.
    Returns a full research card dict following Ken's framework.
    """
    news_text = "\n\n".join(
        f"[{a.get('date','')}] {a.get('headline','')} — {a.get('content','')}"
        for a in announcements[:12]
    ) or "No recent announcements found."

    fund_text = "\n".join(
        f"  {k}: {v}" for k, v in (fundamentals or {}).items()
        if v is not None and k not in ("symbol", "updated_at")
    ) or "  Fundamental data not available"

    factors_text = "\n".join(
        f"  {f}: triggered on {', '.join(dates) if isinstance(dates, list) else dates}"
        for f, dates in (factor_detail or {}).items()
    ) or "  No technical factors triggered"

    prompt = f"""Perform a DEEP ANALYSIS of {symbol} (sector: {sector}) using Ken's SET framework.

TECHNICAL FACTORS THAT TRIGGERED:
{factors_text}

FUNDAMENTALS:
{fund_text}

RECENT SET ANNOUNCEMENTS:
{news_text}

Respond with ONLY this JSON (fill every field):
{{
  "symbol": "{symbol}",
  "sector": "{sector}",
  "macro_fit": "how this stock fits the current stagflation regime",
  "filters_passed": [list of filters passed: non_discretionary / pricing_power / inflation_protected],
  "filters_failed": [list of filters failed],
  "growth_category": "A/B/C/D/E/F",
  "growth_category_reason": "one sentence why",
  "sentiment": "bullish/neutral/bearish",
  "summary": "2-3 sentence plain English assessment",
  "key_events": ["event1", "event2"],
  "red_flags": ["flag1"],
  "primary_catalyst": "the single biggest upcoming catalyst",
  "catalyst_score": 0,
  "conviction_score": 0,
  "position_size_pct": "0-20%",
  "entry_note": "suggested entry approach",
  "stop_loss_note": "what would invalidate the thesis",
  "score": 0
}}"""

    full_text = ""
    try:
        with client.messages.stream(
            model="claude-opus-4-6",
            max_tokens=1200,
            thinking={"type": "adaptive"},
            system=[{
                "type": "text",
                "text": _SYSTEM_PROMPT,
                "cache_control": {"type": "ephemeral"}
            }],
            messages=[{"role": "user", "content": prompt}]
        ) as stream:
            for block in stream:
                pass
            final = stream.get_final_message()

        for block in final.content:
            if block.type == "text":
                full_text = block.text
                break

        return json.loads(full_text)

    except json.JSONDecodeError:
        return {
            "symbol": symbol,
            "sector": sector,
            "sentiment": "neutral",
            "summary": full_text[:500] if full_text else "Analysis failed.",
            "key_events": [],
            "red_flags": [],
            "conviction_score": 0,
            "score": 0
        }
    except Exception as e:
        return {
            "symbol": symbol,
            "sector": sector,
            "sentiment": "neutral",
            "summary": f"Error: {str(e)[:200]}",
            "key_events": [],
            "red_flags": [],
            "conviction_score": 0,
            "score": 0
        }


def filter_by_sentiment(results: list[dict], news_db: dict, mode: str) -> list[dict]:
    """Add AI batch summaries to screener results and optionally filter by sentiment."""
    stocks_with_news = [
        {"symbol": r["symbol"], "news": news_db.get(r["symbol"], [])}
        for r in results
    ]
    ai_results = {a["symbol"]: a for a in analyze_batch(stocks_with_news)}

    enriched = []
    for stock in results:
        sym = stock["symbol"]
        ai = ai_results.get(sym, {"sentiment": "neutral", "summary": "", "score": 0,
                                  "key_events": [], "red_flags": []})
        stock.update({
            "ai_summary":  ai.get("summary", ""),
            "sentiment":   ai.get("sentiment", "neutral"),
            "ai_score":    ai.get("score", 0),
            "key_events":  ai.get("key_events", []),
            "red_flags":   ai.get("red_flags", []),
        })
        if mode == "bullish_only" and ai.get("sentiment") == "bearish":
            continue
        enriched.append(stock)

    enriched.sort(key=lambda x: (x["factors_matched"], x.get("ai_score", 0)), reverse=True)
    return enriched
