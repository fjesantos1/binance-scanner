import subprocess
import sys

# ── Auto-install dependencies ──────────────────────────────────────────────────
def _install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

for _pkg in ["requests", "pandas", "numpy"]:
    try:
        __import__(_pkg)
    except ImportError:
        print(f"Installing {_pkg}...")
        _install(_pkg)

import requests
import pandas as pd
import numpy as np
import time

# ── Binance Futures public endpoint ───────────────────────────────────────────
BASE_URL = "https://fapi.binance.com"

INTERVAL_MAP = {
    "1d": "1d",
    "4h": "4h",
}


def get_klines(symbol: str, interval: str, limit: int = 300) -> pd.DataFrame:
    """Download OHLCV candles from Binance Futures (no API key required)."""
    url = f"{BASE_URL}/fapi/v1/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore",
    ]
    df = pd.DataFrame(resp.json(), columns=cols)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    return df


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def closed_candles(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the last (still-open) candle."""
    return df.iloc[:-1].reset_index(drop=True)


# ── Step 1: BTC D1 trend ───────────────────────────────────────────────────────
def get_btc_trend() -> tuple[str, float, float]:
    """
    Returns ('bullish'|'bearish', ema50_value, ema200_value) based on BTC D1.
    Bullish  → EMA50 > EMA200
    Bearish  → EMA50 < EMA200
    """
    df = closed_candles(get_klines("BTCUSDT", "1d", limit=250))
    df["ema50"]  = ema(df["close"], 50)
    df["ema200"] = ema(df["close"], 200)
    last = df.iloc[-1]
    trend = "bullish" if last["ema50"] > last["ema200"] else "bearish"
    return trend, last["ema50"], last["ema200"]


# ── Step 2: Fetch all active USDT-Perp symbols ────────────────────────────────
def get_all_usdt_perp_symbols() -> list[str]:
    url = f"{BASE_URL}/fapi/v1/exchangeInfo"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    return [
        s["symbol"]
        for s in resp.json()["symbols"]
        if s["quoteAsset"] == "USDT"
        and s["contractType"] == "PERPETUAL"
        and s["status"] == "TRADING"
    ]


# ── Step 3: Per-symbol analysis ───────────────────────────────────────────────
def analyse_symbol(symbol: str, btc_trend: str) -> bool:
    """
    Returns True if the symbol passes all three filters:
      1. EMA9 / EMA50 crossover on H4 in one of the last 3 closed candles,
         in the same direction as BTC trend.
      2. The close price of the crossover candle is inside the
         D1  EMA50–EMA200 zone of that symbol.
    """
    # ── D1 zone ───────────────────────────────────────────────────────────────
    df_d1 = closed_candles(get_klines(symbol, "1d", limit=250))
    df_d1["ema50"]  = ema(df_d1["close"], 50)
    df_d1["ema200"] = ema(df_d1["close"], 200)
    last_d1   = df_d1.iloc[-1]
    zone_low  = min(last_d1["ema50"], last_d1["ema200"])
    zone_high = max(last_d1["ema50"], last_d1["ema200"])

    # ── H4 crossover ──────────────────────────────────────────────────────────
    df_h4 = closed_candles(get_klines(symbol, "4h", limit=100))
    df_h4["ema9"]  = ema(df_h4["close"], 9)
    df_h4["ema50"] = ema(df_h4["close"], 50)

    # We examine the last 4 candles to detect crossovers within the last 3.
    # A crossover at index i ↔ sign of (ema9 - ema50) flips between i-1 and i.
    window = df_h4.iloc[-4:].reset_index(drop=True)  # indices 0..3

    for i in range(1, 4):          # candle i is one of the 3 most recent closed
        prev_diff = window.iloc[i - 1]["ema9"] - window.iloc[i - 1]["ema50"]
        curr_diff = window.iloc[i]["ema9"]      - window.iloc[i]["ema50"]

        bullish_cross = prev_diff < 0 and curr_diff > 0   # EMA9 crosses above EMA50
        bearish_cross = prev_diff > 0 and curr_diff < 0   # EMA9 crosses below EMA50

        direction_match = (
            (btc_trend == "bullish" and bullish_cross) or
            (btc_trend == "bearish" and bearish_cross)
        )

        if direction_match:
            cross_price = window.iloc[i]["close"]
            if zone_low <= cross_price <= zone_high:
                return True

    return False


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Binance Futures USDT-Perp Scanner")
    print("=" * 60)

    # BTC trend
    print("\n[1/3] Calculating BTC D1 trend...")
    btc_trend, btc_ema50, btc_ema200 = get_btc_trend()
    print(f"  Trend : {btc_trend.upper()}")
    print(f"  EMA50 : {btc_ema50:,.4f}")
    print(f"  EMA200: {btc_ema200:,.4f}")

    # Symbol list
    print("\n[2/3] Fetching USDT-Perp symbol list...")
    symbols = [s for s in get_all_usdt_perp_symbols() if s != "BTCUSDT"]
    print(f"  {len(symbols)} symbols found")

    # Scan
    print(f"\n[3/3] Scanning symbols (looking for {btc_trend} setups)...\n")
    passed = []
    total  = len(symbols)

    for idx, symbol in enumerate(symbols, start=1):
        label = f"  [{idx:>3}/{total}] {symbol:<20}"
        print(label, end="\r", flush=True)
        try:
            if analyse_symbol(symbol, btc_trend):
                passed.append(symbol)
                print(f"{label}  ✓ PASSED")
        except Exception as exc:
            pass  # skip symbols with data issues silently
        time.sleep(0.07)   # respect Binance rate limits

    # Results
    print("\n" + "=" * 60)
    print(f"  RESULTS  —  {btc_trend.upper()} trend  —  {len(passed)} coin(s) found")
    print("=" * 60)
    if passed:
        for s in passed:
            print(f"  • {s}")
    else:
        print("  No coins matched all filters.")
    print("=" * 60)


if __name__ == "__main__":
    main()
