"""
Darvas Box Screener for NSE (Daily + Weekly)

Criteria:
  1. Darvas box breakout (close > box top)
  2. Close above 20 EMA and 50 EMA
  3. RSI(14) > 60
  4. Volume > average volume of last 1 week
       - Daily : avg of previous 5 sessions
       - Weekly: avg of previous 4 weeks (1 month, because 1 week = 1 candle)

Output: Entry (box top), Stop Loss (box bottom), Risk %, Targets (1:2, 1:3)

Install:  pip install yfinance pandas numpy requests
Run:      python darvas_screener.py            (Nifty 500)
          python darvas_screener.py --universe nifty200
          python darvas_screener.py --lookback 2   (breakout in last 2 bars)
"""
import argparse
import io
import os
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

URLS = {
    "nifty500": "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
    "nifty200": "https://archives.nseindia.com/content/indices/ind_nifty200list.csv",
    "nifty100": "https://archives.nseindia.com/content/indices/ind_nifty100list.csv",
    "nifty50": "https://archives.nseindia.com/content/indices/ind_nifty50list.csv",
}
HEADERS = {"User-Agent": "Mozilla/5.0"}


# ---------------------------------------------------------------- universe
def get_symbols(universe: str, custom_file: str | None = None) -> list[str]:
    if custom_file:
        return [s.strip().upper() for s in open(custom_file) if s.strip()]
    try:
        r = requests.get(URLS[universe], headers=HEADERS, timeout=30)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        syms = df["Symbol"].str.strip().tolist()
        with open("symbols.txt", "w") as f:       # cache for fallback
            f.write("\n".join(syms))
        return syms
    except Exception as e:
        if os.path.exists("symbols.txt"):
            print(f"NSE list fetch failed ({e}); using symbols.txt", file=sys.stderr)
            return [s.strip().upper() for s in open("symbols.txt") if s.strip()]
        raise


# -------------------------------------------------------------- indicators
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0)
    dn = -d.clip(upper=0)
    au = up.ewm(alpha=1 / n, adjust=False).mean()
    ad = dn.ewm(alpha=1 / n, adjust=False).mean()
    rs = au / ad.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


# ------------------------------------------------------------- darvas box
def darvas_breakouts(df: pd.DataFrame, confirm: int = 3):
    """
    Classic Darvas logic:
      - Box TOP    = a high that is not exceeded for `confirm` bars
      - Box BOTTOM = after top, a low that is not broken for `confirm` bars
      - Breakout   = close above box top (box must be fully formed)
      - Breakdown  = close below box bottom -> box discarded
    Returns list of (bar_index, box_top, box_bottom) for every breakout.
    """
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values
    n = len(df)
    events = []
    if n < 10:
        return events

    phase = "top"
    cand_top, cand_bot, cnt = h[0], None, 0
    top = bot = None

    for i in range(1, n):
        if phase == "top":
            if h[i] > cand_top:
                cand_top, cnt = h[i], 0
            else:
                cnt += 1
            if cnt >= confirm:
                top = cand_top
                phase = "bottom"
                cand_bot, cnt = l[i], 0

        elif phase == "bottom":
            if h[i] > top:                    # price ran away before box formed
                phase, cand_top, cnt = "top", h[i], 0
                continue
            if l[i] < cand_bot:
                cand_bot, cnt = l[i], 0
            else:
                cnt += 1
            if cnt >= confirm:
                bot = cand_bot
                phase = "box"

        elif phase == "box":
            if c[i] > top:                    # BREAKOUT
                events.append((i, top, bot))
                phase, cand_top, cnt = "top", h[i], 0
            elif c[i] < bot:                  # breakdown, discard box
                phase, cand_top, cnt = "top", h[i], 0
    return events


# ------------------------------------------------------------- core screen
def screen_one(df: pd.DataFrame, tf: str, lookback: int, confirm: int):
    df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if len(df) < 70:
        return None

    df["EMA20"] = ema(df["Close"], 20)
    df["EMA50"] = ema(df["Close"], 50)
    df["RSI"] = rsi(df["Close"])
    vol_n = 5 if tf == "Daily" else 4
    df["VolAvg"] = df["Volume"].shift(1).rolling(vol_n).mean()

    last = df.iloc[-1]
    if not (last["Close"] > last["EMA20"] and last["Close"] > last["EMA50"]):
        return None
    if not last["RSI"] > 60:
        return None
    if not last["Volume"] > last["VolAvg"]:
        return None

    events = darvas_breakouts(df, confirm)
    if not events:
        return None
    idx, top, bot = events[-1]
    if idx < len(df) - lookback:              # breakout too old
        return None

    entry = round(top * 1.001, 2)             # buy just above box top
    sl = round(bot, 2)
    if entry <= sl:
        return None
    risk = entry - sl
    return {
        "Timeframe": tf,
        "CMP": round(last["Close"], 2),
        "BoxTop": round(top, 2),
        "BoxBottom": round(bot, 2),
        "Entry": entry,
        "StopLoss": sl,
        "Risk%": round(risk / entry * 100, 2),
        "Target1:2": round(entry + 2 * risk, 2),
        "Target1:3": round(entry + 3 * risk, 2),
        "RSI": round(last["RSI"], 1),
        "Vol/Avg": round(last["Volume"] / last["VolAvg"], 2),
        "BreakoutDate": df.index[idx].strftime("%d-%b-%Y"),
    }


def to_weekly(d: pd.DataFrame) -> pd.DataFrame:
    return d.resample("W-FRI").agg(
        {"Open": "first", "High": "max", "Low": "min",
         "Close": "last", "Volume": "sum"}
    ).dropna()


def download(symbols: list[str], period="3y", batch=100):
    out = {}
    tickers = [s + ".NS" for s in symbols]
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        print(f"Downloading {i + 1}-{i + len(chunk)} / {len(tickers)} ...", file=sys.stderr)
        data = yf.download(chunk, period=period, interval="1d", group_by="ticker",
                           auto_adjust=True, threads=True, progress=False)
        for t in chunk:
            try:
                d = data[t].dropna(how="all")
                if not d.empty:
                    out[t[:-3]] = d
            except Exception:
                pass
    return out


def send_telegram(text: str):
    token = os.environ.get("TG_TOKEN")
    chat = os.environ.get("TG_CHAT_ID")
    if not token or not chat:
        return
    for i in range(0, len(text), 3800):
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat, "text": text[i:i + 3800]},
            timeout=30,
        )


def build_message(res: pd.DataFrame) -> str:
    lines = [f"Darvas Box Signals - {datetime.now():%d %b %Y}"]
    for tf in ("Daily", "Weekly"):
        sub = res[res.Timeframe == tf]
        lines.append(f"\n{tf.upper()} ({len(sub)})")
        if sub.empty:
            lines.append("None")
        for _, r in sub.iterrows():
            lines.append(
                f"{r.Symbol} | CMP {r.CMP}\n"
                f"Entry {r.Entry} | SL {r.StopLoss} ({r['Risk%']}%)\n"
                f"T1:2 {r['Target1:2']} | T1:3 {r['Target1:3']}\n"
                f"RSI {r.RSI} | Vol x{r['Vol/Avg']}\n"
            )
    lines.append("Screener only, trade advice nahi. Chart check karke hi entry lein.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--universe", default="nifty500", choices=list(URLS))
    ap.add_argument("--file", help="custom symbols file (one NSE symbol per line)")
    ap.add_argument("--lookback", type=int, default=1,
                    help="breakout must be within last N bars (default 1 = latest bar)")
    ap.add_argument("--confirm", type=int, default=3,
                    help="bars to confirm box top/bottom (Darvas = 3)")
    args = ap.parse_args()

    symbols = get_symbols(args.universe, args.file)
    data = download(symbols)

    rows = []
    for sym, d in data.items():
        for tf, frame in (("Daily", d), ("Weekly", to_weekly(d))):
            try:
                r = screen_one(frame, tf, args.lookback, args.confirm)
            except Exception:
                r = None
            if r:
                r["Symbol"] = sym
                rows.append(r)

    if not rows:
        print("Aaj koi stock criteria match nahi kar raha.")
        send_telegram(f"Darvas Box - {datetime.now():%d %b %Y}\nAaj koi stock criteria match nahi kar raha.")
        return

    res = pd.DataFrame(rows)
    cols = ["Symbol", "Timeframe", "CMP", "Entry", "StopLoss", "Risk%",
            "Target1:2", "Target1:3", "BoxTop", "BoxBottom", "RSI",
            "Vol/Avg", "BreakoutDate"]
    res = res[cols].sort_values(["Timeframe", "Risk%"])

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    for tf in ("Daily", "Weekly"):
        sub = res[res.Timeframe == tf]
        print(f"\n===== {tf.upper()} DARVAS BREAKOUTS ({len(sub)}) =====")
        print(sub.drop(columns="Timeframe").to_string(index=False) if len(sub) else "None")

    fname = f"darvas_signals_{datetime.now():%Y%m%d}.csv"
    res.to_csv(fname, index=False)
    print(f"\nSaved: {fname}")
    send_telegram(build_message(res))


if __name__ == "__main__":
    main()
