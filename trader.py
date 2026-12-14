"""Intraday PAPER trading simulator for NSE stocks. It never places real orders.

Setup (once):
    pip install yfinance pandas

Use:
    python trader.py backtest --capital 100000            # last few trading days
    python trader.py live --capital 100000                # run during market hours
    python trader.py tune --capital 100000                # try other exit settings
    python trader.py backtest --capital 100000 --interval 5m --days 60

Downloaded candles are kept in ./data, so your history grows each day you run it.
"""
import argparse
import itertools
import os
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from datetime import time as clock

import pandas as pd

IST = timezone(timedelta(hours=5, minutes=30))
DATA_DIR = "data"

# Liquid large caps. Edit freely (NSE symbols).
WATCHLIST = """RELIANCE TCS HDFCBANK ICICIBANK INFY SBIN BHARTIARTL ITC LT KOTAKBANK
AXISBANK HINDUNILVR BAJFINANCE MARUTI SUNPHARMA TITAN ASIANPAINT HCLTECH WIPRO
ULTRACEMCO NTPC POWERGRID ONGC TATASTEEL JSWSTEEL HINDALCO COALINDIA ADANIENT
ADANIPORTS M&M BAJAJFINSV TECHM NESTLEIND GRASIM CIPLA DRREDDY EICHERMOT
HEROMOTOCO APOLLOHOSP INDUSINDBK BPCL TATACONSUM BRITANNIA SBILIFE HDFCLIFE""".split()

STRATEGIES = ["momentum", "open_high", "open_low", "breakout"]


@dataclass
class Settings:
    strategy: str = "momentum"
    rising: float = 60         # momentum: % of candles that must rise (more than this)
    window_min: int = 15        # watch 09:15 to 09:30 before deciding
    tolerance: float = 0.05     # % by which price may miss open and still count
    stop: float = 0.5           # sell if price falls this % below buy price
    target: float = 1.0         # once up this %, start trailing
    trail: float = 0.3          # then sell if it falls this % from its peak
    max_positions: int = 5      # money is split equally into this many slots
    slippage: float = 0.05      # % worse fill on each buy and sell
    square_off: clock = clock(15, 10)


def charges(buy_value, sell_value):
    """Approximate NSE intraday equity charges (discount broker), in rupees."""
    turnover = buy_value + sell_value
    brokerage = min(20, buy_value * 0.0003) + min(20, sell_value * 0.0003)
    stt = sell_value * 0.00025
    exchange = turnover * 0.0000307
    sebi = turnover * 0.000001
    stamp = buy_value * 0.00003
    gst = 0.18 * (brokerage + exchange + sebi)
    return brokerage + stt + exchange + sebi + stamp + gst


# ---------- data ----------

def download(symbols, interval, days):
    import yfinance as yf
    # Yahoo only gives a short history of 1-minute candles (about a week per request)
    days = min(days, 8 if interval == "1m" else 60)
    raw = yf.download([s + ".NS" for s in symbols], period=f"{days}d", interval=interval,
                      group_by="ticker", auto_adjust=False, progress=False, threads=True)
    result = {}
    for s in symbols:
        try:
            df = raw[s + ".NS"].dropna(subset=["Open", "High", "Low", "Close"])
        except KeyError:
            continue
        if df.empty:
            continue
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
        result[s] = df
    return result


def load(symbols, interval, days):
    """Download, merge with what is already saved, and save again."""
    folder = os.path.join(DATA_DIR, interval)
    os.makedirs(folder, exist_ok=True)
    fresh = download(symbols, interval, days)
    result = {}
    for s in symbols:
        path = os.path.join(folder, s + ".csv")
        parts = []
        if os.path.exists(path):
            parts.append(pd.read_csv(path, index_col=0, parse_dates=True))
        if s in fresh:
            parts.append(fresh[s])
        if not parts:
            continue
        df = pd.concat(parts)
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.to_csv(path)
        result[s] = df
    return result


# ---------- strategy ----------

def find_entry(day, cfg):
    """Return the position of the candle where we would buy, or None.
    Only information from earlier candles is used."""
    start = datetime.combine(day.index[0].date(), clock(9, 15))
    end = start + timedelta(minutes=cfg.window_min)
    first = day[(day.index >= start) & (day.index < end)]
    if first.empty or first.index[0] != start:
        return None
    after = day.index.searchsorted(end)
    if after >= len(day):
        return None

    open_price = first["Open"].iloc[0]
    tol = cfg.tolerance / 100
    if cfg.strategy == "momentum":      # rose most of the time and is above the open
        previous = first["Close"].shift(1).fillna(open_price)
        rising = (first["Close"] > previous).mean() * 100
        return after if rising > cfg.rising and first["Close"].iloc[-1] > open_price else None
    if cfg.strategy == "open_high":     # never traded above the open
        return after if first["High"].max() <= open_price * (1 + tol) else None
    if cfg.strategy == "open_low":      # never traded below the open
        return after if first["Low"].min() >= open_price * (1 - tol) else None

    # breakout: a candle closes above the opening-window high, buy on the next one
    ceiling = first["High"].max()
    for i in range(after, len(day) - 1):
        if day.index[i].time() >= clock(14, 0):
            break
        if day["Close"].iloc[i] > ceiling:
            return i + 1
    return None


def run_trade(day, i, cfg):
    """Walk forward candle by candle from the buy. Returns (buy, sell, time, reason)."""
    slip = cfg.slippage / 100
    buy = day["Open"].iloc[i] * (1 + slip)
    peak = buy
    for when, c in day.iloc[i:].iterrows():
        if when.time() >= cfg.square_off:
            return buy, c["Open"] * (1 - slip), when, "end of day"
        armed = peak >= buy * (1 + cfg.target / 100)
        level = buy * (1 - cfg.stop / 100)
        reason = "stop loss"
        if armed:
            level, reason = peak * (1 - cfg.trail / 100), "trailing exit"
        if c["Low"] <= level:
            # if the candle opened below the level, we only get the open price
            return buy, min(level, c["Open"]) * (1 - slip), when, reason
        peak = max(peak, c["High"])
    return buy, None, day.index[-1], "still holding"


def simulate_day(data, date, capital, cfg):
    candidates = []
    for symbol, df in data.items():
        day = df[df.index.date == date]
        if day.empty:
            continue
        i = find_entry(day, cfg)
        if i is None or day.index[i].time() >= cfg.square_off:
            continue
        early = day.iloc[: max(1, int((day.index < day.index[0] + timedelta(minutes=cfg.window_min)).sum()))]
        liquidity = (early["Close"] * early["Volume"]).sum()
        candidates.append((day.index[i], -liquidity, symbol, day, i))

    trades = []
    slot = capital / cfg.max_positions
    for when, _, symbol, day, i in sorted(candidates, key=lambda x: x[:3]):
        if len(trades) >= cfg.max_positions:
            break
        buy, sell, sold_at, reason = run_trade(day, i, cfg)
        qty = int(slot // (buy * 1.001))     # whole shares, small buffer for charges
        if qty < 1:
            continue
        mark = sell if sell is not None else day["Close"].iloc[-1]
        cost = charges(qty * buy, qty * mark)
        trades.append(dict(
            date=date, symbol=symbol, qty=qty,
            bought_at=when.strftime("%H:%M"), buy=round(buy, 2),
            sold_at=sold_at.strftime("%H:%M") if sell is not None else "",
            sell=round(mark, 2), reason=reason, charges=round(cost, 2),
            net_profit=round(qty * (mark - buy) - cost, 2)))
    return trades


def backtest(data, dates, capital, cfg):
    """Each day starts with the same capital."""
    trades = []
    for d in dates:
        trades += simulate_day(data, d, capital, cfg)
    return trades


def trading_dates(data):
    return sorted({d for df in data.values() for d in df.index.date})


def report(trades, dates, capital):
    if not trades:
        print("No trades matched.")
        return
    t = pd.DataFrame(trades)
    print(t.drop(columns=["date"]).to_string(index=False) if len(dates) == 1
          else t.to_string(index=False))
    daily = t.groupby("date")["net_profit"].sum().reindex(dates, fill_value=0)
    print("\nProfit per day (after charges and slippage):")
    for d, p in daily.items():
        print(f"  {d}   Rs {p:>10,.2f}   ({p / capital * 100:+.2f}%)")
    print(f"\nTotal: Rs {daily.sum():,.2f} over {len(dates)} day(s), "
          f"average Rs {daily.mean():,.2f} a day on Rs {capital:,.0f}")
    print(f"Trades: {len(t)}, winners: {(t.net_profit > 0).mean() * 100:.0f}%, "
          f"charges paid: Rs {t.charges.sum():,.2f}")


# ---------- commands ----------

def cmd_backtest(args, cfg):
    data = load(WATCHLIST, args.interval, args.days)
    dates = trading_dates(data)[-args.days:]
    if not dates:
        raise SystemExit("No data received. Check your internet connection.")
    trades = backtest(data, dates, args.capital, cfg)
    report(trades, dates, args.capital)
    if trades:
        pd.DataFrame(trades).to_csv("trades.csv", index=False)
        print("Saved every trade to trades.csv")
    print("\nSame days, all entry rules:")
    for name in STRATEGIES:
        rows = backtest(data, dates, args.capital, replace(cfg, strategy=name))
        print(f"  {name:<10} {len(rows):>4} trades   net Rs {sum(r['net_profit'] for r in rows):>10,.2f}")


def cmd_live(args, cfg):
    seen = set()
    trades = []
    print(f"Paper trading with Rs {args.capital:,.0f}, strategy {cfg.strategy}. Ctrl+C to stop.")
    while True:
        now = datetime.now(IST)
        if now.weekday() >= 5:
            raise SystemExit("Weekend: market closed.")
        try:
            data = load(WATCHLIST, "1m", 1)
            today = now.date()
            # drop the candle that is still forming
            cutoff = now.replace(tzinfo=None, second=0, microsecond=0)
            done = {s: df[df.index < cutoff] for s, df in data.items()}
            trades = simulate_day(done, today, args.capital, cfg)
            for t in trades:
                if ("buy", t["symbol"]) not in seen:
                    seen.add(("buy", t["symbol"]))
                    print(f"{t['bought_at']}  BUY  {t['qty']} {t['symbol']} @ {t['buy']}")
                if t["sold_at"] and ("sell", t["symbol"]) not in seen:
                    seen.add(("sell", t["symbol"]))
                    print(f"{t['sold_at']}  SELL {t['qty']} {t['symbol']} @ {t['sell']} "
                          f"({t['reason']}) net Rs {t['net_profit']}")
            latest = max((df.index[-1] for df in done.values() if len(df)), default=None)
            total = sum(t["net_profit"] for t in trades)
            print(f"[{now:%H:%M}] data up to {latest:%d %b %H:%M}, P&L so far Rs {total:,.2f}"
                  if latest is not None else f"[{now:%H:%M}] waiting for data")
        except Exception as e:  # keep running through network hiccups
            print("Data problem, retrying:", e)
        if now.time() >= clock(15, 45):
            break
        time.sleep(60)
    print("\n===== End of day =====")
    report(trades, [now.date()], args.capital)
    if trades:
        pd.DataFrame(trades).to_csv(f"trades_{now.date()}.csv", index=False)


def cmd_tune(args, cfg):
    data = load(WATCHLIST, args.interval, args.days)
    dates = trading_dates(data)[-args.days:]
    if len(dates) < 4:
        raise SystemExit("Need at least 4 days of data to tune.")
    split = int(len(dates) * 0.7)
    old, new = dates[:split], dates[split:]
    results = []
    for strategy, stop, target, trail in itertools.product(
            STRATEGIES, [0.3, 0.5, 0.8], [0.8, 1.0, 1.5], [0.2, 0.3, 0.5]):
        c = replace(cfg, strategy=strategy, stop=stop, target=target, trail=trail)
        score = sum(t["net_profit"] for t in backtest(data, old, args.capital, c))
        results.append((score, c))
    results.sort(key=lambda x: x[0], reverse=True)

    print(f"Picked on {len(old)} older days, then checked on {len(new)} newer days it never saw.\n")
    print("strategy    stop target trail   older days   newer days")
    base = [(sum(t["net_profit"] for t in backtest(data, old, args.capital, cfg)), cfg)]
    for score, c in results[:5] + base:
        check = sum(t["net_profit"] for t in backtest(data, new, args.capital, c))
        print(f"{c.strategy:<10} {c.stop:>5} {c.target:>6} {c.trail:>5} {score:>12,.0f} {check:>12,.0f}")
    print("\nThe last row is your current setting. Only trust a change that also does well "
          "on the newer days, ideally with 30+ days of data.")


def main():
    p = argparse.ArgumentParser(description="Intraday paper trading simulator (NSE)")
    p.add_argument("command", choices=["backtest", "live", "tune"])
    p.add_argument("--capital", type=float, default=100000)
    p.add_argument("--strategy", choices=STRATEGIES, default="momentum")
    p.add_argument("--interval", choices=["1m", "5m"], default="1m")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--stop", type=float, default=0.5)
    p.add_argument("--target", type=float, default=1.0)
    p.add_argument("--trail", type=float, default=0.3)
    args = p.parse_args()
    cfg = Settings(strategy=args.strategy, stop=args.stop, target=args.target, trail=args.trail)
    {"backtest": cmd_backtest, "live": cmd_live, "tune": cmd_tune}[args.command](args, cfg)


if __name__ == "__main__":
    main()
