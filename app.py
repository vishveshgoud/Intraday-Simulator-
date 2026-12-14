"""Phone-friendly view of the paper trading simulator. No real orders are placed."""
from datetime import datetime
from datetime import time as clock

import pandas as pd
import streamlit as st

import trader as t

st.set_page_config(page_title="Paper Trader", page_icon="📈")
st.title("📈 Paper Trader")

capital = st.number_input("Money to invest (Rs)", 10000, 10000000, 100000, 10000)
with st.expander("Strategy settings"):
    strategy = st.selectbox("Buy rule", t.STRATEGIES,
                            format_func=lambda s: s.replace("_", " = ") if "_" in s else s)
    rising = 60
    if strategy == "momentum":
        rising = st.slider("Minutes rising in first 15, more than %", 50, 80, 60, 5)
    stop = st.slider("Stop loss %", 0.2, 2.0, 0.5, 0.1)
    target = st.slider("Start trailing after gain %", 0.5, 3.0, 1.0, 0.1)
    trail = st.slider("Sell on drop from peak %", 0.1, 1.0, 0.3, 0.1)
cfg = t.Settings(strategy=strategy, rising=rising, stop=stop, target=target, trail=trail)


@st.cache_data(ttl=60, show_spinner="Getting prices...")
def prices(interval, days):
    data = t.download(t.WATCHLIST, interval, days)
    if not data:
        raise RuntimeError("no data")  # errors are not cached, so a retry works
    return data


def show(trades):
    for x in trades:
        icon = "🟢" if x["net_profit"] > 0 else "🔴"
        status = (f"Sold {x['sold_at']} at {x['sell']} ({x['reason']})" if x["sold_at"]
                  else f"Holding, now {x['sell']}")
        with st.container(border=True):
            st.markdown(f"{icon} **{x['symbol']}**  ·  Rs {x['net_profit']:,.2f}")
            st.caption(f"Bought {x['qty']} at {x['buy']} ({x['bought_at']}). {status}")


today_tab, past_tab = st.tabs(["Today", "Past days"])

with today_tab:
    st.button("Refresh")
    try:
        now = datetime.now(t.IST).replace(tzinfo=None, second=0, microsecond=0)
        # leave out the candle that is still forming
        data = {s: d[d.index < now] for s, d in prices("1m", 5).items()}
        data = {s: d for s, d in data.items() if len(d)}
        date = t.trading_dates(data)[-1]
        latest = max(d.index[-1] for d in data.values())
        if date != now.date():
            st.info(f"No prices for today yet. Showing {date:%d %b}.")
        st.caption(f"Prices up to {latest:%d %b %H:%M}")
        trades = t.simulate_day(data, date, capital, cfg)
        total = sum(x["net_profit"] for x in trades)
        st.metric("Profit after charges", f"Rs {total:,.2f}", f"{total / capital * 100:+.2f}%")
        if trades:
            show(trades)
        elif date == now.date() and now.time() < clock(9, 31):
            st.write("Still watching the opening. First buys are at 9:30.")
        else:
            st.write("No stock matched the buy rule.")
    except Exception as e:
        st.error(f"Could not get prices. Try Refresh in a minute. ({e})")

with past_tab:
    days = st.slider("How many trading days", 5, 55, 30)
    # momentum counts one-minute moves, and only about a week of those is available
    interval = "1m" if strategy == "momentum" else "5m"
    if interval == "1m":
        st.caption("This buy rule needs 1-minute prices, so only about the last week is tested.")
    if st.button("Run backtest"):
        try:
            data = prices(interval, 60)
            today = datetime.now(t.IST).date()
            dates = [d for d in t.trading_dates(data) if d < today][-days:]
            trades = t.backtest(data, dates, capital, cfg)
            if not trades:
                st.write("No trades matched.")
            else:
                frame = pd.DataFrame(trades)
                daily = frame.groupby("date")["net_profit"].sum().reindex(dates, fill_value=0)
                st.metric(f"Total over {len(dates)} days", f"Rs {daily.sum():,.2f}",
                          f"Rs {daily.mean():,.2f} a day", delta_color="off")
                st.line_chart(daily.cumsum())
                st.dataframe(frame, hide_index=True)
        except Exception as e:
            st.error(f"Could not get prices. Try again in a minute. ({e})")
