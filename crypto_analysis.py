"""История дневных котировок Coinbase Exchange."""

from datetime import datetime, timedelta, timezone
from math import isfinite

import requests
import streamlit as st

ASSETS = {
    "Bitcoin (BTC)": "BTC",
    "Ethereum (ETH)": "ETH",
    "Solana (SOL)": "SOL",
    "XRP (XRP)": "XRP",
    "Cardano (ADA)": "ADA",
    "Dogecoin (DOGE)": "DOGE",
    "Litecoin (LTC)": "LTC",
}
DAY = 86400
API = "https://api.exchange.coinbase.com/products"


@st.cache_data(ttl=600, show_spinner=False)
def load_history(asset: str, days: int, end: datetime) -> list:
    start = end - timedelta(days=days)
    response = requests.get(
        f"{API}/{asset}-USD/candles",
        params={"start": start.isoformat(), "end": end.isoformat(), "granularity": DAY},
        timeout=(4, 10),
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        raise ValueError("Ожидался список котировок")
    first, last = int(start.timestamp()), int(end.timestamp())
    quotes = {}
    for row in payload:
        if not isinstance(row, list) or len(row) < 5:
            raise ValueError("Некорректная запись котировок")
        stamp = int(row[0])
        if first <= stamp < last and stamp % DAY == 0:
            low, high, opening, close = map(float, row[1:5])
            if not all(isfinite(x) and x > 0 for x in (low, high, opening, close)):
                raise ValueError("Некорректные цены")
            if not low <= min(opening, close) <= max(opening, close) <= high:
                raise ValueError("Некорректный диапазон цен")
            quotes[stamp] = (stamp, low, high, opening, close)
    return [quotes[stamp] for stamp in sorted(quotes)]


def summarize(quotes: list) -> tuple:
    opening, closing = quotes[0][3], quotes[-1][4]
    return (closing, (closing / opening - 1) * 100,
            min(row[1] for row in quotes), max(row[2] for row in quotes))


def render_crypto() -> None:
    st.title("📈 Анализ курса криптовалют")
    st.caption("Котировки Coinbase Exchange в USD. Учитываются только завершённые дни (UTC).")
    left, right = st.columns(2)
    asset = ASSETS[left.selectbox("Криптовалюта", list(ASSETS))]
    days = right.selectbox("Период", [7, 30, 90], index=1, format_func=lambda value: f"{value} дн.")
    end = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    try:
        with st.spinner("Загружаю историю курса…"):
            quotes = load_history(asset, days, end)
    except requests.HTTPError as error:
        if error.response is not None and error.response.status_code == 429:
            st.warning("Coinbase ограничила частоту запросов. Попробуй немного позже.")
        else:
            st.error("Coinbase не отдала историю курса. Попробуй позже.")
        return
    except requests.RequestException:
        st.error("Не удалось подключиться к Coinbase. Проверь интернет и попробуй снова.")
        return
    except (ValueError, TypeError, OverflowError):
        st.error("Coinbase вернула данные в неожиданном формате.")
        return

    if not quotes:
        st.info("За этот период данных нет. Попробуй другой период или валюту.")
        return
    if len(quotes) < days:
        st.warning(f"Доступно {len(quotes)} из {days} дней. Показатели рассчитаны по доступным данным.")
    closing, change, low, high = summarize(quotes)
    for col, label, value in zip(
        st.columns(4),
        ("Последнее закрытие", "Изменение за период", "Минимум", "Максимум"),
        (f"${closing:,.2f}", f"{change:+.2f}%", f"${low:,.2f}", f"${high:,.2f}"),
    ):
        col.metric(label, value)

    by_day = {datetime.fromtimestamp(row[0], timezone.utc).date(): row[4] for row in quotes}
    dates = [(end - timedelta(days=offset)).date() for offset in range(days, 0, -1)]
    st.line_chart({"Дата (UTC)": dates, "Закрытие (USD)": [by_day.get(day) for day in dates]},
                  x="Дата (UTC)", y="Закрытие (USD)")
    st.caption(f"Последнее доступное закрытие: {max(by_day):%d.%m.%Y}. "
               "Изменение: от открытия первого доступного дня до последнего закрытия.")
