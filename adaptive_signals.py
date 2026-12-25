"""Closed-hour six-coin forecasts and adaptive cash sizing. No account access."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

from ml_strategy import (build_features, dynamic_probability_threshold, estimate_payoff_stats,
                         expected_value, fetch_fear_greed, make_fng_features, make_model)
from portfolio_profiles import SIX_COIN_V2

SYMBOLS = tuple(SIX_COIN_V2.symbols)
HORIZONS = {s: profile.horizon for s, profile in SIX_COIN_V2.symbols.items()}
MODES = ("cash", "control_20", "top24_20", "top14_20", "dual_20")
HOUR = pd.Timedelta(hours=1)
FIELDS = ["Open", "High", "Low", "Close", "Volume"]


@dataclass(frozen=True)
class Snapshot:
    hour: pd.Timestamp  # UTC decision hour. The preceding bar is the last input.
    fraction: float
    gainers: int | None
    buys: tuple[str, ...]
    prob: dict[str, float]
    scores: dict[str, float]
    problems: tuple[str, ...]


def _hour(value):
    t = pd.Timestamp.now(tz="UTC") if value is None else pd.Timestamp(value)
    return (t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t).floor("h")


def _closed_bars(raw, hour):
    bars = raw[FIELDS].copy()
    if bars.index.tz is not None:
        bars.index = bars.index.tz_convert("UTC").tz_localize(None)
    bars = bars.loc[(bars.index < hour) & (bars.index == bars.index.floor("h"))].dropna()
    if (bars.empty or not bars.index.is_unique or not bars.index.is_monotonic_increasing
            or bars.index[-1] != hour - HOUR):
        raise ValueError("missing or unordered closed bars")
    if (not np.isfinite(bars.to_numpy()).all() or (bars[FIELDS[:4]] <= 0).any().any()
            or (bars.Volume < 0).any() or (bars.High < bars.Low).any()):
        raise ValueError("invalid OHLCV prices")
    return bars


def _sentiment(fng, hour):
    """Place yesterday's observation on today's rows, even before today's release."""
    last_day = (hour - HOUR).normalize()
    days = pd.date_range(last_day - pd.Timedelta(days=751), last_day)
    history = fng.reindex(days).astype(float)
    history = history.where(history.between(0., 100.))
    if history.iloc[-31:-1].isna().any():
        raise ValueError("missing prior daily sentiment")
    return make_fng_features(history), float(history.iloc[-2])


def _forecast(bars, hour, fng_features, horizon):
    """Fit on at most 720 days of labels already known at this hour."""
    times = bars.index
    x = build_features(bars).join(fng_features.reindex(times, method="ffill")).to_numpy()
    valid = np.isfinite(x).all(axis=1)
    # Align by exact timestamp. Missing bars must never shorten a label horizon.
    future = bars.Close.reindex(times + horizon * HOUR).to_numpy() / bars.Close.to_numpy() - 1
    lo = times.searchsorted(hour - pd.Timedelta(days=720))
    hi = times.searchsorted(hour - horizon * HOUR)
    keep = valid[lo:hi] & np.isfinite(future[lo:hi])
    if not valid[-1] or keep.sum() < 1000:
        raise ValueError("insufficient model data")
    model = make_model("logistic")
    model.fit(x[lo:hi][keep], (future[lo:hi][keep] > 0).astype(int))
    prob = float(model.predict_proba(x[-1:])[0, 1])
    win, loss = estimate_payoff_stats(future[lo:hi], keep)
    vol = float(bars.Close.pct_change(fill_method=None).tail(72).std())
    if not np.isfinite([prob, win, loss, vol]).all() or not 0 <= prob <= 1 or win + loss <= 0:
        raise ValueError("invalid forecast")
    return prob, win, loss, max(vol, 1.e-6)


def _entry_score(symbol, forecast):
    prob, win, loss, vol = forecast
    profile = SIX_COIN_V2.symbols[symbol]
    # Preserve the conservative training-study hurdle on every spot buy.
    # The final term raises the entry bar only. No margin is requested.
    cost = .004 + .008 + .0015 + (1 + profile.horizon // 4) * .0004
    threshold = dynamic_probability_threshold(profile.buy_thr, win, loss, cost)
    if prob > threshold:
        return expected_value(prob, win, loss, cost) / vol
    return None


def _gates(closes, hour, mode):
    """Evaluate all six endpoints together and exclude ties across third place."""
    last = hour - HOUR
    day_end = hour.normalize() - HOUR
    prior = day_end - pd.Timedelta(days=28)
    endpoints = closes.reindex([day_end, prior])
    gainers = None if endpoints.isna().any().any() else int((endpoints.iloc[0] > endpoints.iloc[1]).sum())
    prices = closes.reindex([last, last - 24 * HOUR, last - 14 * 24 * HOUR])
    if prices.isna().any().any():
        return gainers, None
    eligible = set(SYMBOLS) if mode in MODES and mode != "cash" else set()
    for i, target in ((1, "top24_20"), (2, "top14_20")):
        if mode in (target, "dual_20"):
            returns = prices.iloc[0] / prices.iloc[i] - 1
            rank = returns.rank(method="max", ascending=False)
            eligible.intersection_update(rank[rank <= 3].index)
    return gainers, eligible


def snapshot(mode, hour, histories, fng):
    """Evaluate a UTC decision hour. Exit probabilities survive an entry pause."""
    hour = _hour(hour)
    problems, bars, prob, scores = [], {}, {}, {}
    for symbol in SYMBOLS:
        try:
            bars[symbol] = _closed_bars(histories[symbol], hour)
        except (KeyError, AttributeError, TypeError, ValueError):
            problems.append(f"{symbol} missing, stale or invalid candles")
    gainers, eligible = None, set()
    if len(bars) == len(SYMBOLS):
        closes = pd.DataFrame({s: b.Close for s, b in bars.items()})
        gainers, eligible = _gates(closes, hour, mode)
        if eligible is None:
            problems.append("Incomplete strength rankings")
            eligible = set()
    if mode not in MODES:
        problems.append("Unknown or unavailable monthly policy")
    fraction = .11 if gainers is not None and gainers >= 4 else .09
    try:
        fng_features, fear = _sentiment(fng, hour)
    except (AttributeError, KeyError, TypeError, ValueError):
        problems.append("Unavailable or stale sentiment")
        return Snapshot(hour, fraction, gainers, (), {}, {}, tuple(problems))
    for symbol, frame in bars.items():
        try:
            forecast = _forecast(frame, hour, fng_features, HORIZONS[symbol])
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            problems.append(f"{symbol} model unavailable")
            continue
        prob[symbol] = forecast[0]
        if symbol in eligible and not 25 <= fear < 40:
            score = _entry_score(symbol, forecast)
            if score is not None and np.isfinite(score):
                scores[symbol] = score
    buys = tuple(sorted(scores, key=scores.get, reverse=True))
    return Snapshot(hour, fraction, gainers, buys, prob, scores, tuple(problems))


def live_snapshot(mode: str | None, now=None) -> Snapshot:
    """Fetch public Yahoo USD candles and lagged sentiment for one invocation."""
    hour = _hour(now)
    histories = {}
    for symbol in SYMBOLS:
        try:
            histories[symbol] = yf.Ticker(symbol).history(
                period="720d", interval="1h", timeout=20, raise_errors=True)
        except Exception:
            # A missing series blocks entries. Still evaluate the other exits.
            continue
    try:
        fng = fetch_fear_greed()
    except Exception:
        fng = None
    result = snapshot(mode, hour, histories, fng)
    if now is None and _hour(None) != hour:
        return Snapshot(hour, .09, None, (), {}, {}, ("Scan crossed the UTC hour boundary",))
    return result
