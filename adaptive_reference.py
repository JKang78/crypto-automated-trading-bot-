"""Choose the adaptive spot entry filter once per UTC month.

This public-data job simulates the four *reference* accounts from the study.
Only their selected signal filter is consumed by the cash-only execution bot.
No API keys, order calls or notification code. Use --offline with saved inputs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

DEFAULT = "adaptive_reference.json"
SCHEMA = "six_coin_v2_monthly_v1"
FILTERS = ("top24_20", "top14_20", "dual_20", "control_20")
FIELDS = ("Open", "High", "Low", "Close", "Volume")
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)


def month_start(now=None):
    stamp = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp.normalize().replace(day=1)


def winner(balances):
    """Null means that the reference simulator hit its margin stop. Cash wins ties."""
    if not isinstance(balances, dict) or set(balances) != {"cash", *FILTERS}:
        raise ValueError("Incomplete adaptive reference balances")
    if balances["cash"] != 100:
        raise ValueError("Missing $100 cash benchmark")
    best = "cash"
    for name in FILTERS:
        value = balances[name]
        if value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid adaptive reference balance")
        if value > balances[best]:
            best = name
    return best


def validate_reference(data, now=None):
    decision = month_start(now)
    if (not isinstance(data, dict) or data.get("schema") != SCHEMA or
            data.get("decision") != str(decision.date()) or
            data.get("start") != str((decision - pd.DateOffset(months=12)).date())):
        raise ValueError("Incorrect or stale adaptive monthly reference")
    selected = winner(data.get("balances"))
    if data.get("selected") != selected:
        raise ValueError("Adaptive decision disagrees with reference balances")
    return selected


def read_reference(path=DEFAULT, now=None):
    """Require a valid current UTC decision. Callers must disable buys on failure."""
    return validate_reference(json.loads(Path(path).read_text()), now)


def write_reference(path, data, now=None):
    validate_reference(data, now)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as output:
        output.write(serialized)
    Path(output.name).replace(path)


def _get(session, url, **params):
    for attempt in range(3):
        try:
            response = session.get(url, params=params, timeout=(6, 18))
            if response.status_code >= 500 and attempt < 2:
                time.sleep(2**attempt)
                continue
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def _archive(session, pair, day, daily=False):
    period, suffix = ("daily", "%Y-%m-%d") if daily else ("monthly", "%Y-%m")
    stem = f"{pair}-1h-{day.strftime(suffix)}"
    url = f"https://data.binance.vision/data/spot/{period}/klines/{pair}/1h/{stem}.zip"
    content = _get(session, url).content
    with ZipFile(BytesIO(content)) as archive:
        info = archive.getinfo(stem+".csv")
        if info.file_size > 2_000_000:
            raise ValueError("Oversized kline archive")
        with archive.open(info) as source:
            return pd.read_csv(source, header=None, usecols=range(6))


def _last_month(session, pair, start, end):
    """Daily public archives bridge the monthly release delay.

    If even the latest daily archive is pending, request just those completed
    hours via public klines. Blocked or partial data leave the job unsuccessful.
    """
    chunks = []
    for day in pd.date_range(start, end, freq="D", inclusive="left"):
        try:
            chunks.append(_archive(session, pair, day, daily=True))
        except requests.HTTPError as error:
            if error.response.status_code != 404 or end - day > 2*DAY:
                raise
            bars = _get(session, "https://api.binance.com/api/v3/klines", symbol=pair,
                        interval="1h", startTime=day.value//1_000_000,
                        endTime=end.value//1_000_000-1, limit=1000).json()
            chunks.append(pd.DataFrame([b[:6] for b in bars]))
            break
    return pd.concat(chunks, ignore_index=True)


def _parse_bars(raw):
    raw = raw.copy()
    raw.columns = ["time", *FIELDS]
    # Spot archives use microseconds since 2025, REST defaults to milliseconds.
    ticks = pd.to_numeric(raw.pop("time")).astype("int64")
    raw.index = pd.to_datetime(ticks.where(ticks < 10**15, ticks // 1000), unit="ms")
    return raw.astype(float)


def history(coin, start, decision):
    chunks = []
    pair = coin+"USDT"
    with requests.Session() as session:
        for month in pd.date_range(start, decision, freq="MS", inclusive="left"):
            try:
                chunk = _archive(session, pair, month)
            except requests.HTTPError as error:
                if error.response.status_code != 404 or month + pd.DateOffset(months=1) != decision:
                    raise
                chunk = _last_month(session, pair, month, decision)
            chunks.append(chunk)
    return _parse_bars(pd.concat(chunks, ignore_index=True))


def public_sentiment():
    with requests.Session() as session:
        items = _get(session, "https://api.alternative.me/fng/", limit=0, format="json").json()["data"]
    return pd.Series([float(item["value"]) for item in items],
                     index=pd.to_datetime([int(item["timestamp"]) for item in items],
                                          unit="s")).sort_index()


def _validated_candles(df, start, decision):
    frame = df.loc[(df.index >= start) & (df.index < decision), list(FIELDS)]
    expected = pd.date_range(start, decision, freq="h", inclusive="left")
    if (not frame.index.equals(expected) or not np.isfinite(frame.to_numpy()).all() or
            (frame.Volume < 0).any() or (frame.Low <= 0).any() or
            (frame.Low > frame[["Open", "Close"]].min(axis=1)).any() or
            (frame.High < frame[["Open", "Close"]].max(axis=1)).any()):
        raise ValueError("Incomplete or invalid reference price history")
    return frame


def _validated_sentiment(fng, start, decision):
    fng = fng.loc[(fng.index >= start) & (fng.index < decision)]
    # Preserve the original series' observation lag over its known 2024 gap.
    expected = pd.date_range(start, decision, freq="D", inclusive="left")
    gap = pd.Timestamp("2024-10-26")
    if gap not in fng.index:
        expected = expected[expected != gap]
    if not fng.index.equals(expected) or not fng.between(0, 100).all():
        raise ValueError("Incomplete or invalid sentiment history")
    return fng


def forecasts(df, fng, horizon, begin, decision):
    """Same daily fits as research_profit_forecasts, limited to the review window."""
    from ml_strategy import build_features, estimate_payoff_stats, make_fng_features, make_model
    from research_profit_forecasts import training_bounds

    times = df.index
    x = build_features(df).join(make_fng_features(fng).reindex(times, method="ffill")).to_numpy()
    valid = np.isfinite(x).all(axis=1)
    future = df.Close.reindex(times + horizon*HOUR).to_numpy() / df.Close.to_numpy() - 1
    eligible = valid & np.isfinite(future)
    output = np.full((len(times), 3), np.nan)
    for day in pd.date_range(begin - DAY, decision, freq="D", inclusive="left"):
        lo, hi = training_bounds(times, day, horizon)
        keep = eligible[lo:hi]
        if keep.sum() < 1000:
            raise ValueError("Insufficient known targets at reference refit")
        model = make_model("logistic")
        model.fit(x[lo:hi][keep], (future[lo:hi][keep] > 0).astype(int))
        a, b = times.searchsorted([day, day + DAY])
        indices = np.flatnonzero(valid[a:b]) + a
        if len(indices):
            output[indices, 0] = model.predict_proba(x[indices])[:, 1]
            output[indices, 1:] = estimate_payoff_stats(future[lo:hi], keep)
    frame = pd.DataFrame(output, index=times, columns=["prob", "win", "loss"])
    frame["vol"] = df.Close.pct_change(fill_method=None).rolling(72).std().clip(lower=1.e-6)
    frame["fear"] = fng.shift(1).reindex(times.normalize()).to_numpy()
    result = frame.shift(freq="h").loc[begin:decision-HOUR]
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Unusable reference forecasts")
    return result


def evaluate(panel, close, begin, decision):
    from research_paper_rules import dual_strength
    from research_profit_study import Rule, select, simulate

    masks = dual_strength(close, panel["time"])
    raw = select(panel, Rule())
    balances = {"cash": 100.}
    for name in FILTERS:
        tag = name.split("_")[0]
        allowed = masks["valid"].to_numpy()[:,None]
        if tag != "control":
            allowed = allowed & masks[tag].to_numpy()
        scores = np.where(allowed, raw, -np.inf)
        stats, _ = simulate(panel, scores, Rule(name, fraction=.20), begin, decision,
                            bump_minimum=False)
        balances[name] = None if stats["halted"] else float(stats["final"])
    return dict(schema=SCHEMA, start=str(begin.date()), decision=str(decision.date()),
                selected=winner(balances), balances=balances)


def generate(now=None, offline=False):
    from threadpoolctl import threadpool_limits
    from research_profit_forecasts import COINS, SIX_COIN_V2, candles, sentiment

    decision = month_start(now)
    begin = decision - pd.DateOffset(months=12)
    # Extra 180 days prime the longest EMA before the 720-day training history.
    start = (begin - 900*DAY).replace(day=1)
    if offline:
        prices = [candles(c) for c in COINS]
        fng = sentiment()
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            prices = list(pool.map(lambda c: history(c, start, decision), COINS))
        fng = public_sentiment()
    prices = [_validated_candles(df, start, decision) for df in prices]
    fng = _validated_sentiment(fng, start, decision)
    times = pd.date_range(begin, decision, freq="h", inclusive="left")
    fits = []
    with threadpool_limits(limits=1):
        for coin, df in zip(COINS, prices):
            horizon = SIX_COIN_V2.symbols[coin+"-USD"].horizon
            fits.append(forecasts(df, fng, horizon, begin, decision))
            print(coin, "reference forecasts complete", flush=True)
    panel = {k: np.column_stack([df.loc[times, k].to_numpy() for df in group])
             for group in (prices, fits) for k in group[0].columns}
    panel["time"] = times
    panel["hour"] = np.arange(len(times))
    close = pd.DataFrame({c: df.Close for c, df in zip(COINS, prices)})
    return evaluate(panel, close, begin, decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(DEFAULT))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Rebuild from cached raw research data")
    mode.add_argument("--check", action="store_true", help="Verify the current UTC month decision")
    args = parser.parse_args()
    if not args.check:
        write_reference(args.output, generate(offline=args.offline))
    print("Current UTC entry filter:", read_reference(args.output))


if __name__ == "__main__":
    main()
