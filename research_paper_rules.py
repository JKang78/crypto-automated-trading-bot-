"""Price-only, closed-bar research rules. No trading client or model dependencies."""
import numpy as np
import pandas as pd


def top_half(values):
    """Require all coins to be observed. Drop groups tied across the cutoff."""
    ranks = values.rank(axis=1, method="max", ascending=False)
    return ranks.le(len(values.columns) // 2).mul(values.notna().all(axis=1), axis=0)


def strength_ranks(closes, decisions, days):
    """Rank returns ending at the last completed UTC hour, including across gaps.

    Missing or nonpositive endpoints on any coin invalidate the whole ranking.
    Return percentages as fractions, the passing coins, and a valid-row mask.
    """
    last = decisions - pd.Timedelta(hours=1)
    end = closes.reindex(last).set_axis(decisions)
    start = closes.reindex(last - pd.Timedelta(days=days)).set_axis(decisions)
    valid = ((end > 0) & (start > 0) & np.isfinite(start) & np.isfinite(end)).all(axis=1)
    returns = end.div(start.where(start > 0)).sub(1).where(valid, axis=0)
    return returns, top_half(returns), valid


def dual_strength(closes, decisions):
    """Require top-half returns over BOTH one and fourteen days."""
    day, fast, ok_day = strength_ranks(closes, decisions, 1)
    fortnight, slow, ok_fortnight = strength_ranks(closes, decisions, 14)
    valid = ok_day & ok_fortnight
    # Split a 20% allocation equally between the two horizons.
    scale = (fast.astype(float) + slow.astype(float)).mul(.5).where(valid, 0., axis=0)
    return dict(return_24h=day, return_14d=fortnight, top24=fast, top14=slow,
                dual=fast & slow, split=scale, valid=valid)


def price_rules(close, high):
    """Return entry masks and a size multiplier, indexed by UTC decision hour.

    Columns are the entire comparison universe. The input timestamp denotes the
    START of an hourly bar. The last output row is available after the last close.
    A gap remains unknown rather than making the lookback span extra hours.
    """
    if (not high.index.equals(close.index) or not high.columns.equals(close.columns)
            or close.empty or not close.index.is_monotonic_increasing or not close.index.is_unique
            or not close.columns.is_unique or not close.index.equals(close.index.floor("h"))
            or (close.index.tz is not None and str(close.index.tz) != "UTC")):
        raise ValueError("Use aligned, unique hourly UTC bars and coin columns")
    known = close.asfreq("h").shift(freq="h")
    highs = high.asfreq("h").shift(freq="h")
    day_return = known.pct_change(24, fill_method=None)
    # At midnight the 23:00 UTC candle completing yesterday is available.
    daily = known.loc[known.index.hour == 0]
    above = daily.gt(daily.rolling(20).mean()).reindex(known.index, method="ffill")
    gates = {
        "top_1d": top_half(day_return),
        "bottom_1d": top_half(-day_return),
        "positive_7d": known.gt(known.shift(7 * 24)),
        "top_14d": top_half(known.pct_change(14 * 24, fill_method=None)),
        "top_21d": top_half(known.pct_change(21 * 24, fill_method=None)),
        "near_high_7d": top_half(known / highs.rolling(7 * 24).max()),
        "above_sma20": above.eq(True) & known.notna(),
    }
    squared = known.pct_change(fill_method=None).pow(2)
    def rms(days):
        return np.sqrt(squared.ewm(halflife=24 * days, min_periods=24 * 30,
                                   adjust=True, ignore_na=False).mean())
    fast, slow = rms(5), rms(180)
    scale = (slow / fast.where(fast > 0)).clip(upper=1).where(squared.notna())
    return gates, scale
