"""Offline rolling predictions for the six-coin research portfolio. No orders or account calls."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from ml_strategy import build_enhanced_features, estimate_payoff_stats, make_model
from portfolio_profiles import SIX_COIN_V2

ROOT = Path("validation_outputs/profit_study")
DATA = ROOT / 'inputs'
START = pd.Timestamp('2021-01-01')
COINS = [s.split('-')[0] for s in SIX_COIN_V2.symbols]


def candles(coin):
    df = pd.read_csv(DATA / f'{coin}.csv', index_col='time', parse_dates=True)
    assert df.index.is_unique and df.index.is_monotonic_increasing
    return df


def sentiment():
    raw = json.loads((DATA / 'fng.json').read_text())['data']
    return pd.Series({pd.Timestamp(int(i['timestamp']), unit='s'): float(i['value'])
                      for i in raw}).sort_index()


def training_bounds(times, start, horizon):
    """Predictions for bars starting at start. Labels must mature strictly before that bar."""
    left = times.searchsorted(start - pd.Timedelta(days=720))
    end = times.searchsorted(start - pd.Timedelta(hours=horizon))
    return left, end


def forecast(coin):
    import ml_strategy

    # Pin the public daily data for this process. Both features and policy use lagged values.
    ml_strategy._FNG_CACHE = sentiment()
    df = candles(coin)
    horizon = SIX_COIN_V2.symbols[coin + '-USD'].horizon
    times = df.index
    x = build_enhanced_features(df, use_fng=True).to_numpy()
    valid = np.isfinite(x).all(axis=1)
    # Target the exact timestamp, even across exchange maintenance gaps.
    future = df.Close.reindex(times + pd.Timedelta(hours=horizon)).to_numpy() / df.Close.to_numpy() - 1
    keep = valid & np.isfinite(future)
    out = np.full((len(df), 3), np.nan)
    for day in pd.date_range(START - pd.Timedelta(days=1), times[-1], freq='D'):
        lo, hi = training_bounds(times, day, horizon)
        mask = keep[lo:hi]
        if mask.sum() < 1000:
            continue
        model = make_model('logistic')
        model.fit(x[lo:hi][mask], (future[lo:hi][mask] > 0).astype(int))
        begin, end = times.searchsorted([day, day + pd.Timedelta(days=1)])
        inds = np.flatnonzero(valid[begin:end]) + begin
        if len(inds):
            out[inds, 0] = model.predict_proba(x[inds])[:, 1]
            out[inds, 1:] = estimate_payoff_stats(future[lo:hi], mask)
    result = pd.DataFrame(out, index=times, columns=['prob', 'win', 'loss'])
    result['vol'] = df.Close.pct_change().rolling(72).std().clip(lower=1.e-6)
    result['fear'] = ml_strategy._FNG_CACHE.shift(1).reindex(times.normalize()).values
    # Index denotes execution time. The previous hour must exist, and be complete.
    result.index = times + pd.Timedelta(hours=1)
    result = result.reindex(times).loc[START:]
    result.to_csv(ROOT / f'{coin}_forecasts.csv', index_label='time')
    print(coin, len(result), 'usable predictions', result.prob.count(), flush=True)


if __name__ == '__main__':
    sources = [DATA / f'{c}.csv' for c in COINS + ['BTC']] + [DATA / 'fng.json']
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    (ROOT/'input_hashes.json').write_text(json.dumps(hashes, indent=2))
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(forecast, COINS))
