"""Closed-candle spot signal tests. All prices and feeds are synthetic."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import adaptive_signals as signals


HOUR = pd.Timedelta(hours=1)
NOW = pd.Timestamp("2026-01-01 03:00")
SYMBOLS = signals.SYMBOLS


def history():
    idx = pd.date_range(NOW - 1600 * HOUR, NOW + 10 * HOUR, freq="h")
    rng = np.random.default_rng(13)
    x = np.exp(rng.normal(0, .012, len(idx)).cumsum())
    return pd.DataFrame(dict(Open=x, High=1.02*x, Low=.98*x, Close=x,
                             Volume=rng.uniform(100, 200, len(idx))), index=idx)


def inputs():
    bars = history()
    bars[["Open", "High", "Low", "Close"]] = 1.
    data = {s: bars.copy() for s in SYMBOLS}
    # Strongest today 0/1/2. Strongest over two weeks 1/2/3.
    for i, s in enumerate(SYMBOLS):
        c = data[s]
        c.loc[NOW-25*HOUR, "Close"] = .7 + .05*i
        c.loc[NOW-337*HOUR, "Close"] = .7 + .05*((i-1) % 6)
        c.loc[NOW.normalize()-HOUR, "Close"] = 1.2 if i < 4 else 1.
        c["High"] = 2.
        c["Low"] = .5
    fng = pd.Series(50., index=pd.date_range(end=NOW.normalize(), periods=125))
    return data, fng


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.data, self.fng = inputs()
        mocked = patch.object(signals, "_forecast", return_value=(.9, .1, .1, .01))
        mocked.start()
        self.addCleanup(mocked.stop)

    def read(self, mode="control_20"):
        return signals.snapshot(mode, NOW, self.data, self.fng)

    def test_modes_rank_and_block_new_buys_only(self):
        for mode, indices in (("control_20", range(6)), ("top24_20", [0, 1, 2]),
                              ("top14_20", [1, 2, 3]), ("dual_20", [1, 2]),
                              ("cash", []), (None, []), ("bad", [])):
            result = self.read(mode)
            self.assertEqual(result.buys, tuple(SYMBOLS[i] for i in indices))
            self.assertEqual(len(result.prob), 6)
        self.assertTrue(self.read(None).problems)
        self.assertFalse(self.read("cash").problems)
        self.data[SYMBOLS[3]].loc[NOW-25*HOUR, "Close"] = .8
        self.assertEqual(self.read("top24_20").buys, SYMBOLS[:2])

    def test_four_gainers_require_completed_utc_day_and_all_endpoints(self):
        self.assertEqual((self.read().gainers, self.read().fraction), (4, .11))
        yesterday = NOW.normalize()-HOUR
        self.data[SYMBOLS[3]].loc[yesterday, "Close"] = 1.
        self.assertEqual((self.read().gainers, self.read().fraction), (3, .09))
        self.data[SYMBOLS[3]].loc[yesterday, "Close"] = 1.2
        self.data[SYMBOLS[4]].drop(yesterday - 28*24*HOUR, inplace=True)
        self.assertEqual((self.read().gainers, self.read().fraction), (None, .09))

    def test_bad_series_pauses_entries_preserves_individual_exits(self):
        del self.data[SYMBOLS[0]]
        self.data[SYMBOLS[1]].drop(NOW-HOUR, inplace=True)
        self.data[SYMBOLS[2]].loc[NOW-HOUR, "Close"] = 0.
        result = self.read()
        self.assertFalse(result.buys)
        self.assertEqual(tuple(result.prob), SYMBOLS[3:])
        self.assertEqual(len(result.problems), 3)

    def test_missing_ranking_endpoint_blocks_even_unfiltered_entries(self):
        self.data[SYMBOLS[1]].drop(NOW-337*HOUR, inplace=True)
        result = self.read()
        self.assertFalse(result.buys)
        self.assertEqual(len(result.prob), 6)

    def test_fear_filter_is_lagged_and_missing_fear_fails_closed(self):
        self.fng.iloc[-1] = 32.
        self.assertTrue(self.read().buys)
        self.fng.iloc[-2] = 25.
        self.assertFalse(self.read().buys)
        self.assertTrue(self.read().prob)
        self.fng.iloc[-2] = 40.
        self.assertTrue(self.read().buys)
        self.fng.iloc[-2] = np.nan
        self.assertFalse(self.read().buys)
        self.assertFalse(self.read().prob)

    def test_public_fetch_failure_never_creates_an_entry(self):
        with patch.object(signals.yf, "Ticker") as ticker, \
                patch.object(signals, "fetch_fear_greed", return_value=self.fng):
            ticker.return_value.history.side_effect = [TimeoutError(), *list(self.data.values())[1:]]
            result = signals.live_snapshot("control_20", now=NOW)
        self.assertFalse(result.buys)
        self.assertEqual(tuple(result.prob), SYMBOLS[1:])


class ForecastTests(unittest.TestCase):
    def test_only_exact_matured_targets_are_trainable(self):
        bars = history().loc[:NOW-HOUR].drop(NOW-9*HOUR)
        fng, _ = signals._sentiment(inputs()[1], NOW)
        with patch.object(signals, "make_model") as make:
            model = make.return_value
            model.predict_proba.return_value = np.array([[.5, .5]])
            signals._forecast(bars, NOW, fng, 24)
        _, labels = model.fit.call_args.args
        # A missing endpoint nine hours before this scan removes its own
        # training pair. The most recent included target closes at NOW.
        start = bars.Close.loc[:NOW-25*HOUR].drop(NOW-33*HOUR).tail(50)
        future = bars.Close.loc[start.index + 24*HOUR]
        self.assertEqual(future.index[-1], NOW-HOUR)
        expected = (future.to_numpy() > start.to_numpy()).astype(int)
        np.testing.assert_array_equal(labels[-50:], expected)

    def test_incomplete_hour_and_future_prices_are_ignored(self):
        bars = history()
        fng = pd.Series(np.arange(125) % 100, index=pd.date_range(end=NOW.normalize(), periods=125))
        symbol = SYMBOLS[0]
        before = signals.snapshot("cash", NOW, {symbol:bars}, fng)
        self.assertTrue(0. < before.prob[symbol] < 1.)
        bars.loc[NOW:] *= 500.
        bars.index = bars.index.tz_localize("UTC").tz_convert("Asia/Tokyo")
        fng.iloc[-1] = 88.
        scan = NOW.tz_localize("UTC").tz_convert("Asia/Tokyo") + pd.Timedelta(minutes=40)
        after = signals.snapshot("cash", scan, {symbol:bars}, fng)
        self.assertEqual(before, after)

    def test_dynamic_break_even_floor_and_score(self):
        # ADA has a 24-hour forecast. The study's fee hurdle is 1.63%.
        self.assertIsNone(signals._entry_score("ADA-USD", (.70, .10, .10, .01)))
        self.assertIsNone(signals._entry_score("ADA-USD", (.80, .02, .02, .01)))
        score = signals._entry_score("ADA-USD", (.95, .02, .02, .01))
        self.assertAlmostEqual(score, (.95*.02 - .05*.02 - .0163) / .01)
