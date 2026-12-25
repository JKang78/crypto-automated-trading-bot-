"""No network, credentials, account reads or orders."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import requests

import adaptive_reference as ref


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.today = pd.Timestamp("2026-12-01")
        self.balances = {"cash": 100., "top24_20": 102., "top14_20": 90.,
                         "dual_20": 101., "control_20": None}
        self.record = dict(schema=ref.SCHEMA, start="2025-12-01", decision="2026-12-01",
                           balances=self.balances, selected="top24_20")

    def test_choice_must_match_utc_month_and_balances(self):
        self.assertEqual(ref.validate_reference(self.record, "2027-01-01 08:59+09:00"), "top24_20")
        for now in ("2027-01-01 09:00+09:00", "2026-11-30", "2027-12-01"):
            with self.assertRaises(ValueError):
                ref.validate_reference(self.record, now)
        for edit in (dict(selected="other"), dict(selected="dual_20"), dict(start="2024-12-01"),
                     dict(schema=None), dict(balances={}), dict(balances=None)):
            with self.assertRaises(ValueError):
                ref.validate_reference({**self.record, **edit}, self.today)

    def test_halted_arms_and_cash_tie(self):
        self.balances.update(top24_20=100., dual_20=100.)
        self.assertEqual(ref.winner(self.balances), "cash")
        self.balances.update(top24_20=103., dual_20=103.)
        self.assertEqual(ref.winner(self.balances), "top24_20")
        for bad in ("103", False, np.nan, np.inf, -5):
            with self.assertRaises(ValueError):
                ref.winner({**self.balances, "top24_20": bad})

    def test_invalid_refresh_leaves_previous_file_in_place(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"decision.json"
            ref.write_reference(path, self.record, self.today)
            with self.assertRaises(ValueError):
                ref.write_reference(path, {**self.record, "selected":"cash"}, self.today)
            self.assertEqual(json.loads(path.read_text()), self.record)
            self.assertEqual(ref.read_reference(path, self.today), "top24_20")
            with self.assertRaises(ValueError):
                ref.read_reference(path, self.today + pd.DateOffset(months=1))

    def test_rejects_price_gaps_and_missing_last_sentiment(self):
        times = pd.date_range(self.today-2*ref.DAY, self.today, freq="h")
        prices = pd.DataFrame(1., index=times, columns=ref.FIELDS)
        prices.iloc[-1] = -1.
        history = ref._validated_candles(prices, times[0], self.today)
        self.assertEqual(history.index[-1], self.today-ref.HOUR)
        with self.assertRaises(ValueError):
            ref._validated_candles(prices.drop(times[5]), times[0], self.today)
        fng = pd.Series(60., index=times[::24])
        self.assertEqual(len(ref._validated_sentiment(fng, times[0], self.today)), 2)
        with self.assertRaises(ValueError):
            ref._validated_sentiment(fng.drop(fng.index[1]), times[0], self.today)

    def test_public_klines_do_not_include_open_month(self):
        day = self.today-ref.DAY
        missing = requests.HTTPError(response=Mock(status_code=404))
        rows = [[int(t.value//1_000_000), 1, 1, 1, 1, 1] for t in
                pd.date_range(day, self.today, freq="h", inclusive="left")]
        with patch.object(ref, "_archive", side_effect=missing), patch.object(ref, "_get") as get:
            get.return_value.json.return_value = rows
            result = ref._last_month(Mock(), "ADAUSDT", day, self.today)
            self.assertEqual(get.call_args.kwargs["endTime"], self.today.value//1_000_000-1)
        result.iloc[0,0] *= 1000  # monthly archives switched to microseconds
        parsed = ref._parse_bars(result)
        self.assertEqual(parsed.index[0], day)
        self.assertEqual(parsed.index[-1], self.today-ref.HOUR)

    def test_replay_fit_never_uses_the_review_or_later_candle(self):
        start = self.today-ref.DAY
        times = pd.date_range(start-90*ref.DAY, self.today+ref.DAY, freq="h")
        rng = np.random.default_rng(2026)
        price = np.exp(rng.normal(0, .01, len(times)).cumsum())
        bars = pd.DataFrame(dict(Open=price, High=price*1.01, Low=price*.99,
                                 Close=price, Volume=rng.uniform(1, 10, len(times))), index=times)
        days = pd.date_range(times[0]-31*ref.DAY, times[-1])
        fng = pd.Series(rng.uniform(1, 100, len(days)), index=days)
        past = ref.forecasts(bars, fng, 72, start, self.today)
        bars.loc[self.today:] *= 100
        fng.loc[self.today-ref.DAY:] = 0
        pd.testing.assert_frame_equal(past, ref.forecasts(bars, fng, 72, start, self.today))
        self.assertEqual(past.index[-1], self.today-ref.HOUR)


if __name__ == "__main__":
    unittest.main()
