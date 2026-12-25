"""Offline Telegram routing tests. No exchange requests or actual messages."""
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import pandas as pd

import ml_live_trade as live
from ml_strategy import MLSignal


class TradeAlerts(unittest.TestCase):
    def setUp(self):
        self.kraken = Mock()
        self.telegram = Mock()
        self.kraken.get_margin_balances.return_value = (100., 100.)
        self.kraken.get_open_positions.return_value = {}
        self.kraken.place_order.return_value = {'txid': ['buy']}
        self.kraken.close_position.return_value = {'txid': ['sale']}
        self.kraken.query_order.return_value = dict(status='closed', vol_exec='2', price='1.25')
        self.state = {'open': {}, 'closed': []}
        self.symbols = ['ADA-USD', 'XRP-USD']
        self.models = {s: Mock(horizon=24, exit_thr=.4) for s in self.symbols}
        for model in self.models.values():
            model.cost_model.estimated_total_cost.return_value = .01
            model.get_signal.return_value = MLSignal(None, .1, .45, 24)
            model.should_exit_early.return_value = (False, .55)
        self.buy = MLSignal('BUY', .8, .9, 24, avg_win=.1, avg_loss=.02)
        self.position = dict(direction='long', entry_price=1., volume=2.,
                             exit_due='2026-01-01 00:00')

    def scan(self, **overrides):
        bars = pd.DataFrame({'Close': [1.]}, index=[pd.Timestamp('2026-01-02')])
        pairs = {s: SimpleNamespace(kraken_pair=s.replace('-', ''), min_volume=.01)
                 for s in self.symbols}
        opts = dict(Config=Mock(), KrakenClient=Mock(return_value=self.kraken),
                    Telegram=Mock(return_value=self.telegram), get_history=Mock(return_value=bars),
                    SYMBOLS=self.symbols, DRY_RUN=False, USE_MAKER_ENTRY=False,
                    MAX_OPEN=3, USE_BTC_FEATURES=False, USE_BTC_REGIME_FILTER=False,
                    USE_RELATIVE_STRENGTH_FILTER=False, ONE_TIME_FULL_MARGIN_SYMBOL='',
                    ONE_TIME_FULL_MARGIN_ENTRY_PRICE=0., pair_map=Mock(return_value=pairs),
                    load_state=Mock(return_value=self.state), save_state=Mock(),
                    build_live_strategies=Mock(return_value=self.models))
        opts.update(overrides)
        with patch.multiple(live, **opts), contextlib.redirect_stdout(io.StringIO()) as out:
            live.main()
        return out.getvalue()

    def test_quiet_scan_stays_in_logs(self):
        self.assertIn('no entry signal', self.scan())
        self.kraken.query_order.assert_not_called()
        self.telegram.send.assert_not_called()

    def test_new_trade_alert_excludes_skips_and_uses_execution_price(self):
        self.models['ADA-USD'].get_signal.return_value = self.buy
        self.assertIn('skip XRP-USD', self.scan())
        self.telegram.send.assert_called_once()
        msg = self.telegram.send.call_args.args[0]
        self.assertIn('OPEN ADA-USD LONG', msg)
        self.assertIn('2 units at $1.25', msg)
        self.assertNotIn('XRP', msg)
        self.assertNotIn('equity', msg)

    def test_close_and_open_are_batched(self):
        self.state['open']['XRP-USD'] = self.position
        self.kraken.get_open_positions.return_value = {'pos': {'pair': 'XRPUSD'}}
        self.models['ADA-USD'].get_signal.return_value = self.buy
        self.scan()
        self.telegram.send.assert_called_once()
        msg = self.telegram.send.call_args.args[0]
        self.assertIn('CLOSE XRP-USD', msg)
        self.assertIn('OPEN ADA-USD', msg)

    def test_cleanup_and_failure_are_silent(self):
        self.state['open']['XRP-USD'] = self.position
        self.models['ADA-USD'].get_signal.return_value = self.buy
        self.kraken.place_order.side_effect = RuntimeError('rejected')
        log = self.scan()
        self.assertIn('STATE CLEANUP', log)
        self.assertIn('failed', log)
        self.telegram.send.assert_not_called()

    def test_dry_run_cannot_notify_or_add_to_a_live_position(self):
        self.state['open']['XRP-USD'] = dict(self.position, exit_due='2026-01-04')
        for model in self.models.values():
            model.get_signal.return_value = self.buy
        self.scan(DRY_RUN=True, ONE_TIME_FULL_MARGIN_SYMBOL='XRP-USD',
                  ONE_TIME_FULL_MARGIN_ENTRY_PRICE=1.)
        self.kraken.place_order.assert_not_called()
        self.kraken.query_order.assert_not_called()
        self.telegram.send.assert_not_called()

    def test_topup_is_reported(self):
        self.state['open']['XRP-USD'] = dict(self.position, exit_due='2026-01-04')
        self.models['XRP-USD'].get_signal.return_value = self.buy
        self.scan(ONE_TIME_FULL_MARGIN_SYMBOL='XRP-USD', ONE_TIME_FULL_MARGIN_ENTRY_PRICE=1.)
        self.assertIn('ADD XRP-USD', self.telegram.send.call_args.args[0])

    @patch('ml_live_trade.time.sleep')
    def test_unknown_unfilled_or_unverifiable_order_stays_quiet(self, sleep):
        self.models['ADA-USD'].get_signal.return_value = self.buy
        self.kraken.query_order.return_value = {'status': 'canceled', 'vol_exec': '0'}
        self.scan()
        self.kraken.query_order.side_effect = RuntimeError('timeout')
        live.send_trade_alerts(self.kraken, self.telegram, {'OPEN': [{}, {'txid': ['x']}]},
                               dry_run=False)
        self.telegram.send.assert_not_called()
        self.assertEqual(sleep.call_count, 2)

    @patch('ml_live_trade.time.sleep')
    def test_partial_maker_and_market_fills_reported_once(self, sleep):
        self.kraken.get_bid_ask.return_value = (1., 1.01)
        self.kraken.get_pair_decimals.return_value = 4
        self.kraken.place_order.side_effect = [{'txid': ['maker']}, {'txid': ['taker']}]
        partial = dict(status='canceled', vol_exec='1', price='1')
        self.kraken.query_order.side_effect = [
            partial, partial, dict(status='pending'), dict(status='closed', vol_exec='2', price='1.01')]
        receipts = []
        with patch.multiple(live, USE_MAKER_ENTRY=True, MAKER_WAIT_SEC=0):
            live.enter_position(self.kraken, 'ADAUSD', 'buy', 3., 2, 1., True, receipts=receipts)
        self.assertEqual(self.kraken.place_order.call_args.kwargs['volume'], 2.)
        live.send_trade_alerts(self.kraken, self.telegram, {'OPEN': receipts + receipts}, dry_run=False)
        self.telegram.send.assert_called_once()
        msg = self.telegram.send.call_args.args[0]
        self.assertEqual(msg.count('OPEN'), 2)
        self.assertIn('2 units at $1.01', msg)
        sleep.assert_called_once()

    def test_only_one_scheduled_report_per_week(self):
        root = Path(__file__).resolve().parents[1]
        workflow = (root / '.github/workflows/daily-portfolio-report.yml').read_text()
        self.assertEqual(workflow.count('cron:'), 1)
        self.assertIn("cron: '0 0 * * 1'", workflow)
        self.assertIn('Weekly Portfolio Update', (root / 'daily_portfolio_report.py').read_text())
