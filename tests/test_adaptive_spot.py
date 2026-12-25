"""No network or credentials. Simulate the exchange and process restarts."""
import os
import unittest
from dataclasses import replace
from decimal import Decimal as D
from unittest.mock import Mock, patch

import pandas as pd

import adaptive_spot as bot
from adaptive_exchange import ExchangeError, Order, OrderPlan
from adaptive_signals import SYMBOLS, Snapshot

STAMP = pd.Timestamp("2026-12-25 15:00")
NOW = STAMP.tz_localize("UTC").timestamp()
PROB = {s: .8 for s in SYMBOLS}
SIGNAL = Snapshot(STAMP, .11, 4, SYMBOLS, PROB, {}, ())


def fill(symbol, n, units="1", side="buy", ago=3600):
    return Order(str(n), f"as9b11{n:012x}",symbol,side,D(units), D(units),
                 D(10)*D(units),D(".04")*D(units),D(10),"closed",NOW-ago,NOW-ago+2)


class FakeSpot:
    def __init__(self, orders=None):
        self.orders = orders or []
        self.live = True
        self.reserved = []
        self.plan_buy = Mock(side_effect=lambda s, usd, free: OrderPlan(s,s,"buy",usd/10,D(10)))
        self.plan_sell = Mock(side_effect=lambda s, qty, free: OrderPlan(s,s,"sell",qty,None))
        self.free = dict.fromkeys(SYMBOLS,D(0)) | {"USD":D("100")}
        self.pending = {}
        self.margin = {}

    def history(self,since):
        return list(self.orders)

    def active(self):
        return []

    def open_positions(self):
        return self.margin

    def open_orders(self):
        return self.pending

    def quote(self, symbol):
        return Mock(bid=D(10))

    def balances(self):
        free = dict(self.free)
        for f in self.orders:
            free[f.symbol] += f.filled if f.side=="buy" else -f.filled
            free["USD"] += (f.cost if f.side=="sell" else -f.cost) - f.fee
        return free

    def submit(self, plan, client_id):
        self.reserved.append(plan)
        self.orders.append(replace(fill(plan.symbol,len(self.orders)+1,plan.volume,plan.side,0),
                                   client_id=client_id))
        return self.orders[-1].txid

    def settle(self, cid, txid):
        return self.orders[-1]


class AdaptiveSpotTest(unittest.TestCase):
    def run_scan(self, x, signal=SIGNAL, mode="top24_20", limit="available", alerts=None):
        return bot.scan(x,signal,mode,limit,[] if alerts is None else alerts,clock=lambda: NOW+100)

    def test_budget_reinvestment_and_free_balance(self):
        self.assertEqual(bot.cash_limit("100",D("600"),D("-19")),81)
        self.assertEqual(bot.cash_limit("100",D("500"),D("12")),112)
        self.assertEqual(bot.cash_limit("100",D("42"),D("12")),42)
        for v in ("", "0", "-1","nan","Inf","all"):
            with self.assertRaises(ValueError):
                bot.cash_limit(v,D("10"),D("0"))

    def test_rebuild_rejects_oversell_and_duplicate_history(self):
        buy = fill(SYMBOLS[0],1)
        sell = fill(SYMBOLS[0],2,".4","sell",60)
        acct = bot.account_from_history([sell,buy],NOW)
        self.assertEqual(acct.positions[SYMBOLS[0]].quantity,D(".6"))
        self.assertEqual(acct.cash_change,D("-6.056"))
        for hist in ([sell],[buy,buy],[buy,replace(buy,client_id="manual")]):
            with self.assertRaises(ExchangeError):
                bot.account_from_history(hist,NOW)

    def test_cash_size_three_slots_and_restart(self):
        for gainers, size in ((4,D("11")), (3,D(9)), (None,D(9))):
            x = FakeSpot()
            alerts = []
            signal=replace(SIGNAL, fraction=float(size/100),gainers=gainers)
            self.assertEqual(self.run_scan(x, signal, alerts=alerts),(0,3,0))
            self.assertEqual(len(alerts),3)
            self.assertTrue(all(p.volume*p.price == size for p in x.reserved))
            self.assertEqual(self.run_scan(x,signal),(0,0,0))
            self.assertEqual(len(x.reserved),3)

    def test_seed_cap_and_read_only(self):
        x = FakeSpot()
        x.live=False
        alerts=[]
        self.run_scan(x,limit="40",alerts=alerts)
        self.assertFalse(x.reserved or alerts)
        self.assertEqual(x.plan_buy.call_args_list[0].args[1],D("4.40"))

    def test_skip_existing_personal_holdings_and_small_buys(self):
        x=FakeSpot()
        x.free[SYMBOLS[0]]=D("500")
        x.plan_buy.side_effect=None
        x.plan_buy.return_value=None
        self.assertEqual(self.run_scan(x),(0,0,2))
        self.assertEqual([c.args[0] for c in x.plan_buy.call_args_list],list(SYMBOLS[1:3]))
        self.assertFalse(x.reserved)

    def test_cash_mode_can_sell_only_confirmed_units(self):
        x=FakeSpot([replace(fill(SYMBOLS[0],1,".7",ago=25*3600),
                            volume=D(1),status="canceled")])
        x.free[SYMBOLS[0]]=D(42)
        self.assertEqual(self.run_scan(x,mode="cash"),(1,0,0))
        self.assertEqual(x.reserved[0].volume,D(".7"))
        self.assertEqual(x.balances()[SYMBOLS[0]],D(42))

    def test_broken_data_cannot_disable_timed_exits(self):
        x=FakeSpot([fill(SYMBOLS[0],1,ago=25*3600)])
        with self.assertRaises(ExchangeError):
            self.run_scan(x,replace(SIGNAL,prob={},problems=("outage",)),None)
        self.assertEqual([p.side for p in x.reserved],["sell"])

    def test_model_exit_and_same_hour_no_second_fill(self):
        x=FakeSpot([fill(SYMBOLS[0],1)])
        signal=replace(SIGNAL,buys=(),prob=PROB|{SYMBOLS[0]:.39})
        self.assertEqual(self.run_scan(x,signal),(1,0,0))
        self.run_scan(x,replace(SIGNAL,buys=SYMBOLS[:1]))
        self.assertEqual([p.side for p in x.reserved],["sell"])

    def test_unknown_submission_never_retried(self):
        x=FakeSpot()
        x.submit=Mock(side_effect=ExchangeError("connection"))
        with self.assertRaises(ExchangeError):
            self.run_scan(x)
        self.assertEqual(x.submit.call_count,1)

    def test_margin_or_unknown_orders_prevent_buys(self):
        for key in ("pending","margin"):
            x=FakeSpot()
            setattr(x,key,{"x":{}})
            with self.assertRaises(ExchangeError):
                self.run_scan(x)
            self.assertFalse(x.reserved)

    def test_no_activation_by_legacy_settings(self):
        with patch.dict(os.environ,{"ML_LIVE_DRY_RUN":"false"},clear=True), \
                patch("sys.argv",["adaptive_spot.py","--live"]):
            with self.assertRaises(ValueError):
                bot.main()

    def test_no_alert_for_unfilled_order(self):
        x=FakeSpot()
        x.settle=lambda cid,tx: replace(x.orders[-1],status="expired",filled=D(0),cost=D(0),fee=D(0))
        alerts=[]
        bot.execute(x,OrderPlan(SYMBOLS[0],"ADAUSD","buy",D(1),D(10)),alerts)
        self.assertFalse(alerts)
