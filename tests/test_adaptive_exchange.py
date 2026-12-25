"""Synthetic, offline Kraken REST fixtures. No credentials or network calls."""
from dataclasses import replace
from decimal import Decimal as D
from unittest import TestCase
from unittest.mock import Mock, patch

from adaptive_exchange import (ExchangeError, OrderRejected, SpotExchange,
                               is_bot_id, new_client_id, symbol_for_pair)


CID = "as9b11a1234567890b"
CID2 = "as9b11a1234567890c"
TX = "O12345-ABCDE-FGHIJK"


def receipt(status="closed", filled="1.25", side="buy", cid=CID):
    return dict(status=status, cl_ord_id=cid, opentm=1234.125,
                closetm=1236. if status not in ("open", "pending") else 0.,
                vol="1.25", vol_exec=filled, fee=".002" if D(filled) else "0",
                price="20" if D(filled) else "0", cost=str(D(filled)*20),
                oflags="post,fciq" if side=="buy" else "fciq",
                descr=dict(pair="SOLUSD", type=side, leverage="none",
                           ordertype="limit" if side=="buy" else "market"))


def market(pair="SOLUSD", **overrides):
    meta = dict(lot_decimals=3, lot_multiplier=1, ordermin=".05", costmin=".50",
                tick_size=".05", status="online")
    meta.update(overrides)
    return [{pair: meta}, {pair: dict(b=["20.0499"], a=["20.051"])}]


def exchange(*responses, live=False):
    client = Mock()
    client._request.side_effect = responses
    return SpotExchange(client, live=live), client._request


def paths(api):
    return [c.args[0].rsplit("/", 1)[1] for c in api.call_args_list]


class SnapshotTests(TestCase):
    def test_aliases_and_owner_tag(self):
        for pair, name in [("XXDGZUSD", "DOGE-USD"), ("DOGE/USD", "DOGE-USD"),
                           ("XDGUSD", "DOGE-USD"), ("XXLMZUSD", "XLM-USD"),
                           ("XXRPZUSD", "XRP-USD"), ("ADAUSD", "ADA-USD"),
                           ("SOL/USD", "SOL-USD"), ("SOL/USDT", None)]:
            self.assertEqual(symbol_for_pair(pair), name)
        a, b = new_client_id(), new_client_id()
        self.assertNotEqual(a,b)
        self.assertTrue(is_bot_id(a))
        self.assertEqual(len(a), 18)
        for foreign in (None, a.upper(), a+"0", "as9b11", "ordinary-order"):
            self.assertFalse(is_bot_id(foreign))

    def test_cash_is_net_of_reservations_and_does_not_add_credit(self):
        bot, api = exchange({"ZUSD":dict(balance="15.1", credit="30", credit_used="2", hold_trade="1.2"),
                             "XXDG":dict(balance="10", hold_trade=".15"), "XLM.F":dict(balance=10),
                             "LINK":dict(balance=2, hold_trade=3), "ZEUR":dict(balance=400)})
        free = bot.balances()
        self.assertEqual(free["USD"], D("11.9"))
        self.assertEqual(free["DOGE-USD"], D("9.85"))
        self.assertEqual(free["XLM-USD"], 0)
        self.assertEqual(free["LINK-USD"], 0)
        self.assertTrue(api.call_args.kwargs["private"])
        self.assertEqual(paths(api), ["BalanceEx"])

    def test_bad_data_does_not_create_cash_or_an_order(self):
        for bad in ({"USD":{"balance":"nan"}}, {"ZUSD":{}}, {"ZUSD":{}, "USD":{}}):
            with self.assertRaises(ExchangeError):
                exchange(bad)[0].balances()
        with self.assertRaises(ExchangeError):
            exchange({})[0].open_orders()
        with self.assertRaises(ExchangeError):
            exchange({"T":{}})[0].open_positions()
        with self.assertRaises(ExchangeError):
            exchange(*market(pair="SOLUSDT"))[0].quote("SOL-USD")
        with self.assertRaises(ExchangeError):
            exchange(*market(tick_size="0"))[0].quote("SOL-USD")

    def test_floor_tick_lot_cost_and_no_upsize(self):
        bot, api = exchange(*market())
        plan = bot.plan_buy("SOL-USD", 11, 10)
        self.assertEqual(plan.price, D(20))
        self.assertEqual(plan.volume, D(".496"))
        self.assertLessEqual(plan.volume*plan.price*D("1.008"),10)
        self.assertTrue(all(not c.kwargs["private"] for c in api.call_args_list))
        for meta in [dict(ordermin=1), dict(costmin=100), dict(status="offline"),
                     dict(status="limit_only"), dict(status="post_only")]:
            self.assertIsNone(exchange(*market(**meta))[0].plan_buy("SOL-USD", 11, 10))
        self.assertIsNone(exchange(*market("ADAUSD"))[0].plan_buy("ADA-USD", 11, 12))

    def test_sale_never_exceeds_owned_or_free_amount_and_skips_dust(self):
        for owned, free in [(1.2349, 3), (3, "1.2349")]:
            plan = exchange(*market())[0].plan_sell("SOL-USD", owned, free)
            self.assertEqual(plan.volume, D("1.234"))
            self.assertIsNone(plan.price)
        self.assertIsNone(exchange(*market())[0].plan_sell("SOL-USD", ".004", 3))
        self.assertIsNone(exchange(*market(status="post_only"))[0].plan_sell("SOL-USD", 3, 3))


class SubmissionTests(TestCase):
    def test_readonly_mode_cannot_submit_or_cancel(self):
        bot, api = exchange(*market(), {TX:receipt("open")})
        plan = bot.plan_buy("SOL-USD", 10, 100)
        with self.assertRaises(ExchangeError):
            bot.submit(plan, CID)
        with self.assertRaises(ExchangeError):
            bot.settle(CID, TX, wait_seconds=0)
        self.assertEqual(paths(api), ["AssetPairs","Ticker","QueryOrders"])

    def test_validation_adds_nonexecuting_flag(self):
        bot, api = exchange(*market(), {"descr":{"order":"validated"}})
        self.assertTrue(bot.validate(bot.plan_buy("SOL-USD", 10, 100), CID))
        self.assertEqual(api.call_args.kwargs["data"]["validate"],"true")

    def test_buy_has_expiry_and_market_sell_requests_quote_fee(self):
        for side in ("buy", "sell"):
            bot, api = exchange(*market(), {"txid":[TX]}, live=True)
            plan = (bot.plan_buy("SOL-USD", 25, 100) if side == "buy"
                    else bot.plan_sell("SOL-USD", "1.25", "4"))
            self.assertEqual(bot.submit(plan,CID),TX)
            data = api.call_args.kwargs["data"]
            self.assertEqual(data["cl_ord_id"], CID)
            self.assertEqual(data["type"],side)
            self.assertEqual(D(data["volume"]),D("1.25"))
            self.assertNotIn("leverage",data)
            self.assertNotIn("reduce_only",data)
            if side == "buy":
                self.assertEqual(data["oflags"],"post,fciq")
                self.assertEqual(data["ordertype"],"limit")
                self.assertEqual(data["timeinforce"],"GTD")
                self.assertEqual(data["expiretm"],"+90")
            else:
                self.assertEqual(data["oflags"],"fciq")
                self.assertEqual(data["ordertype"],"market")
                self.assertNotIn("price",data)
            with self.assertRaises(ExchangeError):
                bot.submit(replace(plan,pair="SOLUSDT"), CID2)

    def test_uncertain_submission_does_not_retry(self):
        for response in (TimeoutError("private details"), {}, {"txid":[TX,TX]}):
            bot, api = exchange(*market(), response, live=True)
            plan = bot.plan_buy("SOL-USD", 25, 100)
            for _ in range(2):
                with self.assertRaises(ExchangeError) as err:
                    bot.submit(plan,CID)
                self.assertNotIsInstance(err.exception, OrderRejected)
                self.assertNotIn("private details", str(err.exception))
            self.assertEqual(paths(api).count("AddOrder"),1)
        error = Exception("Kraken error: ['EOrder:Insufficient funds']")
        bot, api = exchange(*market(), error, live=True)
        with self.assertRaises(OrderRejected):
            bot.submit(bot.plan_buy("SOL-USD",25,100),CID)


class ReconciliationTests(TestCase):
    def test_search_closing_between_calls_uses_terminal_record(self):
        bot, api = exchange({"open":{TX:receipt("open","0")}}, {"closed":{TX:receipt()}})
        result = bot.lookup(CID)
        self.assertTrue(result.terminal)
        self.assertEqual(result.filled,D("1.25"))
        self.assertEqual(paths(api), ["OpenOrders","ClosedOrders"])
        for c in api.call_args_list:
            self.assertEqual(c.kwargs["data"], {"cl_ord_id":CID})

    def test_partial_fill_after_cancel_and_cancel_race(self):
        for cancel in ({"count":1},TimeoutError()):
            bot, api = exchange({TX:receipt("open","0")},cancel,
                                {TX:receipt("canceled",".4")},live=True)
            result = bot.settle(CID,TX,wait_seconds=0)
            self.assertEqual(result.filled, D(".4"))
            self.assertEqual(result.cost, D("8"))
            self.assertEqual(paths(api),["QueryOrders","CancelOrder","QueryOrders"])
            self.assertEqual(api.call_args_list[1].kwargs["data"],{"txid":TX})

    def test_invalid_orders_do_not_cancel_other_assets_or_assume_fills(self):
        for raw in (receipt(cid=CID2), receipt(filled=9), dict(receipt(), oflags="fcib"),
                    dict(receipt(), closetm=0), dict(receipt(), cost="nan"),
                    dict(receipt(), descr=dict(receipt()["descr"],leverage="2:1"))):
            bot, api = exchange({TX:raw},live=True)
            with self.assertRaises(ExchangeError):
                bot.settle(CID, TX, wait_seconds=0)
            self.assertEqual(paths(api), ["QueryOrders"])
        bot, api = exchange({"open":{}},{"closed":{}},live=True)
        with self.assertRaises(ExchangeError):
            bot.settle(CID,wait_seconds=0)
        self.assertEqual(paths(api),["OpenOrders","ClosedOrders"])

    @patch("adaptive_exchange.time.sleep")
    def test_unconfirmed_cancel_stays_unresolved(self, _):
        pending = {TX:receipt("open",".2")}
        bot, api = exchange(pending,{},pending,pending,pending,live=True)
        with self.assertRaises(ExchangeError):
            bot.settle(CID, TX, wait_seconds=0)
        self.assertEqual(paths(api).count("CancelOrder"), 1)
        self.assertNotIn("AddOrder",paths(api))

    def test_paginate_and_filter_only_our_spot_orders(self):
        newer = dict(receipt("expired",".2",cid=CID2), closetm=1240.)
        older = receipt()
        bot, api = exchange({"closed":{"B":newer,"manual":{"cl_ord_id":"other"}},
                             "cursor":{"next":"opaque"},"count":0},
                            {"closed":{"A":older},"cursor":{"next":None},"count":0},
                            {"open":{TX:receipt("pending","0"),"manual":{}}})
        self.assertEqual([o.client_id for o in bot.history(1236)],[CID,CID2])
        self.assertEqual(api.call_args.kwargs["data"]["cursor"],"opaque")
        self.assertEqual([o.txid for o in bot.active()],[TX])

    def test_bad_pagination_and_non_unique_ids_fail_closed(self):
        for final in ({"closed":{},"cursor":{"next":"1"}},
                      {"closed":{"A":receipt()}}, {"closed":{"B":receipt()}},
                      {"closed":{"B":receipt(cid=CID2)},"cursor":{"next":"1"}},
                      {"closed":{},"count":2}, {}):
            bot, _ = exchange({"closed":{"A":receipt()},"cursor":{"next":"1"}},final)
            with self.assertRaises(ExchangeError):
                bot.history(1234)
        for cursor in (None, {}, {"next":""}, {"next":None}):
            bot, _ = exchange({"closed":{}, "cursor":cursor})
            self.assertEqual(bot.history(1234),[])
