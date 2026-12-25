"""Kraken USD spot orders for the adaptive six-coin controller.

All private calls use the existing KrakenClient signer. Read-only by default.
A lost acknowledgement is an unknown outcome. Never retry an AddOrder here.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_DOWN
import math
import re
import secrets
import time

D = Decimal
ZERO = D(0)
# Use the original study's conservative minimum on buys only.
BUY_FLOOR = {"ADA-USD": D(20), "DOGE-USD": D(50), "LINK-USD": D(".55"),
             "SOL-USD": D(".05"), "XLM-USD": D(30), "XRP-USD": D(10)}
ASSETS = {"USD": ("ZUSD", "USD"), "XRP-USD": ("XXRP", "XRP"),
          "DOGE-USD": ("XXDG", "XDG", "DOGE"), "XLM-USD": ("XXLM", "XLM"),
          "ADA-USD": ("ADA",), "SOL-USD": ("SOL",), "LINK-USD": ("LINK",)}
PAIRS = {symbol: symbol.replace("-", "").replace("DOGE", "XDG") for symbol in BUY_FLOOR}
TERMINAL = frozenset(("closed", "canceled", "expired"))


class ExchangeError(RuntimeError):
    """The snapshot or order outcome is unreliable. Retain any pending intent."""


class OrderRejected(ExchangeError):
    """A definitive order rejection, distinct from an uncertain submission."""


def new_client_id() -> str:
    return "as9b11" + secrets.token_hex(6)


def is_bot_id(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"as9b11[0-9a-f]{12}", value) is not None


def _valid_txid(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9-]+", value) is not None


def symbol_for_pair(raw_pair) -> str | None:
    pair = str(raw_pair).strip().upper().replace("/", "").replace("-", "")
    for symbol in PAIRS:
        if any(pair == base + quote for base in ASSETS[symbol] for quote in ASSETS["USD"]):
            return symbol
    return None


def _decimal(value) -> Decimal:
    try:
        number = D(str(value))
    except (InvalidOperation, ValueError):
        raise ExchangeError("Invalid numeric field") from None
    if not number.is_finite():
        raise ExchangeError("Non-finite numeric field")
    return number


def _floor(value, step):
    return (value / step).to_integral_value(rounding=ROUND_DOWN) * step


@dataclass(frozen=True)
class Quote:
    pair: str
    bid: Decimal
    ask: Decimal
    min_volume: Decimal
    min_cost: Decimal
    lot_step: Decimal
    price_step: Decimal
    status: str


@dataclass(frozen=True)
class OrderPlan:
    symbol: str
    pair: str
    side: str
    volume: Decimal
    price: Decimal | None


@dataclass(frozen=True)
class Order:
    txid: str
    client_id: str
    symbol: str
    side: str
    volume: Decimal
    filled: Decimal
    cost: Decimal
    fee: Decimal
    price: Decimal
    status: str
    opentm: float
    closetm: float

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL


def _parse_order(txid, raw) -> Order:
    """Kraken reports vol_exec in base units and the fee in quote currency."""
    try:
        descr = raw["descr"]
        symbol = symbol_for_pair(descr["pair"])
        side = descr["type"]
        flags = set(raw["oflags"].split(","))
        if (not is_bot_id(raw["cl_ord_id"]) or not symbol or not _valid_txid(txid)
                or descr.get("leverage", "none") not in ("none", "", "0")
                or raw.get("reduce_only") or "fciq" not in flags or "fcib" in flags
                or "viqc" in flags or (side, descr["ordertype"]) not in
                (("buy", "limit"), ("sell", "market"))):
            raise ExchangeError("Unexpected spot order identity or flags")
        order = Order(txid, raw["cl_ord_id"], symbol, side, _decimal(raw["vol"]),
                      _decimal(raw["vol_exec"]), _decimal(raw["cost"]), _decimal(raw["fee"]),
                      _decimal(raw["price"]), raw["status"], float(raw["opentm"]),
                      float(raw.get("closetm", 0)))
    except (TypeError, KeyError, ValueError, AttributeError) as exc:
        raise ExchangeError("Incomplete Kraken order") from exc
    if (order.status not in TERMINAL | {"open", "pending"}
            or not math.isfinite(order.opentm) or order.opentm <= 0
            or not math.isfinite(order.closetm) or (order.terminal and order.closetm < order.opentm)
            or order.volume <= 0 or not 0 <= order.filled <= order.volume
            or order.cost < 0 or order.fee < 0
            or (order.filled > 0 and (order.price <= 0 or order.cost <= 0))):
        raise ExchangeError("Inconsistent Kraken fill or timestamp")
    return order


class SpotExchange:
    def __init__(self, kraken_client, *, live=False, maker_seconds=90):
        self.client = kraken_client
        self.live = live is True
        if not 5 <= maker_seconds <= 600:
            raise ValueError("Maker lifetime must be between 5 and 600 seconds")
        self.maker_seconds = int(maker_seconds)
        self._pairs = {}
        self._submitted = set()

    def _call(self, name, data=None, *, public=False):
        endpoint = "/0/" + ("public/" if public else "private/") + name
        try:
            result = self.client._request(endpoint, data=dict(data or {}), private=not public)
        except Exception as exc:
            # Other errors, notably timeouts and duplicate client IDs, are ambiguous.
            if name == "AddOrder" and str(exc).startswith("Kraken error:"):
                for reason in ("Insufficient funds", "Order minimum not met", "Cost minimum not met",
                               "Cannot open position", "Trading agreement required"):
                    if f"EOrder:{reason}" in str(exc):
                        raise OrderRejected(reason) from None
            raise ExchangeError(f"Kraken {name} request failed") from None
        if not isinstance(result, dict):
            raise ExchangeError(f"Invalid Kraken {name} response")
        return result

    def balances(self):
        """Unencumbered units only. Do not count margin credit, staking or rewards."""
        rows = self._call("BalanceEx")
        free = {}
        for symbol, aliases in ASSETS.items():
            matches = [rows[a] for a in aliases if a in rows]
            if not matches:
                free[symbol] = ZERO
                continue
            if len(matches) != 1 or not isinstance(matches[0], dict):
                raise ExchangeError("Ambiguous Kraken balance")
            row = matches[0]
            held = _decimal(row.get("hold_trade", 0))
            used = _decimal(row.get("credit_used", 0))
            if min(held, used) < 0:
                raise ExchangeError("Invalid balance reservation")
            free[symbol] = max(ZERO, _decimal(row.get("balance")) - held - used)
        return free

    def open_positions(self):
        rows = self._call("OpenPositions")
        if not all(isinstance(r, dict) and r.get("pair") for r in rows.values()):
            raise ExchangeError("Malformed open position snapshot")
        return rows

    def open_orders(self):
        rows = self._call("OpenOrders").get("open")
        if not isinstance(rows, dict) or not all(isinstance(r, dict) for r in rows.values()):
            raise ExchangeError("Missing Kraken open order snapshot")
        return rows

    def quote(self, symbol):
        if symbol not in PAIRS:
            raise ExchangeError("Unsupported spot symbol")
        pair = PAIRS[symbol]
        if symbol not in self._pairs:
            raw = self._call("AssetPairs", {"pair": pair}, public=True)
            if len(raw) != 1 or symbol_for_pair(next(iter(raw))) != symbol:
                raise ExchangeError("Pair metadata mismatch")
            self._pairs[symbol] = next(iter(raw.values()))
        meta = self._pairs[symbol]
        ticker = self._call("Ticker", {"pair": pair}, public=True)
        if len(ticker) != 1 or symbol_for_pair(next(iter(ticker))) != symbol:
            raise ExchangeError("Ticker pair mismatch")
        book = next(iter(ticker.values()))
        try:
            dp = int(meta["lot_decimals"])
            if not 0 <= dp <= 18 or int(meta.get("lot_multiplier", 1)) != 1:
                raise ExchangeError("Unsupported lot size")
            tick = _decimal(meta["tick_size"])
            bid, ask = _decimal(book["b"][0]), _decimal(book["a"][0])
            min_volume, min_cost = _decimal(meta["ordermin"]), _decimal(meta["costmin"])
            if min(bid, ask, tick, min_volume, min_cost) <= 0 or bid > ask:
                raise ExchangeError("Invalid Kraken price or minimum")
            return Quote(pair, _floor(bid, tick), ask, min_volume, min_cost,
                         D(1).scaleb(-dp), tick, meta["status"])
        except (KeyError, IndexError, TypeError, ValueError):
            raise ExchangeError("Incomplete Kraken market data") from None

    def plan_buy(self, symbol, notional_usd, free_usd):
        q = self.quote(symbol)
        # Reserve the full taker fee even though all submitted buys are post-only.
        budget = min(_decimal(notional_usd), _decimal(free_usd) / D("1.008"))
        # Do not enter while the market disallows the normal spot market exit.
        if q.status != "online" or budget <= 0 or q.bid <= 0:
            return None
        volume = _floor(budget / q.bid, q.lot_step)
        if (volume < max(q.min_volume, BUY_FLOOR[symbol]) or volume * q.bid < q.min_cost
                or volume * q.bid > budget or volume * q.bid * D("1.008") > _decimal(free_usd)):
            return None
        return OrderPlan(symbol, q.pair, "buy", volume, q.bid)

    def plan_sell(self, symbol, owned_units, free_units):
        q = self.quote(symbol)
        volume = _floor(min(_decimal(owned_units), _decimal(free_units)), q.lot_step)
        if q.status != "online" or volume < q.min_volume or volume * q.bid < q.min_cost:
            return None
        return OrderPlan(symbol, q.pair, "sell", volume, None)

    def _payload(self, plan, client_id):
        if (not is_bot_id(client_id) or plan.symbol not in PAIRS or PAIRS[plan.symbol] != plan.pair
                or _decimal(plan.volume) <= 0):
            raise ExchangeError("Invalid spot order plan or client ID")
        data = dict(pair=plan.pair, type=plan.side, volume=format(plan.volume, "f"),
                    cl_ord_id=client_id)
        if plan.side == "buy" and _decimal(plan.price) > 0:
            # Exchange-side expiry also covers process termination before cancellation.
            data.update(ordertype="limit", price=format(plan.price, "f"), oflags="post,fciq",
                        timeinforce="GTD", expiretm=f"+{self.maker_seconds}")
        elif plan.side == "sell" and plan.price is None:
            data.update(ordertype="market", oflags="fciq")
        else:
            raise ExchangeError("Only post-only buys and spot market sells are allowed")
        return data

    def validate(self, plan, client_id):
        payload = self._payload(plan, client_id)
        result = self._call("AddOrder", dict(payload, validate="true"))
        if result.get("txid") or not result.get("descr"):
            raise ExchangeError("Unexpected Kraken validation result")
        return True

    def submit(self, plan, client_id):
        if not self.live:
            raise ExchangeError("Live submission disabled")
        payload = self._payload(plan, client_id)
        if client_id in self._submitted:
            raise ExchangeError("Already submitted. Only reconcile the pending order.")
        self._submitted.add(client_id)
        result = self._call("AddOrder", payload)
        ids = result.get("txid")
        if not isinstance(ids, list) or len(ids) != 1 or not _valid_txid(ids[0]):
            raise ExchangeError("Unconfirmed order submission")
        return ids[0]

    def active(self):
        orders = [_parse_order(k, v) for k, v in self.open_orders().items()
                  if is_bot_id(v.get("cl_ord_id"))]
        if any(o.terminal for o in orders) or len({o.client_id for o in orders}) != len(orders):
            raise ExchangeError("Inconsistent open orders")
        return orders

    def history(self, since: int):
        """Read all app-tagged orders closed since a UTC timestamp, oldest first."""
        if not isinstance(since, int) or since < 0:
            raise ExchangeError("Invalid history start")
        params = dict(start=max(0, since-1), closetime="close", with_cursor="true")
        seen, cursors, orders = set(), set(), {}
        while True:
            page = self._call("ClosedOrders", params)
            rows = page.get("closed")
            if not isinstance(rows, dict) or seen.intersection(rows):
                raise ExchangeError("Invalid or overlapping order history page")
            seen.update(rows)
            for txid, raw in rows.items():
                if not isinstance(raw, dict):
                    raise ExchangeError("Malformed Kraken history record")
                if not is_bot_id(raw.get("cl_ord_id")):
                    continue
                order = _parse_order(txid, raw)
                if not order.terminal or order.client_id in orders:
                    raise ExchangeError("Repeated client ID or nonterminal history record")
                if order.closetm >= since:
                    orders[order.client_id] = order
            cursor = page.get("cursor")
            if cursor is not None and not isinstance(cursor, dict):
                raise ExchangeError("Malformed Kraken history cursor")
            token = (cursor or {}).get("next")
            if token is None or token == "":
                if _decimal(page.get("count", 0)) > len(seen):
                    raise ExchangeError("Incomplete Kraken history")
                break
            if not rows or not isinstance(token, str) or token in cursors:
                raise ExchangeError("Invalid order history cursor")
            cursors.add(token)
            params["cursor"] = token
        return sorted(orders.values(), key=lambda o: (o.closetm, o.opentm, o.txid))

    def lookup(self, client_id, txid=None):
        if not is_bot_id(client_id):
            raise ExchangeError("Unknown bot client ID")
        if txid is not None:
            if not _valid_txid(txid):
                raise ExchangeError("Invalid order ID")
            rows = self._call("QueryOrders", {"txid": txid})
            if rows and set(rows) != {txid}:
                raise ExchangeError("Unexpected Kraken order ID")
        else:
            pending = self._call("OpenOrders", {"cl_ord_id": client_id}).get("open")
            closed = self._call("ClosedOrders", {"cl_ord_id": client_id}).get("closed")
            if not isinstance(pending, dict) or not isinstance(closed, dict):
                raise ExchangeError("Missing order search result")
            # The same order can transition to closed between the two calls.
            rows = {**pending, **closed}
        if not rows:
            return None
        if len(rows) != 1:
            raise ExchangeError("Ambiguous Kraken client ID")
        order = _parse_order(*next(iter(rows.items())))
        if order.client_id != client_id:
            raise ExchangeError("Mismatched Kraken client ID")
        return order

    def settle(self, client_id, txid=None, *, wait_seconds=90):
        """Return a confirmed terminal order, including partial fills on cancellation."""
        deadline = time.monotonic() + wait_seconds
        while True:
            order = self.lookup(client_id, txid)
            if order is None:
                raise ExchangeError("Order remains unconfirmed")
            if order.terminal:
                return order
            txid = order.txid
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(5, remaining))
        if self.live and order.side == "buy":
            try:
                self._call("CancelOrder", {"txid": txid})
            except ExchangeError:
                # A fill or the exchange-side expiry can win the cancellation race.
                pass
            for delay in (0, 2, 4):
                if delay:
                    time.sleep(delay)
                final = self.lookup(client_id, txid)
                if final is not None and final.terminal:
                    return final
        raise ExchangeError("No terminal order receipt. Reconcile before submitting again.")
