"""One scheduled Kraken spot scan. Read only unless explicitly armed.

The durable ledger is Kraken's order history, scoped to this strategy's
client-order-ID namespace. No balances or order IDs go to public CI logs.
"""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import os
import sys
import time

from adaptive_exchange import ExchangeError, OrderRejected, SpotExchange, is_bot_id, new_client_id
from adaptive_reference import read_reference
from adaptive_signals import HORIZONS, MODES, SYMBOLS, Snapshot, live_snapshot
from kraken_bot_v4_advanced import Config, KrakenClient, Telegram

D = Decimal
EPOCH = int(datetime(2026, 12, 25, tzinfo=timezone.utc).timestamp())
SLOTS = 3


@dataclass
class Holding:
    quantity: D
    opened: float


@dataclass
class Account:
    positions: dict
    cash_change: D
    attempted: set


def account_from_history(orders, hour):
    """Apply terminal fills once. Unfilled and cancelled orders never create exposure."""
    positions, net, seen, attempted = {}, D(0), set(), set()
    seen_tx = set()
    for order in sorted(orders, key=lambda x: (x.closetm, x.opentm, x.txid)):
        if (not is_bot_id(order.client_id) or order.client_id in seen or not order.terminal
                or not order.txid or order.txid in seen_tx
                or order.symbol not in SYMBOLS or order.side not in ("buy", "sell")
                or not 0 <= order.filled <= order.volume):
            raise ExchangeError("Inconsistent history")
        seen.add(order.client_id)
        seen_tx.add(order.txid)
        if order.opentm >= hour:
            attempted.add(order.symbol)
        if not order.filled:
            continue
        current = positions.get(order.symbol)
        if order.side == "buy":
            if current:
                raise ExchangeError("Multiple entries for one symbol")
            positions[order.symbol] = Holding(order.filled, order.opentm)
            net -= order.cost + order.fee
        else:
            if not current or order.filled > current.quantity:
                raise ExchangeError("Sale exceeds recorded purchases")
            current.quantity -= order.filled
            if not current.quantity:
                del positions[order.symbol]
            net += order.cost - order.fee
    return Account(positions, net, attempted)


def cash_limit(setting, free, change):
    """Fixed seed plus realized/unrealized cash debits, or unencumbered USD only."""
    if setting == "available":
        return free
    try:
        seed = D(setting)
    except (InvalidOperation, TypeError, ValueError):
        raise ValueError("Invalid cash limit") from None
    if not seed.is_finite() or seed <= 0:
        raise ValueError("Invalid cash limit")
    return max(D(0), min(free, seed + change))


def execute(exchange, plan, alerts):
    """Never resubmit on an unknown response. Future scans reconcile with Kraken."""
    if not exchange.live:
        return None
    client_id = new_client_id()
    txid = exchange.submit(plan, client_id)
    order = exchange.settle(client_id, txid)
    if (order.txid != txid or order.client_id != client_id or not order.terminal
            or order.side != plan.side or order.symbol != plan.symbol
            or order.volume != plan.volume or order.filled > plan.volume):
        raise ExchangeError("Unexpected order result")
    if order.filled:
        alerts.append(order)
    return order


def reconcile(exchange, hour, required=()):
    history = exchange.history(EPOCH)
    known = {order.txid: order for order in history}
    if any(known.get(order.txid) != order for order in required):
        raise ExchangeError("Missing settlement in history")
    return account_from_history(history, hour)


def scan(exchange, snapshot, mode, limit, alerts, clock=time.time):
    now = clock()
    hour = int(now//3600) * 3600
    fresh = int(snapshot.hour.tz_localize("UTC").timestamp()) == hour
    recovered = []
    for order in exchange.active():
        if not exchange.live:
            raise ExchangeError("Open bot order in read-only mode")
        final = exchange.settle(order.client_id, order.txid, wait_seconds=10)
        recovered.append(final)
        if final.filled:
            alerts.append(final)
    account = reconcile(exchange, hour, recovered)
    balances = exchange.balances()
    blocked = False
    exits, buys, undersized = 0, 0, 0
    settled = []
    for symbol, position in account.positions.items():
        if balances[symbol] < position.quantity:
            blocked = True
            continue
        due = now >= position.opened + HORIZONS[symbol]*3600
        probability = snapshot.prob.get(symbol)
        if not due and not (fresh and probability is not None and 0 <= probability < .4):
            continue
        try:
            plan = exchange.plan_sell(symbol, position.quantity, balances[symbol])
        except ExchangeError:
            blocked = True
            continue
        if plan is None:
            # Never top up an untradeable partial fill or sell someone else's assets.
            blocked = True
            continue
        exits += 1
        try:
            order = execute(exchange, plan, alerts)
        except OrderRejected:
            blocked = True
            continue
        if order is not None:
            settled.append(order)
            if order.filled != position.quantity:
                blocked = True
    if settled:
        account = reconcile(exchange, hour, settled)
        balances = exchange.balances()
    if exchange.open_positions() or exchange.open_orders():
        blocked = True
    if blocked:
        raise ExchangeError("Account needs reconciliation before new entries")
    if (not fresh or snapshot.problems or mode not in MODES or set(snapshot.prob) != set(SYMBOLS)
            or not all(0 <= p <= 1 for p in snapshot.prob.values())):
        raise ExchangeError("Stale or incomplete market data")
    if len(account.positions) > SLOTS:
        raise ExchangeError("More positions than configured")
    cash = cash_limit(limit, balances["USD"], account.cash_change)
    equity = cash + sum(pos.quantity * exchange.quote(symbol).bid
                        for symbol, pos in account.positions.items())
    fraction = D(".11") if snapshot.gainers is not None and snapshot.gainers >= 4 else D(".09")
    if D(str(snapshot.fraction)) != fraction:
        raise ValueError("Unexpected size")
    if mode != "cash":
        choices = [s for s in snapshot.buys if s not in account.positions and s not in account.attempted]
        if len(set(choices)) != len(choices) or any(s not in SYMBOLS for s in choices):
            raise ValueError("Unexpected candidates")
        for symbol in choices[:max(0, SLOTS-len(account.positions))]:
            # Do not add to coins held outside this strategy.
            if balances[symbol] > 0:
                continue
            plan = exchange.plan_buy(symbol, equity*fraction, cash)
            if plan is None:
                undersized += 1
                continue
            if int(clock()//3600)*3600 != hour:
                raise ExchangeError("Signal expired before execution")
            if plan.price * plan.volume > min(equity*fraction, cash / D("1.008")):
                raise ExchangeError("Purchase exceeds limit")
            order = execute(exchange, plan, alerts)
            buys += 1
            if order is None:
                cash -= plan.price * plan.volume * D("1.008")
            else:
                cash -= order.cost + order.fee
                settled.append(order)
    if settled:
        reconcile(exchange, hour, settled)
    return exits, buys, undersized


def notify(alerts):
    if not alerts or not Config.TELEGRAM_BOT_TOKEN or not Config.TELEGRAM_CHAT_ID:
        return
    rows = ["<b>Kraken spot fills</b>"]
    for order in alerts:
        rows.append(f"• {order.side.upper()} {order.symbol} · {order.filled:f} at ${order.price:f}")
    Telegram(Config.TELEGRAM_BOT_TOKEN, Config.TELEGRAM_CHAT_ID).send("\n".join(rows))


def spot_state_rows(kraken):
    """Weekly report uses the same exchange ledger without loading stale margin state."""
    try:
        history = SpotExchange(kraken).history(EPOCH)
        book = account_from_history(history, int(time.time()))
    except Exception:
        return ["- Kraken spot history unavailable"]
    rows = [f"- Tracked spot holdings: {len(book.positions)}/{SLOTS}",
            f"- Confirmed spot fills: {sum(o.filled > 0 for o in history)}"]
    for symbol, holding in book.positions.items():
        due = datetime.fromtimestamp(holding.opened + HORIZONS[symbol]*3600, timezone.utc)
        rows.append(f"- {symbol} {holding.quantity:f} units · exit due {due:%Y-%m-%d %H:%M UTC}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Submit qualifying real orders if armed")
    parser.add_argument("--check", action="store_true", help="Check Kraken pair rules and validate a buy without trading")
    args = parser.parse_args()
    if args.live and (args.check or os.getenv("ADAPTIVE_SPOT_LIVE") != "true"):
        raise ValueError("Live mode is not armed")
    if not Config.KRAKEN_API_KEY or not Config.KRAKEN_API_SECRET:
        raise ValueError("Missing Kraken credentials")
    limit = os.getenv("ADAPTIVE_CAPITAL_USD") or ("" if args.live else "available")
    cash_limit(limit, D(0), D(0))
    client = KrakenClient(Config.KRAKEN_API_KEY, Config.KRAKEN_API_SECRET, "https://api.kraken.com")
    exchange = SpotExchange(client, live=args.live)
    try:
        mode = read_reference()
    except (ValueError, OSError):
        mode = None
    try:
        snapshot = live_snapshot(mode)
    except Exception:
        # Even a price feed outage cannot suppress an already due timed sale.
        import pandas as pd
        hour = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h")
        snapshot = Snapshot(hour, .09, None, (), {}, {}, ("Missing forecasts",))
    print(f"Adaptive spot {'LIVE' if args.live else 'READ ONLY'} · UTC {snapshot.hour} · "
          f"mode {mode} · {len(snapshot.prob)}/6 forecasts · {snapshot.fraction:.0%} size · "
          f"{len(snapshot.buys)} eligible signals", flush=True)
    for issue in snapshot.problems:
        print(issue)
    alerts = []
    try:
        exits, buys, small = scan(exchange, snapshot, mode, limit, alerts)
        if args.check:
            free = exchange.balances()["USD"]
            plans = [exchange.plan_buy(symbol, D(str(snapshot.fraction))*free, free)
                     for symbol in SYMBOLS]
            test = next((p for p in plans if p is not None), None)
            if test:
                exchange.validate(test, new_client_id())
                print("Kraken validation-only order accepted. No execution.")
            else:
                print("All six markets checked. No purchase fits current minimums.")
        print(f"Scan complete · {exits} sell plans · {buys} buy plans · "
              f"{small} below minimum · {len(alerts)} confirmed fills")
    finally:
        if args.live:
            notify(alerts)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # CI logs are public. Do not print responses, cash, balances or order IDs.
        message = str(error) if isinstance(error, ExchangeError) else type(error).__name__
        print(f"Adaptive spot scan stopped: {message}", file=sys.stderr)
        sys.exit(1)
