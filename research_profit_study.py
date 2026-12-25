"""Offline, portfolio-level comparison on frozen predictions. No exchange connection."""
from dataclasses import dataclass
import argparse

import numpy as np
import pandas as pd

from portfolio_profiles import SIX_COIN_V2
from research_profit_forecasts import ROOT, COINS, START, candles

# Larger of the bot and Dec 25 Kraken public asset-pair minimums.
MIN_UNITS = dict(ADA=20, DOGE=50, LINK=.55, SOL=.05, XLM=30, XRP=10)
PROFILES = list(SIX_COIN_V2.symbols.values())
HOURS = np.array([p.horizon for p in PROFILES])
FLOORS = np.array([p.buy_thr for p in PROFILES])
PERIODS = {
    'development': ('2021-01-01', '2024-01-01'),
    'comparison': ('2024-01-01', '2026-01-01'),
    'check': ('2026-01-01', '2026-12-25'),
    'recent': ('2026-07-10', '2026-12-25'),
}


@dataclass(frozen=True)
class Rule:
    name: str = 'current'
    offset: float = 0.
    exit_p: float = .40
    hold_factor: float = 1.
    extra_hours: int = 0
    fraction: float = .33
    slots: int = 3
    fear_filter: bool = True
    pause_crash: bool = False
    positive_btc: bool = False
    entry_fee: float = .004
    timed_fee: float = .008
    financing: float = .0004
    threshold_financing: float = .0004
    friction: float = .0015
    old_threshold: bool = False


RULES = [
    Rule(), Rule('two slots', slots=2), Rule('25% sizing', fraction=.25),
    Rule('raise entry 2pp', offset=.02), Rule('lower entry 2pp', offset=-.02),
    Rule('exit below 45%', exit_p=.45), Rule('exit below 35%', exit_p=.35),
    Rule('half time', hold_factor=.5), Rule('extend 24h', extra_hours=24),
    Rule('no early exit', exit_p=0), Rule('omit fear filter', fear_filter=False),
    Rule('pause after BTC -5% day', pause_crash=True),
    Rule('BTC above 200h EMA', positive_btc=True),
    Rule('0.025% funding estimate', threshold_financing=.00025),
    # Second round after reviewing 2021–25. Still charge 0.04% when settling P&L.
    Rule('25% + updated rate', fraction=.25, threshold_financing=.00025),
    Rule('20% sizing', fraction=.20),
    Rule('20% + updated rate', fraction=.20, threshold_financing=.00025),
]
SENSITIVITY = [
    Rule('older entry costs', old_threshold=True),
    Rule('all taker entries', entry_fee=.008),
    Rule('maker timed exits', timed_fee=.004),
    Rule('0.025% actual financing', financing=.00025),
]


def load_panel():
    frames = [pd.read_csv(ROOT/f'{c}_forecasts.csv', index_col='time', parse_dates=True)
              for c in COINS]
    history = [candles(c).loc[START:] for c in COINS]
    idx = history[0].index
    if not all(f.index.equals(idx) for f in frames + history):
        raise ValueError('Input and prediction calendars must agree')
    panel = {k: np.column_stack([d[k].values for d in src])
             for src in (history, frames) for k in src[0]}
    btc = candles('BTC').Close
    panel['btc_day'] = btc.pct_change(24).shift(1).reindex(idx).values
    panel['btc_trend'] = (btc > btc.ewm(span=200, adjust=False).mean()).shift(1).reindex(idx).values
    panel['time'] = idx
    panel['hour'] = np.asarray((idx - START) / pd.Timedelta(hours=1), dtype=int)
    return panel


def select(panel, rule):
    """Rank all coins together using only the prior closed bar."""
    p, w, loss = (panel[k] for k in ('prob', 'win', 'loss'))
    cost = .004 + .008 + .0015 + (1 + HOURS // 4) * rule.threshold_financing
    if rule.old_threshold:
        cost = .0023 + .004 + .0015 + (1 + HOURS // 4) * .0002
    cutoff = np.clip(np.maximum(FLOORS, (loss + cost) / (w + loss)), .50, .95)
    eligible = p > cutoff + rule.offset
    if rule.fear_filter:
        eligible &= ~((panel['fear'] >= 25) & (panel['fear'] < 40))
    if rule.pause_crash:
        eligible &= (panel['btc_day'] > -.05)[:, None]
    if rule.positive_btc:
        eligible &= panel['btc_trend'][:, None].astype(bool)
    score = (p * w - (1 - p) * loss - cost) / panel['vol']
    return np.where(eligible, score, -np.inf)


@dataclass
class Position:
    coin: int
    i: int
    hour: int
    entry: float
    amount: float  # entry notional
    initial_fee: float

    def mark(self, price, hour, rule, exit_fee=.008):
        gross = self.amount * (price / self.entry - 1)
        cost = (self.initial_fee + self.amount * ((hour - self.hour) // 4) * rule.financing
                + (self.amount + gross) * exit_fee)
        return gross - cost, cost


def simulate(panel, scores, rule, start, end, interval=1, phase=0, lag=0, timed_changes=None,
             hourly_exits=False, scan_mask=None, size_scale=None, bump_minimum=True,
             spot_only=False, equity_log=None, starting_balance=100.,
             exit_policy=None, cooldown_hours=0):
    """Enter and exit at the next open. Lag delays both decisions by whole bars.

    Capital includes open P&L and accrued costs. Stop the sample if an hourly
    close reaches the 50% margin-level diagnostic. This is not a liquidation model.
    Optional size_scale is a decision-time matrix of exposure reductions. A
    scaled order below the exchange minimum is skipped, never rounded up.
    In spot_only mode, fraction is the actual purchase as a share of equity.
    Reserve cash including fees, charge no financing and do not backfill
    shortlisted orders rejected for size. equity_log records active hours
    at the close, including the first flat hour following an exit.
    Optional exit_policy receives the open position, signal index, elapsed
    hours and normal exit reason (or None). A stop blocks immediate re-entry.
    """
    if not np.isfinite(starting_balance) or starting_balance <= 0:
        raise ValueError("Expected positive starting cash")
    if spot_only:
        if rule.financing != 0 or not 0 < rule.fraction <= 1:
            raise ValueError("Spot mode needs zero financing and a fraction in (0, 1]")
        bump_minimum = False
    if size_scale is not None:
        if size_scale.shape != scores.shape:
            raise ValueError("size_scale must match the time and coin axes of scores")
        bump_minimum = False
    ts, hours = panel['time'], panel['hour']
    op, close, low, prob = (panel[k] for k in ('Open', 'Close', 'Low', 'prob'))
    i0, stop = ts.searchsorted([pd.Timestamp(start), pd.Timestamp(end)])
    scan = (hours % interval == phase) if scan_mask is None else scan_mask.copy()
    if lag:
        scan[:lag] = False
    candidates = np.isfinite(scores).any(axis=1)
    trigger = np.flatnonzero(scan & np.roll(candidates, lag))
    trigger = trigger[(trigger >= i0) & (trigger < stop)]
    capital = peak = float(starting_balance)
    worst = max_dd = 0.
    min_level = min_low_level = np.inf
    positions = {}
    next_entry = {}
    trades = []
    skipped_size = 0
    max_hold = (HOURS * rule.hold_factor).astype(int) + rule.extra_hours
    min_sizes = [MIN_UNITS[c] for c in COINS]

    def sell(c, price, hour, why, when):
        nonlocal capital
        if cooldown_hours or why == 'stop':
            next_entry[c] = hour + max(1, cooldown_hours)
        pos = positions.pop(c)
        net, fees = pos.mark(price, hour, rule, rule.timed_fee if why == 'time' else .008)
        if timed_changes and why == 'time':
            # Apply the paired change in net proceeds relative to a taker sale.
            net += pos.amount * price / pos.entry * timed_changes.get((COINS[c], when), 0.)
        capital += net
        trades.append(dict(coin=COINS[c], entry=ts[pos.i], exit=when, entry_price=pos.entry,
                           exit_price=price, notional=pos.amount, fees=fees, pnl=net, reason=why))

    i = i0
    halted = False
    while i < stop:
        if not positions:
            k = trigger.searchsorted(i)
            if k == len(trigger):
                break
            i = int(trigger[k])
        h = int(hours[i])
        if scan[i] or (hourly_exits and i >= lag):
            t = i - lag
            for c, pos in list(positions.items()):
                reason = None
                if h - pos.hour >= max_hold[c]:
                    reason = 'time'
                elif prob[t,c] < rule.exit_p:
                    reason = 'model'
                if exit_policy is not None:
                    reason = exit_policy(pos, t, h - pos.hour, reason)
                if reason is not None:
                    sell(c, op[i,c], h, reason, ts[i])
            if scan[i] and candidates[t] and len(positions) < rule.slots:
                equity = capital + sum(pos.mark(op[i,c], h, rule, 0)[0]
                                       for c, pos in positions.items())
                if spot_only:
                    free = capital - sum(pos.amount + pos.initial_fee for pos in positions.values())
                else:
                    free = equity - sum(pos.amount/2 for pos in positions.values())
                reserve = 1. if spot_only else .5
                entry_rate = rule.entry_fee + rule.financing + rule.friction
                shortlist = rule.slots - len(positions)
                for c in np.argsort(-scores[t], kind='stable'):
                    if not np.isfinite(scores[t,c]) or len(positions) >= rule.slots:
                        break
                    if c in positions or h < next_entry.get(c, h):
                        continue
                    if spot_only:
                        if shortlist == 0:
                            break
                        shortlist -= 1
                    minimum = max(.50, op[i,c] * min_sizes[c])
                    scale = 1. if size_scale is None else size_scale[t,c]
                    if not 0 < scale <= 1:
                        continue
                    target = rule.fraction * equity * scale / reserve
                    if bump_minimum:
                        target = max(minimum, target)
                    amount = min(target, free / (reserve + entry_rate))
                    if amount < minimum:
                        skipped_size += 1
                        continue
                    positions[c] = Position(c, i, h, op[i,c], amount, amount * entry_rate)
                    free -= amount * (reserve + entry_rate)
        if positions:
            marked = capital + sum(p.mark(close[i,c], h+1, rule)[0] for c,p in positions.items())
            floor = capital + sum(p.mark(low[i,c], h+1, rule)[0] for c,p in positions.items())
            # The synchronized lows are deliberately conservative. They need not coincide.
            worst = max(worst, 1 - floor / peak)
            if not spot_only:
                reserved = sum(p.amount/2 for p in positions.values())
                level = marked / reserved
                min_level = min(level, min_level)
                min_low_level = min(floor / reserved, min_low_level)
                halted = level <= .50
            if halted or i == stop-1:
                for c in list(positions):
                    sell(c, close[i,c], h+1, 'risk' if halted else 'boundary',
                         ts[i] + pd.Timedelta(hours=1))
        else:
            marked = capital
            floor = capital
        if equity_log is not None:
            equity_log.append((ts[i] + pd.Timedelta(hours=1), marked, floor))
        peak = max(peak, marked)
        max_dd = max(max_dd, 1 - marked/peak)
        if halted:
            break
        i += 1
    assert not positions
    assert abs(capital - starting_balance - sum(t['pnl'] for t in trades)) < 1e-7
    summary = dict(rule=rule.name, interval=interval, phase=phase, lag=lag, final=capital,
                   trades=len(trades), wins=sum(t['pnl']>0 for t in trades),
                   fees=sum(t['fees'] for t in trades), drawdown=100*max_dd,
                   adverse=100*max(worst,max_dd), minimum_margin_pct=100*min_level,
                   minimum_low_margin_pct=100*min_low_level, halted=halted)
    if spot_only:
        summary.update(skipped_size=skipped_size, minimum_margin_pct=np.nan,
                       minimum_low_margin_pct=np.nan)
    return summary, trades


def run(check=False):
    panel = load_panel()
    results, details = [], []
    periods = ['check', 'recent'] if check else ['development', 'comparison']
    tag = 'check' if check else 'study'
    for rule in RULES + SENSITIVITY:
        scores = select(panel, rule)
        for period in periods:
            windows = [(period, *PERIODS[period])]
            if not check:
                windows += [(str(y), f'{y}-01-01', f'{y+1}-01-01') for y in
                            (range(2021,2024) if period=='development' else range(2024,2026))]
            for key, start, end in windows:
                scans = [(1,0,0)]
                if key == period and rule in RULES:
                    scans.extend([(6,phase,0) for phase in range(6)] + [(1,0,1)])
                for interval, phase, lag in scans:
                    summary, trades = simulate(panel, scores, rule, start, end, interval, phase, lag)
                    results.append(dict(period=key, **summary))
                    if key == period and interval == 1 and not lag:
                        details.extend(dict(period=key, rule=rule.name, **t) for t in trades)
    frame = pd.DataFrame(results)
    frame.to_csv(ROOT/f'{tag}_results.csv', index=False)
    pd.DataFrame(details).to_csv(ROOT/f'{tag}_trades.csv', index=False)
    view = frame.query('interval==1 and lag==0')
    print(view.pivot(index='rule', columns='period', values='final').round(2).to_string())
    for key in periods:
        print(key)
        print(view[view.period==key][['rule','trades','wins','final','fees','drawdown','adverse',
                                     'minimum_margin_pct','halted']].round(2).to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Reveal the final 2026 period separately')
    run(parser.parse_args().check)
