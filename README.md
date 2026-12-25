# Kraken Trading Bot

This repo runs a small Kraken trading setup from GitHub Actions.

## Adaptive Kraken Pro spot controller

The [scheduled controller](.github/workflows/ml-live-trade.yml) runs
`adaptive_spot.py`. It requests a scan every 15 minutes. GitHub Actions may
delay or skip runs. Each scan uses the last closed UTC hour.

The six-coin model chooses among its entry filters monthly. Every day it
counts the coins with positive 28-day returns. New spot purchases target 11%
of strategy equity when at least four rose and 9% otherwise. It allows three
holdings, skips undersized purchases and never borrows. See
[operation and recovery](ADAPTIVE_SPOT.md) for account limits, dry runs,
monthly reference generation and order reconciliation.

### Legacy margin trader (unscheduled)

The older `ml_live_trade.py` can still submit leveraged trades if started
directly. Do not run it alongside the spot controller. The following notes
describe historical margin settings only.

Coins: `XRP-USD, LINK-USD, ADA-USD`.

How it trades:

- Long-only (shorts historically destroyed equity in regime research).
- Buy when `prob_up > 0.65` with a **fixed** threshold (dynamic breakeven raise
  disabled via `ML_LIVE_USE_DYNAMIC_THRESHOLD=false`).
- Fear & Greed is used as a model feature and as an entry filter; the 25–40
  fear bucket is skipped.
- Each trade normally uses 20% of usable margin at 2x leverage; signals with
  `prob_up >= 0.78` use 33%, capped by remaining available margin.
- On small accounts, size is bumped up to Kraken's minimum order when affordable.
- Hold ~2 days (48 x 1h bars), then close on a time-based exit; early exit if
  model `prob_up` drops below 0.40.
- At most one position per coin, up to 3 open positions.
- Entries try post-only maker limit orders first, then can fall back to market
  if allowed by the live entry logic.
- Exits are always market orders (a time-boxed strategy must be able to get out).
- Before opening new live positions, the bot checks Kraken's open positions so
  a missing or stale `ml_live_state.json` does not create duplicate exposure in
  the same coin.

State (which positions we opened and when to close them) is saved to
`ml_live_state.json` and cached between runs so it survives independent cron runs.

The broader five-coin profile remains easy to reproduce with environment
overrides, but the latest portfolio test produced lower ending equity.

To test safely, run the workflow manually with `dry_run=true` — it runs the full
logic without placing real orders.

### Telegram trade alerts and weekly portfolio report

File: `daily_portfolio_report.py`

Workflow: `.github/workflows/daily-portfolio-report.yml`

The portfolio update is scheduled for Mondays at 09:00 in Tokyo and Seoul
(00:00 UTC). The original file names still work for manual runs.

The live trader sends one Telegram alert per scan with confirmed Kraken
fills. Routine scans, skipped orders, failures and dry runs stay in the
workflow logs. If Kraken cannot confirm a fill during that scan, the bot
logs the verification issue and omits that fill from the alert.

### Manual Workflows

These are not scheduled automatically:

- `.github/workflows/trading-bot-v4.yml` (old V4 swing bot)
- paper-trading workflows

Use them manually only when needed.

## Required GitHub Secrets

Set these in GitHub:

`Settings -> Secrets and variables -> Actions`

Required:

```text
KRAKEN_API_KEY
KRAKEN_API_SECRET
TELEGRAM_BOT_TOKEN
TELEGRAM_CHAT_ID
```

Optional:

```text
NEWSDATA_API_KEY
CRYPTOCOMPARE_API_KEY
```

Do not commit real keys to the repo.

## Common Commands

Check the adaptive controller with no real orders.

```bash
gh workflow run ml-live-trade.yml --ref main -f dry_run=true
```

To send an extra portfolio report manually, run

```bash
gh workflow run daily-portfolio-report.yml \
  --ref main
```

Check the account in read-only mode locally.

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/python adaptive_spot.py
```

### Legacy research

Run the legacy ML V2 validation backtest.

```bash
venv/bin/python ml_strategy_backtest.py \
  --symbols XRP-USD,LINK-USD,ADA-USD \
  --period 720d \
  --horizon 48 \
  --buy-thr 0.70 \
  --sell-thr 0 \
  --exit-thr 0.40 \
  --fng-filter \
  --fee 0.0023 \
  --entry-fee 0.0023 \
  --exit-fee 0.0040 \
  --margin-open-fee 0.0002 \
  --rollover-fee 0.0002 \
  --no-dynamic-threshold \
  --out ml_strategy_trades_live_v2.csv
```

Run the long-history profit harness:

```bash
venv/bin/python research_long_history_profit_harness.py --reuse-trades
```

Run the V2/V3 fee-sensitivity research sweep:

```bash
venv/bin/python research_v2_v3_profitability.py
```

Research the old V4 bear-market short profile with margin fees included:

```bash
venv/bin/python backtest.py \
  --symbols BTC-USD,ETH-USD \
  --period 720d \
  --interval 1h \
  --leverage 2 \
  --directions short \
  --trend-ema 200 \
  --fee 0.0040 \
  --exit-fee 0.0080 \
  --margin-open-fee 0.0004 \
  --rollover-fee-4h 0.0004 \
  --spread-slippage-buffer 0.0015 \
  --min-confidence 0.80 \
  --max-signal-age-hours 12 \
  --min-expectancy-pct 0.25 \
  --out v4_short_bear_research.csv
```

## Main Files

```text
adaptive_spot.py                Scheduled adaptive Kraken spot controller
ml_live_trade.py                Legacy ML margin trader (manual only)
ml_strategy.py                  ML V2/V3 strategy logic
kraken_bot_v4_advanced.py       old V4 swing bot (manual only)
research_v2_v3_profitability.py V2/V3 walk-forward fee-sensitivity research
daily_portfolio_report.py       Telegram portfolio report
.github/workflows/              GitHub schedules and manual workflows
.env.example                    local environment template
```

## State Files

These files are generated and should not be committed:

```text
ml_live_state.json
v4_position_state.json
rl_state.json
.env
```

## Current Operating Model

GitHub Actions is the scheduled runtime.

Only `ml-live-trade.yml` schedules exchange execution. The monthly reference
job handles public data only. The independent six-coin paper comparison
never receives trading credentials. The weekly Telegram report reads spot
holdings from the strategy's own Kraken order history.
