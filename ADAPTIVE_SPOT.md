# Adaptive Kraken spot execution

`ml-live-trade.yml` is the only scheduled trading controller. The default
entry point is read-only. The workflow runs on main and uses the same
concurrency group as the former margin bot. The 15-minute cron requests
scans but cannot guarantee exact execution times. Keep any other live
controller off this account. No margin position is converted or closed
during migration. A pending order or open margin position blocks new buys.

## Operating modes

- `python adaptive_spot.py` reads current signals, tagged Kraken orders,
  positions and balances. It never submits or cancels orders or sends alerts.
- `python adaptive_spot.py --check` also checks all six markets and sends a
  validation-only request if a purchase would meet its minimum. A manual
  dispatch defaults to this check. No real order can be placed in check mode.
- Live execution requires `--live`, the repository variable
  `ADAPTIVE_SPOT_LIVE=true`, and the Actions secret `ADAPTIVE_CAPITAL_USD`.
  The workflow supplies the flag for scheduled runs or an explicit
  non-dry manual dispatch when armed. Legacy margin environment settings
  cannot activate this controller.
- A positive USD seed limits strategy cash to that amount plus net proceeds
  and less purchases and fees since inception. Available USD always caps
  spending. The explicit value `available` includes every freely available
  USD deposit. Unrelated currencies and other holdings never fund buys.
  No secret or balance belongs in Git.
- Disarming also stops automated sales. Review tagged holdings and outstanding
  orders before pausing the workflow. Never remove an API permission or
  capital setting while relying on automated exits.

Kraken permissions needed include query funds, query open and closed orders
and trades, place orders and cancel orders. Withdrawals are unnecessary.
The controller uses the existing Kraken and Telegram Actions secrets.

## Signals and orders

Every UTC month, the public-data job in `adaptive-reference.yml` checks
for a current reference. A new month runs four $100 simulations over the
preceding 12 months. These reference simulations retain the research cost
assumptions, including simulated leverage. The winning filter alone passes
to the unleveraged controller. If none beats cash, the controller pauses
entries. The job retries on its next schedule when the latest archive is
unavailable. A stale or malformed decision prevents new purchases. Existing
positions can still exit. The checked-in December decision is a bootstrap
calculated from public data.

At each scan, Yahoo USD histories and lagged public sentiment supply the
forecasts. The strategy uses a 24-hour ranking, 14-day ranking, both or
neither, depending on the monthly decision. Rankings require the top three
of six, with ties across the cutoff excluded. Purchases use 9% of strategy
equity or 11% if at least four coins rose over the last 28 completed UTC
days. Missing breadth endpoints keep the smaller size. Missing forecasts
or incomplete rank inputs pause buys. There are at most three holdings.

Buys use post-only limit orders at the bid with 90-second expiration and
no market fallback. Unfilled orders may miss simulated trades. The bot
skips undersized purchases and symbols already held externally. It skips
same-symbol attempts already recorded in the current UTC hour. Confirmed
fills alone establish bot inventory. Spot market sells use only those units
at a scan after 24 hours for ADA, 48 for DOGE or 72 for LINK, SOL, XLM
and XRP, or earlier when the model probability drops below 40%. Timed
exits remain available during market-data outages. No drawdown is guaranteed.

## Recovery

The source of truth is Kraken open and closed orders tagged with the
dedicated client ID prefix `as9b11` since December 25, 2026 UTC. Reserve the
prefix for this strategy. The trader queries, reconciles and checks partial
fills on each invocation. Never modify its holdings manually while it is
running. Incomplete history, holdings mismatches, unresolved orders or a
remaining sale below minimum require reconciliation before new purchases.
Check the Kraken order history before retrying any uncertain submission.
A fill discovered only in historical records after a connection failure
may lack an immediate Telegram alert. The weekly report reads the exchange
ledger. No private trading state is uploaded to public CI artifacts.
