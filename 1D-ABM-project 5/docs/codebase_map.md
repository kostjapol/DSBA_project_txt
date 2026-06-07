# 1D ABM Simulator — Codebase Map

Internal map of the existing one-dimensional agent-based-model (1D ABM) financial-market
simulator, produced in Phase 0 before any modification. All names and signatures below were
read directly from the source tree under `AgentBasedModel/`.

## Package layout

```
AgentBasedModel/
  agents/agents.py        ExchangeAgent, Trader, Random, Fundamentalist, Chartist,
                          Universalist, MarketMaker
  events/events.py        Event base + FundamentalPriceShock, MarketPriceShock,
                          LiquidityShock, InformationShock, MarketMakerIn/Out, TransactionCost
  simulator/simulator.py  Simulator (the main loop) + SimulatorInfo (data capture & metrics)
  states/states.py        aggToShock (event-window aggregation) + trend/panic/disaster states
  utils/orders.py         Order + OrderList (doubly-linked limit order book)
  utils/math.py           mean, std, rolling, difference, quantile, aggregate
  visualization/          interactive matplotlib plots (plt.show based — not used headless)
main.py                   demo grid over trader mixes using aggToShock
experiments.py            pre-existing H1/H2/H3 scenario runner (3 replications) — superseded
                          by run_all.py in this project
```

## How a simulation is configured and launched

1. Create the market: `exchange = ExchangeAgent(price=100, std=25, volume=1000, rf=5e-4, transaction_cost=0)`.
   - The constructor calls `_fill_book(...)` which seeds the limit order book with ~`volume`
     random orders around `price ± std`, and fills a 100-element `dividend_book` (a geometric
     random walk of future dividends starting at `rf*price`).
2. Build a list of traders, each linked to the exchange (see Agent types below).
3. `simulator = Simulator(exchange=exchange, traders=[...], events=[...])`.
   - `Simulator.__init__` links every event to itself (`event.link(self)`) and constructs a
     `SimulatorInfo(exchange, traders)` accessible as `simulator.info`.
4. `simulator.simulate(n_iter, silent=True)` runs the loop and returns `self`.

The whole model is driven by Python's global `random` module (NOT numpy). **Calling
`random.seed(s)` before building the exchange makes a run fully deterministic** — verified:
identical seed → identical price path; different seed → different path.

## The main loop (`Simulator.simulate`, one pass per iteration `it`)

```
for it in range(n_iter):
    if events:  for event in events: event.call(it)   # 1. fire scheduled events
    info.capture()                                     # 2. record market & trader state
    for trader in traders:                             # 3. revalue chartist/universalist mood
        if Universalist: trader.change_strategy(info)
        elif Chartist:   trader.change_sentiment(info)
    random.shuffle(traders)                            # 4. randomize activation order
    for trader in traders: trader.call()               # 5. each trader acts once
    self._payments()                                   # 6. pay dividends + risk-free interest
    exchange.generate_dividend()                       # 7. advance the dividend book
```

Key consequence for shocks: **an event scheduled at `it` is applied *before* `info.capture()`
and before traders act that iteration**, so its effect is visible from iteration `it` onward.

## How events are scheduled at a given iteration `it`

`Event` base class (`events/events.py`):
- `__init__(self, it)` stores activation iteration `it`; `simulator` link is set later.
- `call(self, it)` returns `True` (a "skip" sentinel) when `it != self.it`, else `False`.
  Subclasses call `super().call(it)` and `return` early on the sentinel, so their effect runs
  exactly once, on iteration `it`.
- `link(self, simulator)` attaches the simulator and returns the event (used by `Simulator`).

Existing events relevant to this project:
| Event | Effect at `it` |
|---|---|
| `FundamentalPriceShock(it, price_change)` | `dividend_book = [d + price_change*rf for d in dividend_book]`. Shifts every future dividend, hence the dividend-based fundamental value. **Used for H2.** |
| `MarketPriceShock(it, price_change)` | adds `round(price_change,1)` to the price of every order currently in the book (both sides). A pure liquidity/price displacement. **Used in H1 scenarios.** |
| `InformationShock(it, access)` | sets `trader.access = access` for every `Fundamentalist`/`Universalist` (how many future dividends they can see). **Used in H1 scenarios.** |
| `LiquidityShock`, `MarketMakerIn/Out`, `TransactionCost` | other scenario levers, not central here. |

Note: there is **no `NewsShock` and no explicit single-coefficient price-update equation** in
the baseline code (confirmed). These are the gaps the project fills (see modification plan).

## Agent types and how they react to order imbalance

All inherit `Trader(market, cash, assets=0)`, which exposes `_buy_market/_sell_market`,
`_buy_limit/_sell_limit`, `_cancel_order`, and `equity()`. Each agent implements `call()`.

- **`Random(market, cash, assets=0, volume_scale=1.0)`** — noise trader. Randomly submits
  market / limit / cancel orders; price drawn 35% inside spread, 65% exponential delta outside.
  Order size = `draw_quantity()∈[1,5]` times `volume_scale` (`draw_scaled_quantity`).
  *(`volume_scale` already present — the H3 lever for noise traders.)*
- **`Fundamentalist(market, cash, assets=0, access=1, gamma=5e-3)`** — values the stock by a
  dividend-discount model `evaluate(dividends, risk_free)` over the next `access` dividends, then
  trades toward that fundamental price `pf`. Order size `draw_quantity(pf, p, gamma) =
  min(round(|pf-p|/p/gamma), 5)`: **smaller `gamma` ⇒ larger orders ⇒ more aggressive.**
  *(`gamma` already a constructor parameter — the H3 lever for fundamentalists.)*
- **`Chartist(market, cash, assets=0, volume_scale=1.0)`** — trend follower with a binary
  `sentiment` (Optimistic/Pessimistic). Buys/sells with the trend; `change_sentiment(info)`
  flips mood via a Lux–Marchesi-style opinion-propagation probability using the price derivative
  and the optimist/pessimist balance. Order size scaled by `volume_scale`.
  *(`volume_scale` already present — the H3 lever for chartists.)*
- **`Universalist(market, cash, assets=0, access=1, gamma=5e-3, volume_scale=1.0)`** — switches
  between Fundamentalist and Chartist strategies via `change_strategy(info)`.
- **`MarketMaker(market, cash, assets=0, softlimit=100)`** — posts two-sided limit quotes,
  skewing prices to mean-revert its inventory toward 0; enters a one-sided "panic" mode when
  inventory hits ±softlimit.

Order imbalance is handled implicitly by the **limit order book** (`OrderList`, a sorted doubly
linked list). Market orders walk the opposite side via `OrderList.fulfill`, transferring cash and
assets; the mid-price `exchange.price() = (best_bid + best_ask)/2` moves as aggressive orders
consume depth. There is no closed-form price-impact coefficient; price impact is emergent, which
is why the H3 "price-scaling coefficient *a*" is realised as the per-type order-size levers above.

## How price / returns / fundamental value are recorded (`SimulatorInfo`)

`info.capture()` is called once per iteration and appends to parallel lists:
- `prices` — mid-price `exchange.price()` at end of iteration.
- `spreads` — `{'bid','ask'}` best prices; `dividends` — dividend paid; `orders` — book depth.
- `equities`, `cash`, `assets`, `types`, `sentiments`, `returns` — per-trader dicts.

Derived series (methods on `SimulatorInfo`):
- `fundamental_value(access=1)` — dividend-discount fundamental per iteration (the *true*,
  dividend-based fundamental). News in H1 shifts *perceived* value, leaving this unchanged.
- `stock_returns(roll=None)` — simple returns `(p[i+1]-p[i])/p[i] + div[i]/p[i]`.
- `return_volatility(window)` / `price_volatility(window)` — rolling std.
- `liquidity(roll)` — spread / price.

## Event-window aggregation (`states/states.py: aggToShock`)

```python
aggToShock(sim, window, funcs) -> {str(event): {f_name: {
    'start','before','right before','after','right after','end'}}}
```
For each event in `sim.events` and each `(name, func)` in `funcs` (where `func(info, window)`
returns a series, e.g. prices or rolling volatility), it slices that series into pre-event
(`before`, `right before`), post-event (`after`, `right after`) and endpoint pieces around
`event.it`. **Used for H2** to collect pre/post statistics and reversion behaviour.

## Reproducibility notes for this machine

- Interpreter: **`py -3`** (Python 3.14). `python`/`python3` are a broken MS Store stub here.
- Headless plotting requires `matplotlib.use('Agg')` and an isolated `MPLCONFIGDIR`.
- Determinism: seed the global `random` module (and `numpy` for any added sampling) before
  building the exchange. `run_all.py` does both.
