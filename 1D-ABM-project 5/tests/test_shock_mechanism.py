"""
Smoke / unit tests for the exogenous-shock mechanism added to the 1D ABM.

Verifies the three properties required by the project brief:
  1. Shocks fire at exactly the right iteration (and nowhere else).
  2. The added news mechanism is inert when shocks are disabled or zero-magnitude
     (baseline behaviour is byte-identical), and shocks act only from iteration `it` on.
  3. Runs are deterministic given a fixed seed, both with and without shocks.

Runnable two ways:
    py -3 tests/test_shock_mechanism.py     # prints PASS/FAIL, exits non-zero on failure
    py -3 -m pytest tests/                  # standard pytest collection
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from AgentBasedModel import (
    Chartist, ExchangeAgent, Fundamentalist, FundamentalPriceShock, MarketMaker,
    NewsShock, Random, Simulator, Universalist,
)

CASH = 10 ** 3


def build_simulator(seed, events):
    """Deterministically build a standard-population simulator for a given seed."""
    random.seed(seed)
    exchange = ExchangeAgent(price=100, std=25, volume=1000, rf=5e-4)
    traders = [
        *[Random(exchange, CASH) for _ in range(20)],
        *[Fundamentalist(exchange, CASH) for _ in range(20)],
        *[Chartist(exchange, CASH) for _ in range(20)],
        *[Universalist(exchange, CASH) for _ in range(10)],
        *[MarketMaker(exchange, CASH) for _ in range(1)],
    ]
    return Simulator(exchange=exchange, traders=traders, events=events)


def run_prices(seed, events, n_iter=150):
    sim = build_simulator(seed, events)
    sim.simulate(n_iter, silent=True)
    return list(sim.info.prices), sim


# --------------------------------------------------------------------------- tests

def test_determinism_baseline():
    """Same seed, no shocks => identical price path; different seed => different."""
    a, _ = run_prices(1, [])
    b, _ = run_prices(1, [])
    c, _ = run_prices(2, [])
    assert a == b, 'baseline not deterministic for a fixed seed'
    assert a != c, 'different seeds produced identical paths (seeding broken)'


def test_zero_shift_news_is_noop():
    """A NewsShock with zero magnitude must not change the baseline path at all."""
    base, _ = run_prices(1, [])
    zero, _ = run_prices(1, [NewsShock(it=50, fundamental_shift=0.0)])
    assert base == zero, 'zero-magnitude news shock perturbed the baseline path'


def test_news_shock_acts_only_from_its_iteration():
    """News at it=50 must leave prices[:51] identical to baseline, then diverge."""
    it = 50
    base, _ = run_prices(1, [])
    treat, sim = run_prices(1, [NewsShock(it=it, fundamental_shift=15.0)])
    # prices[0..it] are captured before traders act on the shocked iteration:
    assert base[:it + 1] == treat[:it + 1], 'news shock altered the path before its iteration'
    assert base != treat, 'news shock had no effect on the path at all'


def test_news_shock_fires_at_right_iteration_in_capture():
    """The captured perceived-shift series jumps exactly at `it` (permanent decay=1.0)."""
    it = 60
    shift = 20.0
    _, sim = run_prices(1, [NewsShock(it=it, fundamental_shift=shift)])
    shifts = sim.info.news_shifts
    assert abs(shifts[it - 1]) < 1e-9, f'news bias non-zero before shock: {shifts[it - 1]}'
    assert abs(shifts[it] - shift) < 1e-9, f'news bias != {shift} at shock iter: {shifts[it]}'
    assert abs(shifts[it + 5] - shift) < 1e-9, 'permanent news (decay=1.0) did not persist'


def test_news_decay_is_transient():
    """With news_decay < 1, the perceived shift must decay geometrically after `it`."""
    it = 40
    shift = 20.0
    decay = 0.8
    random.seed(3)
    exchange = ExchangeAgent(price=100, std=25, volume=1000, rf=5e-4)
    traders = [
        *[Random(exchange, CASH) for _ in range(20)],
        *[Fundamentalist(exchange, CASH, news_decay=decay) for _ in range(20)],
        *[Chartist(exchange, CASH) for _ in range(20)],
        *[MarketMaker(exchange, CASH) for _ in range(1)],
    ]
    sim = Simulator(exchange=exchange, traders=traders,
                    events=[NewsShock(it=it, fundamental_shift=shift)])
    sim.simulate(60, silent=True)
    shifts = sim.info.news_shifts
    assert abs(shifts[it] - shift) < 1e-9, 'shift not applied at it'
    # one iteration later it has decayed once
    assert abs(shifts[it + 1] - shift * decay) < 1e-6, 'news bias did not decay by one step'
    assert abs(shifts[it + 3] - shift * decay ** 3) < 1e-6, 'news bias decay not geometric'


def test_fundamental_price_shock_modifies_dividend_book_at_it():
    """FundamentalPriceShock adds price_change*rf to every dividend, only at `it`."""
    random.seed(5)
    exchange = ExchangeAgent(price=100, std=25, volume=1000, rf=5e-4)
    sim = Simulator(exchange=exchange, traders=[Random(exchange, CASH)],
                    events=[FundamentalPriceShock(it=10, price_change=30)])
    event = sim.events[0]
    rf = exchange.risk_free
    before = list(exchange.dividend_book)

    # Wrong iteration: no change
    event.call(9)
    assert list(exchange.dividend_book) == before, 'shock changed book on the wrong iteration'

    # Right iteration: every dividend shifts by price_change*rf
    event.call(10)
    after = list(exchange.dividend_book)
    expected = [d + 30 * rf for d in before]
    assert all(abs(a - e) < 1e-9 for a, e in zip(after, expected)), 'dividend shift incorrect'


def test_determinism_with_shocks():
    """The full augmented pipeline is deterministic with shocks present."""
    ev = lambda: [NewsShock(it=50, fundamental_shift=12.0),
                  FundamentalPriceShock(it=80, price_change=15)]
    a, _ = run_prices(7, ev())
    b, _ = run_prices(7, ev())
    assert a == b, 'pipeline with shocks is not deterministic for a fixed seed'


# --------------------------------------------------------------------------- runner

def _main():
    tests = [obj for name, obj in sorted(globals().items())
             if name.startswith('test_') and callable(obj)]
    failures = 0
    for t in tests:
        try:
            t()
            print(f'PASS  {t.__name__}')
        except AssertionError as e:
            failures += 1
            print(f'FAIL  {t.__name__}: {e}')
        except Exception as e:  # noqa
            failures += 1
            print(f'ERROR {t.__name__}: {type(e).__name__}: {e}')
    print(f'\n{len(tests) - failures}/{len(tests)} tests passed')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(_main())
