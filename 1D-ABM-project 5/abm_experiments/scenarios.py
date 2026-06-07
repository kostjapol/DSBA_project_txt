"""
Market construction and news-process helpers for the shock experiments.

A "trader configuration" is a plain dict of the per-type aggressiveness levers (H3) and
population counts; ``make_traders`` turns it into a list of agents. ``poisson_news_stream``
builds a seed-deterministic stream of small NewsShock events (the H1 news-stream arm).
"""
from __future__ import annotations

import numpy as np

from AgentBasedModel import (
    Chartist, ExchangeAgent, Fundamentalist, MarketMaker, NewsShock, Random, Simulator,
    Universalist,
)

CASH = 10 ** 3

# Baseline population and aggressiveness levers. H3 experiments override the levers;
# all other experiments use these defaults so that arms differ only by their events.
BASE_CONFIG = {
    'n_random': 20,
    'n_fundamentalist': 20,
    'n_chartist': 20,
    'n_universalist': 10,
    'n_market_maker': 1,
    'fundamentalist_gamma': 5e-3,     # smaller => more aggressive fundamentalists
    'random_volume_scale': 1.0,       # noise-trader order-size multiplier
    'chartist_volume_scale': 1.0,     # chartist order-size multiplier
    'fundamentalist_news_decay': 1.0, # 1.0 = permanent news, <1.0 = transient news
}

# Exchange defaults (matched to the original demo configuration).
EXCHANGE_CONFIG = {'price': 100, 'std': 25, 'volume': 1000, 'rf': 5e-4}


def merged_config(overrides: dict | None = None) -> dict:
    config = dict(BASE_CONFIG)
    if overrides:
        config.update(overrides)
    return config


def build_exchange() -> ExchangeAgent:
    return ExchangeAgent(**EXCHANGE_CONFIG)


def make_traders(exchange: ExchangeAgent, config: dict) -> list:
    gamma = config['fundamentalist_gamma']
    rnd_vol = config['random_volume_scale']
    cha_vol = config['chartist_volume_scale']
    decay = config['fundamentalist_news_decay']
    return [
        *[Random(exchange, CASH, volume_scale=rnd_vol)
          for _ in range(config['n_random'])],
        *[Fundamentalist(exchange, CASH, gamma=gamma, news_decay=decay)
          for _ in range(config['n_fundamentalist'])],
        *[Chartist(exchange, CASH, volume_scale=cha_vol)
          for _ in range(config['n_chartist'])],
        *[Universalist(exchange, CASH, gamma=gamma, volume_scale=cha_vol, news_decay=decay)
          for _ in range(config['n_universalist'])],
        *[MarketMaker(exchange, CASH) for _ in range(config['n_market_maker'])],
    ]


def build_simulator(config: dict, events: list) -> Simulator:
    """Build a fresh simulator. The caller must seed ``random`` beforehand for
    reproducibility (the agents draw from the global ``random`` module)."""
    exchange = build_exchange()
    traders = make_traders(exchange, config)
    return Simulator(exchange=exchange, traders=traders, events=events)


def poisson_news_stream(n_iter: int, lam: float, sigma: float, seed: int,
                        start: int = 20, end: int | None = None) -> list:
    """Seed-deterministic stream of small NewsShock events.

    Arrivals follow a Poisson process approximated by per-iteration Bernoulli(lam)
    thinning over [start, end); each arrival carries a signed shift ~ Normal(0, sigma),
    so optimistic and pessimistic news are equally likely. Built with an independent
    numpy Generator so it does not perturb the global ``random`` stream that drives the
    market (preserving determinism of the simulation itself).

    :param lam: arrival intensity (expected fraction of iterations with a news event)
    :param sigma: standard deviation of the (signed) perceived-fundamental shift
    """
    if end is None:
        end = n_iter
    rng = np.random.default_rng(seed)
    events = []
    for it in range(start, end):
        if rng.random() < lam:
            shift = float(rng.normal(0.0, sigma))
            events.append(NewsShock(it=it, fundamental_shift=shift))
    return events


def fundamentalist_turnover(info) -> np.ndarray:
    """Per-iteration trading intensity of fundamentalist-type agents: the summed
    absolute change in assets across traders currently typed 'Fundamentalist'.
    Captures how hard fundamentalists trade in response to a fundamental shock (H2)."""
    assets = info.assets          # list[ {trader_id: assets} ] per iteration
    types = info.types            # list[ {trader_id: type_str} ] per iteration
    n = len(assets)
    out = np.zeros(n)
    for i in range(1, n):
        total = 0.0
        prev, cur, typ = assets[i - 1], assets[i], types[i]
        for tid, a in cur.items():
            if typ.get(tid) == 'Fundamentalist':
                total += abs(a - prev.get(tid, a))
        out[i] = total
    return out


def total_turnover(info) -> np.ndarray:
    """Per-iteration total trading intensity: summed absolute asset change over all traders."""
    assets = info.assets
    n = len(assets)
    out = np.zeros(n)
    for i in range(1, n):
        prev, cur = assets[i - 1], assets[i]
        out[i] = sum(abs(a - prev.get(tid, a)) for tid, a in cur.items())
    return out
