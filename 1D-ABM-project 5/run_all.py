"""
run_all.py -- single entry point that reproduces every experiment, table and figure
for the term paper "Financial Market Resilience: Enhancement of the 1D ABM Simulator by
Adding an Information-Flow Mechanism".

Usage
-----
    py -3 run_all.py                 # full run (40 seeds, 500 iterations)
    py -3 run_all.py --quick         # fast smoke run (4 seeds, 200 iterations, 3x3 grid)
    py -3 run_all.py --seeds 50 --iterations 600

Outputs (all regenerated from scratch, nothing fabricated):
    results/   per-seed metrics, seed-averaged time series, statistical tests, summaries
    figures/   all PNG figures at >= 150 DPI
    results/metrics_summary.csv   consolidated headline numbers per hypothesis

Determinism: the market is driven by Python's global ``random`` module; every run seeds
it explicitly. The Poisson news stream uses an independent numpy Generator seeded from the
same seed, so it never perturbs the market RNG.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import warnings
from pathlib import Path

# All-NaN slices (the leading rolling-volatility burn-in) are expected; silence the noise.
warnings.filterwarnings('ignore', category=RuntimeWarning, message='Mean of empty slice')
warnings.filterwarnings('ignore', category=RuntimeWarning, message='Degrees of freedom <= 0')
warnings.filterwarnings('ignore', category=RuntimeWarning,
                        message='All-NaN slice encountered')

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, default=40, help='number of random seeds per arm')
    p.add_argument('--iterations', type=int, default=500, help='iterations per simulation')
    p.add_argument('--shock-it', type=int, default=250, help='reference shock iteration')
    p.add_argument('--vol-window', type=int, default=20, help='rolling volatility window')
    p.add_argument('--event-window', type=int, default=25, help='event-study half-window')
    p.add_argument('--burn-in', type=int, default=50, help='iterations discarded for stylized facts')
    p.add_argument('--grid-seeds', type=int, default=30, help='seeds per H3 grid cell')
    p.add_argument('--results', default='results')
    p.add_argument('--figures', default='figures')
    p.add_argument('--quick', action='store_true', help='fast smoke configuration')
    p.add_argument('--no-plots', action='store_true')
    return p.parse_args()


ARGS = parse_args()
if ARGS.quick:
    ARGS.seeds = min(ARGS.seeds, 4)
    ARGS.grid_seeds = min(ARGS.grid_seeds, 4)
    ARGS.iterations = min(ARGS.iterations, 200)
    ARGS.shock_it = min(ARGS.shock_it, 100)

RESULTS = ROOT / ARGS.results
FIGURES = ROOT / ARGS.figures
RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

# Headless matplotlib with an isolated config dir (avoids font-cache issues on Windows).
os.environ.setdefault('MPLCONFIGDIR', str((RESULTS / '.matplotlib').resolve()))
(RESULTS / '.matplotlib').mkdir(parents=True, exist_ok=True)
import matplotlib  # noqa: E402

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from AgentBasedModel import (  # noqa: E402
    FundamentalPriceShock, InformationShock, MarketPriceShock, NewsShock,
)
from abm_experiments import metrics as M  # noqa: E402
from abm_experiments import scenarios as S  # noqa: E402

DPI = 180
plt.rcParams['figure.dpi'] = 110
RNG_SEED_BASE = 1000  # seeds used are RNG_SEED_BASE + i


# =============================================================================
# Simulation wrapper
# =============================================================================

def simulate(config, events, seed, n_iter):
    """Run one simulation; return a dict of the real series and the SimulatorInfo."""
    random.seed(seed)
    np.random.seed(seed)  # only matters for any numpy sampling; market uses ``random``
    sim = S.build_simulator(config, events)
    sim.simulate(n_iter, silent=True)
    info = sim.info
    prices = np.asarray(info.prices, dtype=float)
    fundamentals = np.asarray(info.fundamental_value(access=1), dtype=float)
    perceived = np.asarray(info.perceived_fundamental_value(access=1), dtype=float)
    returns = M.log_returns(prices)
    # Align rolling volatility to the price index (returns[i] = transition i->i+1),
    # so all series share length n_iter for seed-averaging and plotting.
    rolling_vol = np.concatenate([[np.nan], M.rolling_volatility(returns, ARGS.vol_window)])
    return {
        'prices': prices,
        'fundamentals': fundamentals,
        'perceived': perceived,
        'returns': returns,
        'rolling_vol': rolling_vol,
        'fund_turnover': S.fundamentalist_turnover(info),
        'sim': sim,
    }


def seed_list(n):
    return [RNG_SEED_BASE + i for i in range(n)]


# =============================================================================
# Scenario definitions
# =============================================================================

def make_scenarios():
    """All event-study / sweep arms. Each 'events' is a factory(seed)->[Event,...] so
    every run gets fresh, correctly-linked event objects (and seed-dependent streams)."""
    it = ARGS.shock_it
    n = ARGS.iterations
    early = max(ARGS.event_window + 20, n // 4)
    late = min(n - ARGS.event_window - 20, 3 * n // 4)
    base = S.merged_config()

    def static(spec_list):
        return lambda seed: [cls(**kw) for cls, kw in spec_list]

    scenarios = [
        # ---- H1: news shocks -------------------------------------------------
        dict(group='H1', name='baseline', label='Baseline (no news)',
             events=static([]), ref_it=it, config=base),
        dict(group='H1', name='news_positive', label='Positive news shock',
             events=static([(NewsShock, dict(it=it, fundamental_shift=15.0))]),
             ref_it=it, config=base),
        dict(group='H1', name='news_negative', label='Negative news shock',
             events=static([(NewsShock, dict(it=it, fundamental_shift=-15.0))]),
             ref_it=it, config=base),
        dict(group='H1', name='info_market', label='InformationShock + MarketPriceShock',
             events=static([(InformationShock, dict(it=it, access=20)),
                            (MarketPriceShock, dict(it=it, price_change=-10))]),
             ref_it=it, config=base),
        dict(group='H1', name='news_stream', label='Poisson news stream',
             events=lambda seed: S.poisson_news_stream(
                 n, lam=0.05, sigma=4.0, seed=seed, start=ARGS.burn_in, end=n),
             ref_it=None, config=base),

        # ---- H2: fundamental-value shocks (magnitude sweep at fixed it) ------
        dict(group='H2', name='fund_+10', label='Fundamental +10', magnitude=10,
             events=static([(FundamentalPriceShock, dict(it=it, price_change=10))]),
             ref_it=it, config=base),
        dict(group='H2', name='fund_+20', label='Fundamental +20', magnitude=20,
             events=static([(FundamentalPriceShock, dict(it=it, price_change=20))]),
             ref_it=it, config=base),
        dict(group='H2', name='fund_+30', label='Fundamental +30', magnitude=30,
             events=static([(FundamentalPriceShock, dict(it=it, price_change=30))]),
             ref_it=it, config=base),
        dict(group='H2', name='fund_-20', label='Fundamental -20', magnitude=-20,
             events=static([(FundamentalPriceShock, dict(it=it, price_change=-20))]),
             ref_it=it, config=base),
        # timing sweep at fixed magnitude +20
        dict(group='H2', name='fund_+20_early', label='Fundamental +20 (early)', magnitude=20,
             events=static([(FundamentalPriceShock, dict(it=early, price_change=20))]),
             ref_it=early, config=base),
        dict(group='H2', name='fund_+20_late', label='Fundamental +20 (late)', magnitude=20,
             events=static([(FundamentalPriceShock, dict(it=late, price_change=20))]),
             ref_it=late, config=base),
    ]
    return scenarios


# =============================================================================
# Run scenarios and collect metrics
# =============================================================================

def per_seed_metrics(group, name, label, data, ref_it, magnitude=np.nan):
    prices, returns = data['prices'], data['returns']
    fundamentals, perceived = data['fundamentals'], data['perceived']
    burn = ARGS.burn_in
    ret_burn = returns[burn:]

    jump = M.price_jump(prices, ref_it, window=ARGS.event_window) if ref_it else \
        dict(step_jump=np.nan, rel_step_jump=np.nan, level_jump=np.nan, log_jump=np.nan)
    # Settled price response measured a few windows after the shock, so large/slow
    # adjustments are captured (the immediate level_jump can saturate for big shocks).
    w = ARGS.event_window
    if ref_it and ref_it + 3 * w <= len(prices):
        net_response = float(np.mean(prices[ref_it + 2 * w:ref_it + 3 * w])
                             - np.mean(prices[max(0, ref_it - w):ref_it]))
    else:
        net_response = np.nan
    win = M.event_window_volatility(returns, ref_it, ARGS.event_window, ARGS.event_window) \
        if ref_it else dict(pre=np.nan, immediate=np.nan, later=np.nan)
    clustering = M.clustering_score(ret_burn, nlags=ARGS.vol_window)

    # mean reversion of the price-fundamental gap (H3 convergence proxy + general)
    gap = M.relative_gap(prices, fundamentals)[burn:]
    gap = gap[np.isfinite(gap)]
    rho = np.nan
    if gap.size > 5:
        g = gap - gap.mean()
        denom = np.dot(g[:-1], g[:-1])
        rho = float(np.dot(g[:-1], g[1:]) / denom) if denom > 0 else np.nan
    conv_speed = -np.log(rho) if (rho is not None and np.isfinite(rho) and 0 < rho < 1) else np.nan

    # H2 reversion to the *new* fundamental
    recov = M.recovery_time(prices, perceived, ref_it) if group == 'H2' else np.nan
    half_life, lam = (M.reversion_half_life(prices, perceived, ref_it)
                      if group == 'H2' else (np.nan, np.nan))

    # post-shock fundamentalist trading intensity (H2)
    turn = data['fund_turnover']
    if ref_it and ref_it < len(turn):
        w = ARGS.event_window
        pre_turn = float(np.mean(turn[max(1, ref_it - w):ref_it]))
        post_turn = float(np.mean(turn[ref_it:min(len(turn), ref_it + w)]))
    else:
        pre_turn = post_turn = np.nan

    return {
        'group': group, 'scenario': name, 'label': label, 'magnitude': magnitude,
        'realized_vol': M.realized_volatility(ret_burn),
        'excess_kurtosis': M.excess_kurtosis(ret_burn),
        'skewness': M.skewness(ret_burn),
        'mean_abs_return': float(np.mean(np.abs(ret_burn))) if ret_burn.size else np.nan,
        'mean_gap': float(np.mean(gap)) if gap.size else np.nan,
        'gap_acf1': rho,
        'convergence_speed': conv_speed,
        'abs_acf_mean': clustering['abs_acf_mean'],
        'sq_acf_mean': clustering['sq_acf_mean'],
        'raw_acf_mean': clustering['raw_acf_mean'],
        'abs_acf_lag1': clustering['abs_acf_lag1'],
        'raw_acf_lag1': clustering['raw_acf_lag1'],
        'step_jump': jump['step_jump'], 'level_jump': jump['level_jump'],
        'log_jump': jump['log_jump'], 'net_response': net_response,
        'pre_vol': win['pre'], 'post_vol': win['immediate'], 'later_vol': win['later'],
        'vol_ratio': (win['immediate'] / win['pre']) if (win['pre'] and np.isfinite(win['pre']) and win['pre'] > 0) else np.nan,
        'recovery_time': recov, 'reversion_half_life': half_life, 'reversion_lambda': lam,
        'pre_turnover': pre_turn, 'post_turnover': post_turn,
        'turnover_ratio': (post_turn / pre_turn) if (pre_turn and pre_turn > 0) else np.nan,
        'final_price': float(prices[-1]), 'mean_price': float(np.mean(prices)),
    }


def run_all_scenarios():
    scenarios = make_scenarios()
    seeds = seed_list(ARGS.seeds)
    rows = []                       # per-seed metric rows
    mean_series = {}                # name -> seed-averaged arrays for plotting
    pooled_returns = {}             # name -> pooled (burn-in trimmed) returns for stylized facts
    print(f'Running {len(scenarios)} scenarios x {len(seeds)} seeds '
          f'({ARGS.iterations} iters)...')
    for sc in scenarios:
        stack = {k: [] for k in ('prices', 'fundamentals', 'perceived', 'rolling_vol')}
        pooled = []
        for seed in seeds:
            data = simulate(sc['config'], sc['events'](seed), seed, ARGS.iterations)
            rows.append({'seed': seed, 'ref_it': sc['ref_it'],
                         **per_seed_metrics(sc['group'], sc['name'], sc['label'], data,
                                            sc['ref_it'], sc.get('magnitude', np.nan))})
            for k in stack:
                stack[k].append(data[k])
            pooled.append(data['returns'][ARGS.burn_in:])
        mean_series[sc['name']] = {
            'group': sc['group'], 'label': sc['label'], 'ref_it': sc['ref_it'],
            'price': np.mean(stack['prices'], axis=0),
            'price_sd': np.std(stack['prices'], axis=0, ddof=1),
            'fundamental': np.mean(stack['fundamentals'], axis=0),
            'perceived': np.mean(stack['perceived'], axis=0),
            'rolling_vol': np.nanmean(stack['rolling_vol'], axis=0),
            'rolling_vol_sd': np.nanstd(stack['rolling_vol'], axis=0, ddof=1),
        }
        pooled_returns[sc['name']] = np.concatenate(pooled)
        print(f'  done: {sc["group"]:3s} {sc["name"]}')
    return pd.DataFrame(rows), mean_series, pooled_returns


# =============================================================================
# H3 aggressiveness grid
# =============================================================================

def run_h3_grid():
    gammas = [2e-3, 3.5e-3, 5e-3, 8e-3, 1.2e-2]
    chart_scales = [0.5, 0.75, 1.0, 1.5, 2.0]
    if ARGS.quick:
        gammas = [2e-3, 5e-3, 1.2e-2]
        chart_scales = [0.5, 1.0, 2.0]
    seeds = seed_list(ARGS.grid_seeds)
    rows = []
    print(f'Running H3 grid {len(gammas)}x{len(chart_scales)} x {len(seeds)} seeds...')
    for g in gammas:
        for cs in chart_scales:
            cfg = S.merged_config({'fundamentalist_gamma': g, 'chartist_volume_scale': cs})
            for seed in seeds:
                data = simulate(cfg, [], seed, ARGS.iterations)
                m = per_seed_metrics('H3', f'g{g}_c{cs}', f'gamma={g}, chartist={cs}',
                                     data, None)
                m.update({'seed': seed, 'gamma': g, 'chartist_scale': cs})
                rows.append(m)
    # 1D random-noise sweep (separate lever)
    print('Running H3 random-noise sweep...')
    noise_rows = []
    for rv in ([0.5, 1.0, 2.0] if ARGS.quick else [0.25, 0.5, 1.0, 1.5, 2.0]):
        cfg = S.merged_config({'random_volume_scale': rv})
        for seed in seeds:
            data = simulate(cfg, [], seed, ARGS.iterations)
            m = per_seed_metrics('H3n', f'rv{rv}', f'random_scale={rv}', data, None)
            m.update({'seed': seed, 'random_scale': rv})
            noise_rows.append(m)
    return pd.DataFrame(rows), pd.DataFrame(noise_rows), gammas, chart_scales


# =============================================================================
# Robustness checks (Phase 3)
# =============================================================================

def run_robustness(pooled_returns):
    out = {}
    # (a) Hill tail-fraction sensitivity on the pooled baseline returns
    base_ret = pooled_returns['baseline']
    fracs = [0.02, 0.05, 0.08, 0.10, 0.15]
    out['hill_sensitivity'] = {
        str(f): M.hill_estimator(base_ret, f) for f in fracs
    }
    # (b) structural variation: chartist-heavy population, repeat H1 news vs baseline
    seeds = seed_list(min(ARGS.seeds, 20))
    it = ARGS.shock_it
    alt_cfg = S.merged_config({'n_chartist': 35, 'n_fundamentalist': 12})
    rows = []
    for label, evfac in [('alt_baseline', lambda s: []),
                         ('alt_news', lambda s: [NewsShock(it=it, fundamental_shift=15.0)])]:
        for seed in seeds:
            data = simulate(alt_cfg, evfac(seed), seed, ARGS.iterations)
            m = per_seed_metrics('ROB', label, label, data, it)
            m['seed'] = seed
            rows.append(m)
    out['structural'] = pd.DataFrame(rows)
    # (c) transient-news variant (news_decay = 0.9) vs permanent, H1 single shock
    rows2 = []
    for label, decay in [('permanent', 1.0), ('transient', 0.9)]:
        cfg = S.merged_config({'fundamentalist_news_decay': decay})
        for seed in seeds:
            data = simulate(cfg, [NewsShock(it=it, fundamental_shift=15.0)], seed, ARGS.iterations)
            m = per_seed_metrics('ROB2', label, label, data, it)
            m['seed'] = seed
            m['news_decay'] = decay
            rows2.append(m)
    out['persistence'] = pd.DataFrame(rows2)
    return out


# =============================================================================
# Statistical tests
# =============================================================================

def _paired(treat, base):
    """Paired comparison (same seeds). Returns dict with means, diff, Wilcoxon p."""
    treat = np.asarray(treat, float)
    base = np.asarray(base, float)
    mask = np.isfinite(treat) & np.isfinite(base)
    t, b = treat[mask], base[mask]
    res = {'n': int(mask.sum()), 'treat_mean': float(np.mean(t)) if t.size else np.nan,
           'base_mean': float(np.mean(b)) if b.size else np.nan,
           'mean_diff': float(np.mean(t - b)) if t.size else np.nan}
    if t.size >= 6 and np.any(t - b != 0):
        try:
            res['wilcoxon_p'] = float(stats.wilcoxon(t, b).pvalue)
        except ValueError:
            res['wilcoxon_p'] = np.nan
        res['ttest_rel_p'] = float(stats.ttest_rel(t, b).pvalue)
    else:
        res['wilcoxon_p'] = res['ttest_rel_p'] = np.nan
    return res


def compute_tests(metrics, h3, noise):
    tests = {}
    m = metrics.set_index(['scenario', 'seed'])

    def col(scenario, c):
        return metrics[metrics.scenario == scenario].sort_values('seed')[c].to_numpy()

    # H1: positive news -- price jump and post-shock volatility vs baseline (paired)
    tests['H1_pos_level_jump_vs_base'] = _paired(col('news_positive', 'level_jump'),
                                                 col('baseline', 'level_jump'))
    tests['H1_pos_postvol_vs_base'] = _paired(col('news_positive', 'post_vol'),
                                              col('baseline', 'post_vol'))
    tests['H1_pos_postvol_vs_prevol'] = _paired(col('news_positive', 'post_vol'),
                                                col('news_positive', 'pre_vol'))
    tests['H1_neg_level_jump_vs_base'] = _paired(col('news_negative', 'level_jump'),
                                                 col('baseline', 'level_jump'))
    # H1 news stream: realized volatility and kurtosis vs baseline (paired by seed)
    tests['H1_stream_realized_vol_vs_base'] = _paired(col('news_stream', 'realized_vol'),
                                                      col('baseline', 'realized_vol'))
    tests['H1_stream_kurtosis_vs_base'] = _paired(col('news_stream', 'excess_kurtosis'),
                                                  col('baseline', 'excess_kurtosis'))

    # H2: dependence of jump and reversion on magnitude (positive shocks only)
    h2 = metrics[(metrics.group == 'H2') & (metrics.magnitude > 0) &
                 metrics.scenario.isin(['fund_+10', 'fund_+20', 'fund_+30'])]
    if not h2.empty:
        x = h2['magnitude'].to_numpy(float)
        for yc in ['level_jump', 'net_response', 'post_vol', 'recovery_time', 'post_turnover']:
            y = h2[yc].to_numpy(float)
            mask = np.isfinite(x) & np.isfinite(y)
            if mask.sum() > 3 and np.unique(x[mask]).size > 1:
                lr = stats.linregress(x[mask], y[mask])
                tests[f'H2_{yc}_vs_magnitude'] = {
                    'slope': float(lr.slope), 'r': float(lr.rvalue),
                    'p': float(lr.pvalue), 'n': int(mask.sum())}
    # H2 turnover: post vs pre at +20 (paired)
    tests['H2_turnover_post_vs_pre_+20'] = _paired(col('fund_+20', 'post_turnover'),
                                                   col('fund_+20', 'pre_turnover'))

    # H3: effect of gamma (aggressiveness) and chartist scale on volatility & convergence
    if not h3.empty:
        for xc in ['gamma', 'chartist_scale']:
            for yc in ['realized_vol', 'convergence_speed', 'mean_gap']:
                g = h3.groupby(xc)[yc].mean()
                x = g.index.to_numpy(float)
                y = g.to_numpy(float)
                mask = np.isfinite(x) & np.isfinite(y)
                if mask.sum() > 2 and np.unique(x[mask]).size > 1:
                    lr = stats.linregress(x[mask], y[mask])
                    tests[f'H3_{yc}_vs_{xc}'] = {
                        'slope': float(lr.slope), 'r': float(lr.rvalue),
                        'p': float(lr.pvalue), 'n': int(mask.sum())}
    return tests


# =============================================================================
# Figures
# =============================================================================

def fig_h1_price_paths(ms):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    it = ms['baseline']['ref_it']
    for name, color in [('baseline', '#444444'), ('news_positive', '#1f77b4'),
                        ('news_negative', '#d62728')]:
        s = ms[name]
        x = np.arange(s['price'].size)
        ax.plot(x, s['price'], label=s['label'], color=color, lw=1.8)
        ax.fill_between(x, s['price'] - s['price_sd'], s['price'] + s['price_sd'],
                        color=color, alpha=0.12)
    ax.axvline(it, color='black', ls='--', lw=1, alpha=.7)
    ax.text(it, ax.get_ylim()[1], '  news shock', va='top', fontsize=9)
    ax.set_xlabel('Iteration'); ax.set_ylabel('Price (seed mean $\\pm$ 1 s.d.)')
    ax.set_title('H1: representative price paths -- baseline vs single news shock')
    ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES / 'h1_price_paths.png', dpi=DPI); plt.close(fig)


def fig_h1_event_study(ms):
    it = ms['baseline']['ref_it']
    w = 4 * ARGS.event_window
    lo, hi = max(0, it - w), min(ms['baseline']['rolling_vol'].size, it + w)
    x = np.arange(lo, hi)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for name, color in [('baseline', '#444444'), ('news_positive', '#1f77b4'),
                        ('news_negative', '#d62728')]:
        s = ms[name]
        y = s['rolling_vol'][lo:hi]
        sd = s['rolling_vol_sd'][lo:hi]
        ci = 1.96 * sd / np.sqrt(ARGS.seeds)
        ax.plot(x, y, label=s['label'], color=color, lw=1.8)
        ax.fill_between(x, y - ci, y + ci, color=color, alpha=0.15)
    ax.axvline(it, color='black', ls='--', lw=1, alpha=.7)
    ax.set_xlabel('Iteration'); ax.set_ylabel(f'Rolling volatility (window {ARGS.vol_window})')
    ax.set_title('H1: event-study rolling volatility around the news shock (mean $\\pm$ 95% CI)')
    ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES / 'h1_volatility_event_study.png', dpi=DPI); plt.close(fig)


def fig_h1_news_stream(ms, pooled):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    s = ms['news_stream']
    x = np.arange(s['price'].size)
    axes[0].plot(x, ms['baseline']['price'], label='Baseline', color='#444', lw=1.5)
    axes[0].plot(x, s['price'], label='News stream', color='#2ca02c', lw=1.5)
    axes[0].plot(x, s['perceived'], label='Perceived fundamental (stream)',
                 color='#ff7f0e', ls='--', lw=1.1)
    axes[0].set_xlabel('Iteration'); axes[0].set_ylabel('Price')
    axes[0].set_title('Price path under a Poisson news stream'); axes[0].legend()

    for name, color in [('baseline', '#444'), ('news_stream', '#2ca02c')]:
        r = pooled[name]
        axes[1].hist(r, bins=80, density=True, histtype='step', color=color,
                     label=ms[name]['label'], lw=1.6)
    axes[1].set_yscale('log')
    axes[1].set_xlabel('Log return'); axes[1].set_ylabel('Density (log scale)')
    axes[1].set_title('Return distribution: baseline vs news stream'); axes[1].legend()
    fig.tight_layout(); fig.savefig(FIGURES / 'h1_news_stream.png', dpi=DPI); plt.close(fig)


def fig_returns_distribution(pooled, metrics):
    r = pooled['baseline']
    r = r[np.isfinite(r)]
    sd = np.std(r, ddof=1)
    kurt = M.excess_kurtosis(r)
    alpha, k, se = M.hill_estimator(r, 0.05)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    # (1) histogram vs Gaussian, log y
    axes[0].hist(r, bins=100, density=True, color='#1f77b4', alpha=.6, label='Simulated returns')
    xs = np.linspace(r.min(), r.max(), 400)
    axes[0].plot(xs, stats.norm.pdf(xs, 0, sd), 'k--', lw=1.6, label='Gaussian (same $\\sigma$)')
    axes[0].set_yscale('log'); axes[0].set_xlabel('Log return')
    axes[0].set_ylabel('Density (log scale)')
    axes[0].set_title('Return distribution vs Gaussian')
    axes[0].legend()
    axes[0].text(0.03, 0.06,
                 f'excess kurtosis = {kurt:.2f}\nHill $\\alpha$ = {alpha:.2f} $\\pm$ {1.96*se:.2f}',
                 transform=axes[0].transAxes, fontsize=10,
                 bbox=dict(boxstyle='round', fc='white', alpha=.8))
    # (2) CCDF of |returns| vs Gaussian, log-log
    a = np.sort(np.abs(r))[::-1]
    ccdf = np.arange(1, a.size + 1) / a.size
    axes[1].loglog(a, ccdf, '.', ms=2, color='#1f77b4', label='|simulated|')
    g = np.abs(np.random.default_rng(0).normal(0, sd, a.size))
    g = np.sort(g)[::-1]
    axes[1].loglog(g, ccdf, 'k--', lw=1.4, label='|Gaussian|')
    axes[1].set_xlabel('|log return|'); axes[1].set_ylabel('CCDF $P(|r|>x)$')
    axes[1].set_title('Tail of |returns| (log-log) -- fat tails vs Gaussian')
    axes[1].legend()
    fig.tight_layout(); fig.savefig(FIGURES / 'returns_distribution.png', dpi=DPI); plt.close(fig)
    return {'excess_kurtosis': kurt, 'hill_alpha': alpha, 'hill_k': k, 'hill_se': se,
            'sigma': float(sd), 'n_returns': int(r.size)}


def fig_acf(pooled):
    r = pooled['baseline']
    r = r[np.isfinite(r)]
    nlags = 40
    abs_acf = M.autocorrelation(np.abs(r), nlags)
    sq_acf = M.autocorrelation(r ** 2, nlags)
    raw_acf = M.autocorrelation(r, nlags)
    band = M.acf_confidence_band(r.size)
    lags = np.arange(1, nlags + 1)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.bar(lags - 0.25, abs_acf, width=0.25, label='ACF |returns|', color='#1f77b4')
    ax.bar(lags, sq_acf, width=0.25, label='ACF squared returns', color='#ff7f0e')
    ax.bar(lags + 0.25, raw_acf, width=0.25, label='ACF raw returns (control)', color='#999999')
    ax.axhline(band, color='red', ls=':', lw=1, label='95% white-noise band')
    ax.axhline(-band, color='red', ls=':', lw=1)
    ax.axhline(0, color='black', lw=0.6)
    ax.set_xlabel('Lag'); ax.set_ylabel('Autocorrelation')
    ax.set_title('Volatility clustering: ACF of |returns| & squared returns vs raw returns')
    ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES / 'acf_volatility_clustering.png', dpi=DPI); plt.close(fig)


def fig_h2_price_fundamental(ms):
    names = ['fund_+10', 'fund_+20', 'fund_+30', 'fund_-20']
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, name in zip(axes.ravel(), names):
        s = ms[name]; it = s['ref_it']; x = np.arange(s['price'].size)
        ax.plot(x, s['price'], label='Market price', color='#1f77b4', lw=1.6)
        ax.plot(x, s['fundamental'], label='Fundamental value', color='#d62728',
                ls='--', lw=1.3)
        ax.axvline(it, color='black', ls=':', lw=1, alpha=.6)
        ax.set_title(s['label']); ax.set_ylabel('Price'); ax.legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel('Iteration')
    fig.suptitle('H2: market price vs fundamental value around a fundamental shock', y=1.0)
    fig.tight_layout(); fig.savefig(FIGURES / 'h2_price_vs_fundamental.png', dpi=DPI)
    plt.close(fig)


def fig_h2_response(metrics):
    h2 = metrics[(metrics.group == 'H2') &
                 metrics.scenario.isin(['fund_+10', 'fund_+20', 'fund_+30'])]
    agg = h2.groupby('magnitude').agg(
        level_jump=('level_jump', 'mean'),
        post_vol=('post_vol', 'mean'),
        recovery=('recovery_time', 'mean'),
        turnover=('post_turnover', 'mean')).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    axes[0].plot(agg.magnitude, agg.level_jump, 'o-', color='#1f77b4')
    axes[0].set_title('Price jump vs shock magnitude'); axes[0].set_xlabel('Shock magnitude')
    axes[0].set_ylabel('Level jump (price units)')
    axes[1].plot(agg.magnitude, agg.recovery, 's-', color='#d62728')
    axes[1].set_title('Reversion time vs magnitude'); axes[1].set_xlabel('Shock magnitude')
    axes[1].set_ylabel('Recovery time (iterations)')
    axes[2].plot(agg.magnitude, agg.turnover, '^-', color='#2ca02c')
    axes[2].set_title('Post-shock fundamentalist turnover'); axes[2].set_xlabel('Shock magnitude')
    axes[2].set_ylabel('Mean |$\\Delta$assets|')
    fig.tight_layout(); fig.savefig(FIGURES / 'h2_response_by_magnitude.png', dpi=DPI)
    plt.close(fig)


def fig_h3_heatmaps(h3, gammas, chart_scales):
    piv_vol = h3.groupby(['gamma', 'chartist_scale'])['realized_vol'].mean().unstack()
    piv_conv = h3.groupby(['gamma', 'chartist_scale'])['convergence_speed'].mean().unstack()
    piv_gap = h3.groupby(['gamma', 'chartist_scale'])['mean_gap'].mean().unstack()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, piv, title, cmap in [
        (axes[0], piv_vol, 'Return volatility', 'viridis'),
        (axes[1], piv_conv, 'Convergence speed (-ln $\\rho_1$)', 'magma'),
        (axes[2], piv_gap, 'Mean gap to fundamental', 'cividis')]:
        im = ax.imshow(piv.values, origin='lower', aspect='auto', cmap=cmap)
        ax.grid(False)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f'{c:g}' for c in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f'{g:g}' for g in piv.index])
        ax.set_xlabel('Chartist volume scale'); ax.set_ylabel('Fundamentalist $\\gamma$')
        ax.set_title(title)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f'{v:.3f}', ha='center', va='center', fontsize=7,
                            color='white')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle('H3: aggressiveness grid -- fundamentalist $\\gamma$ (smaller = more aggressive) '
                 'x chartist volume scale', y=1.02)
    fig.tight_layout(); fig.savefig(FIGURES / 'h3_heatmaps.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def fig_h3_noise(noise):
    agg = noise.groupby('random_scale').agg(
        vol_mean=('realized_vol', 'mean'), vol_sd=('realized_vol', 'std'),
        gap_mean=('mean_gap', 'mean')).reset_index()
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.errorbar(agg.random_scale, agg.vol_mean, yerr=agg.vol_sd, fmt='o-',
                 color='#1f77b4', label='Return volatility', capsize=3)
    ax1.set_xlabel('Random-trader volume scale'); ax1.set_ylabel('Return volatility',
                                                                 color='#1f77b4')
    ax2 = ax1.twinx()
    ax2.plot(agg.random_scale, agg.gap_mean, 's--', color='#d62728',
             label='Mean gap to fundamental')
    ax2.set_ylabel('Mean gap to fundamental', color='#d62728')
    ax1.set_title('H3: effect of noise-trader order size on volatility and mispricing')
    fig.tight_layout(); fig.savefig(FIGURES / 'h3_noise_sweep.png', dpi=DPI); plt.close(fig)


def fig_hill_sensitivity(rob):
    hs = rob['hill_sensitivity']
    fracs = sorted(float(f) for f in hs)
    alphas = [hs[str(f)][0] for f in fracs]
    ses = [hs[str(f)][2] for f in fracs]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar([f * 100 for f in fracs], alphas, yerr=[1.96 * s for s in ses],
                fmt='o-', capsize=3, color='#1f77b4')
    ax.axhline(3.0, color='#d62728', ls='--', label='Empirical benchmark $\\alpha \\approx 3$')
    ax.set_xlabel('Tail fraction used (%)'); ax.set_ylabel('Hill tail exponent $\\alpha$')
    ax.set_title('Robustness: Hill estimate vs tail fraction (baseline returns)')
    ax.legend(); fig.tight_layout()
    fig.savefig(FIGURES / 'hill_sensitivity.png', dpi=DPI); plt.close(fig)


# =============================================================================
# Summaries / verdicts
# =============================================================================

def summarize(metrics):
    num = [c for c in metrics.columns
           if pd.api.types.is_numeric_dtype(metrics[c]) and c not in ('seed', 'ref_it')]
    g = metrics.groupby(['group', 'scenario', 'label'])[num]
    summary = g.agg(['mean', 'std', 'count'])
    summary.columns = ['_'.join(c) for c in summary.columns]
    return summary.reset_index()


def headline_table(metrics, stylized, tests):
    """Consolidated headline numbers per hypothesis -> results/metrics_summary.csv."""
    rows = []

    def add(hyp, metric, value, detail=''):
        rows.append({'hypothesis': hyp, 'metric': metric, 'value': value, 'detail': detail})

    def msel(scenario, col):
        v = metrics[metrics.scenario == scenario][col].to_numpy(float)
        return M.mean_ci(v)

    # H1
    m, ci, se, n = msel('news_positive', 'level_jump')
    add('H1', 'positive news price jump (price units)', round(m, 3), f'95% CI +/-{ci:.3f}, n={n}')
    m, ci, _, n = msel('news_positive', 'vol_ratio')
    add('H1', 'post/pre volatility ratio (positive news)', round(m, 3), f'95% CI +/-{ci:.3f}')
    t = tests.get('H1_pos_postvol_vs_base', {})
    add('H1', 'post-shock vol vs baseline (Wilcoxon p)', round(t.get('wilcoxon_p', np.nan), 5),
        f"treat={t.get('treat_mean'):.4f} base={t.get('base_mean'):.4f}")
    t = tests.get('H1_stream_realized_vol_vs_base', {})
    add('H1', 'news-stream realized vol vs baseline (Wilcoxon p)',
        round(t.get('wilcoxon_p', np.nan), 5),
        f"stream={t.get('treat_mean'):.4f} base={t.get('base_mean'):.4f}")
    t = tests.get('H1_stream_kurtosis_vs_base', {})
    add('H1', 'news-stream excess kurtosis vs baseline (Wilcoxon p)',
        round(t.get('wilcoxon_p', np.nan), 5),
        f"stream={t.get('treat_mean'):.3f} base={t.get('base_mean'):.3f}")

    # Stylized facts (baseline)
    add('Stylized', 'excess kurtosis (baseline returns)', round(stylized['excess_kurtosis'], 3),
        f"n={stylized['n_returns']}")
    add('Stylized', 'Hill tail exponent alpha (5% tail)', round(stylized['hill_alpha'], 3),
        f"+/-{1.96*stylized['hill_se']:.3f}; benchmark ~3")

    # H2
    for sc, mag in [('fund_+10', 10), ('fund_+20', 20), ('fund_+30', 30)]:
        m, ci, _, _ = msel(sc, 'level_jump')
        add('H2', f'price jump at magnitude {mag}', round(m, 3), f'95% CI +/-{ci:.3f}')
    for sc, mag in [('fund_+10', 10), ('fund_+20', 20), ('fund_+30', 30)]:
        m, ci, _, _ = msel(sc, 'recovery_time')
        add('H2', f'recovery time at magnitude {mag}', round(m, 2), f'95% CI +/-{ci:.2f}')
    t = tests.get('H2_level_jump_vs_magnitude', {})
    add('H2', 'immediate jump-vs-magnitude slope', round(t.get('slope', np.nan), 4),
        f"r={t.get('r', np.nan):.3f}, p={t.get('p', np.nan):.4f}")
    t = tests.get('H2_net_response_vs_magnitude', {})
    add('H2', 'settled response-vs-magnitude slope', round(t.get('slope', np.nan), 4),
        f"r={t.get('r', np.nan):.3f}, p={t.get('p', np.nan):.4f}")
    t = tests.get('H2_recovery_time_vs_magnitude', {})
    add('H2', 'recovery-time-vs-magnitude slope', round(t.get('slope', np.nan), 4),
        f"r={t.get('r', np.nan):.3f}, p={t.get('p', np.nan):.4f}")
    t = tests.get('H2_turnover_post_vs_pre_+20', {})
    add('H2', 'turnover post/pre (Wilcoxon p, +20)', round(t.get('wilcoxon_p', np.nan), 5),
        f"post={t.get('treat_mean'):.3f} pre={t.get('base_mean'):.3f}")

    # H3
    for k in ['H3_realized_vol_vs_gamma', 'H3_convergence_speed_vs_gamma',
              'H3_realized_vol_vs_chartist_scale', 'H3_mean_gap_vs_gamma']:
        t = tests.get(k, {})
        if t:
            add('H3', k.replace('H3_', ''), round(t.get('slope', np.nan), 4),
                f"r={t.get('r', np.nan):.3f}, p={t.get('p', np.nan):.4f}")

    return pd.DataFrame(rows)


def correct_multiple_tests(tests):
    """Benjamini-Hochberg (FDR) and Holm (familywise) correction across the headline
    test family, so the paper's significance claims are robust to multiple comparisons."""
    from statsmodels.stats.multitest import multipletests
    fam = []
    for name, v in tests.items():
        if not isinstance(v, dict):
            continue
        p = v.get('wilcoxon_p', v.get('p'))
        if p is not None and np.isfinite(p):
            fam.append((name, float(p)))
    if not fam:
        return {}
    names, ps = zip(*fam)
    holm = multipletests(ps, alpha=0.05, method='holm')[1]
    bh = multipletests(ps, alpha=0.05, method='fdr_bh')[1]
    per = {n: {'raw': float(p), 'holm': float(h), 'bh': float(b),
               'survives': bool(h < 0.05 and b < 0.05)}
           for n, p, h, b in zip(names, ps, holm, bh)}
    return {'n_tests': len(fam),
            'n_survive': int(sum(x['survives'] for x in per.values())),
            'per_test': per}


def bootstrap_ci(values, n_boot=10000, seed=0, conf=0.95):
    """Percentile bootstrap CI of the mean (distribution-free)."""
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    if a.size < 2:
        return (float(a.mean()) if a.size else np.nan), np.nan, np.nan
    rng = np.random.default_rng(seed)
    bm = rng.choice(a, size=(n_boot, a.size), replace=True).mean(axis=1)
    lo, hi = (1 - conf) / 2 * 100, (1 + conf) / 2 * 100
    return float(a.mean()), float(np.percentile(bm, lo)), float(np.percentile(bm, hi))


def hc3_slope(x, y):
    """OLS slope with HC3 heteroskedasticity-consistent robust standard errors."""
    import statsmodels.api as sm
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.unique(x[ok]).size < 2:
        return {}
    r = sm.OLS(y[ok], sm.add_constant(x[ok])).fit(cov_type='HC3')
    return {'slope': float(r.params[1]), 'hc3_se': float(r.bse[1]), 'hc3_p': float(r.pvalues[1])}


def robustness_inference(metrics, h3):
    """Distribution-free robustness: bootstrap CIs for headline metrics and HC3-robust
    dose-response regressions on the full per-seed data."""
    def col(scn, c):
        return metrics[metrics.scenario == scn][c].to_numpy(float)
    boot = {}
    for key, scn, c in [('h1_pos_jump', 'news_positive', 'level_jump'),
                        ('h1_vol_ratio', 'news_positive', 'vol_ratio'),
                        ('h2_recovery_+10', 'fund_+10', 'recovery_time'),
                        ('h2_recovery_+20', 'fund_+20', 'recovery_time'),
                        ('h2_recovery_+30', 'fund_+30', 'recovery_time')]:
        m, lo, hi = bootstrap_ci(col(scn, c))
        boot[key] = {'mean': m, 'ci_lo': lo, 'ci_hi': hi}
    h2 = metrics[(metrics.group == 'H2') &
                 metrics.scenario.isin(['fund_+10', 'fund_+20', 'fund_+30'])]
    hc3 = {}
    for key, df, x, y in [('h2_jump_vs_mag', h2, 'magnitude', 'level_jump'),
                         ('h2_settled_vs_mag', h2, 'magnitude', 'net_response'),
                         ('h2_recovery_vs_mag', h2, 'magnitude', 'recovery_time'),
                         ('h3_vol_vs_gamma', h3, 'gamma', 'realized_vol'),
                         ('h3_gap_vs_gamma', h3, 'gamma', 'mean_gap'),
                         ('h3_vol_vs_chartist', h3, 'chartist_scale', 'realized_vol')]:
        hc3[key] = hc3_slope(df[x], df[y])
    return {'bootstrap': boot, 'hc3': hc3}


def verdicts(tests, stylized):
    def sig(p):
        return (p is not None) and np.isfinite(p) and p < 0.05
    v = {}
    h1_jump = tests.get('H1_pos_level_jump_vs_base', {})
    h1_vol = tests.get('H1_pos_postvol_vs_base', {})
    h1_stream = tests.get('H1_stream_realized_vol_vs_base', {})
    jump_ok = sig(h1_jump.get('wilcoxon_p')) and abs(h1_jump.get('mean_diff', 0)) > 1
    vol_ok = sig(h1_vol.get('wilcoxon_p')) and h1_vol.get('mean_diff', 0) > 0
    stream_ok = sig(h1_stream.get('wilcoxon_p')) and h1_stream.get('mean_diff', 0) > 0
    v['H1'] = ('supported' if (jump_ok and (vol_ok or stream_ok)) else
               'partially supported' if (jump_ok or vol_ok or stream_ok) else 'not supported')
    h2_net = tests.get('H2_net_response_vs_magnitude', {})
    h2_jump = tests.get('H2_level_jump_vs_magnitude', {})
    h2_turn = tests.get('H2_turnover_post_vs_pre_+20', {})
    jump_scale = ((sig(h2_net.get('p')) and h2_net.get('slope', 0) > 0) or
                  (sig(h2_jump.get('p')) and h2_jump.get('slope', 0) > 0))
    turn_up = sig(h2_turn.get('wilcoxon_p')) and h2_turn.get('mean_diff', 0) > 0
    v['H2'] = ('supported' if (jump_scale and turn_up) else
               'partially supported' if (jump_scale or turn_up) else 'not supported')
    h3_vol = tests.get('H3_realized_vol_vs_gamma', {})
    h3_conv = tests.get('H3_convergence_speed_vs_gamma', {})
    vol_eff = sig(h3_vol.get('p'))
    conv_eff = sig(h3_conv.get('p'))
    v['H3'] = ('supported' if (vol_eff and conv_eff) else
               'partially supported' if (vol_eff or conv_eff) else 'not supported')
    v['stylized_facts'] = ('supported' if (stylized['excess_kurtosis'] > 0.5) else 'weak')
    return v


# =============================================================================
# Main
# =============================================================================

def main():
    metrics, mean_series, pooled = run_all_scenarios()
    h3, noise, gammas, chart_scales = run_h3_grid()
    rob = run_robustness(pooled)

    tests = compute_tests(metrics, h3, noise)
    multiple_testing = correct_multiple_tests(tests)
    robust_inference = robustness_inference(metrics, h3)

    # ---- figures ----
    stylized = {}
    if not ARGS.no_plots:
        print('Rendering figures...')
        plt.style.use('seaborn-v0_8-whitegrid')
        fig_h1_price_paths(mean_series)
        fig_h1_event_study(mean_series)
        fig_h1_news_stream(mean_series, pooled)
        stylized = fig_returns_distribution(pooled, metrics)
        fig_acf(pooled)
        fig_h2_price_fundamental(mean_series)
        fig_h2_response(metrics)
        fig_h3_heatmaps(h3, gammas, chart_scales)
        fig_h3_noise(noise)
        fig_hill_sensitivity(rob)
    else:
        r = pooled['baseline']; r = r[np.isfinite(r)]
        a, k, se = M.hill_estimator(r, 0.05)
        stylized = {'excess_kurtosis': M.excess_kurtosis(r), 'hill_alpha': a, 'hill_k': k,
                    'hill_se': se, 'sigma': float(np.std(r, ddof=1)), 'n_returns': int(r.size)}

    # ---- persist tables ----
    metrics.to_csv(RESULTS / 'per_seed_metrics.csv', index=False)
    summarize(metrics).to_csv(RESULTS / 'summary_metrics.csv', index=False)
    h3.to_csv(RESULTS / 'h3_grid.csv', index=False)
    noise.to_csv(RESULTS / 'h3_noise_sweep.csv', index=False)
    rob['structural'].to_csv(RESULTS / 'robustness_structural.csv', index=False)
    rob['persistence'].to_csv(RESULTS / 'robustness_persistence.csv', index=False)

    # seed-averaged time series (long form) for reproducible plotting
    ts_rows = []
    for name, s in mean_series.items():
        for i in range(s['price'].size):
            ts_rows.append({'scenario': name, 'group': s['group'], 'label': s['label'],
                            'iteration': i, 'price': s['price'][i],
                            'fundamental': s['fundamental'][i], 'perceived': s['perceived'][i],
                            'rolling_vol': s['rolling_vol'][i]})
    pd.DataFrame(ts_rows).to_csv(RESULTS / 'mean_timeseries.csv', index=False)

    headline = headline_table(metrics, stylized, tests)
    headline.to_csv(RESULTS / 'metrics_summary.csv', index=False)

    v = verdicts(tests, stylized)
    payload = {'config': vars(ARGS), 'tests': tests, 'stylized_facts': stylized,
               'verdicts': v, 'multiple_testing': multiple_testing,
               'robust_inference': robust_inference,
               'hill_sensitivity': {f: list(val) for f, val in rob['hill_sensitivity'].items()},
               'gammas': gammas, 'chartist_scales': chart_scales}
    with open(RESULTS / 'analysis.json', 'w') as f:
        json.dump(payload, f, indent=2, default=float)

    # ---- console summary ----
    print('\n' + '=' * 70)
    print('HYPOTHESIS VERDICTS')
    print('=' * 70)
    for h in ['H1', 'H2', 'H3', 'stylized_facts']:
        print(f'  {h:16s}: {v[h]}')
    print('\nHeadline numbers (results/metrics_summary.csv):')
    for _, row in headline.iterrows():
        print(f"  [{row['hypothesis']:9s}] {row['metric']:48s} = {row['value']}  {row['detail']}")
    print(f'\nResults -> {RESULTS}')
    print(f'Figures -> {FIGURES}')


if __name__ == '__main__':
    main()
