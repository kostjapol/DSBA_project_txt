# Financial Market Resilience — 1D ABM with an Information-Flow Mechanism

Team research project, HSE University, Faculty of Computer Science, BSc "Data Science and
Business Analytics". Authors: Polyakov Konstantin Vladimirovich (БПАД242),
Gladchenko Konstantin Sergeevich (БПАД245). Supervisor: Lukyanchenko Petr Pavlovich.

This repository extends a one-dimensional agent-based market simulator with an exogenous
information-flow (news) shock mechanism and tests three hypotheses (H1–H3). **Every figure,
table and number in the paper is regenerated from code in this repository — nothing is
hand-entered.**

## What was added to the baseline simulator
- `AgentBasedModel/events/events.py` — new `NewsShock(it, fundamental_shift)` event that shifts
  the *perceived* fundamental value of informed traders without touching the dividend process.
- `AgentBasedModel/agents/agents.py` — `news_bias` / `news_decay` state on traders; the
  fundamentalist values the asset as `dividend value + news_bias`. (Per-agent aggressiveness
  levers `gamma`, `volume_scale` were already present and are reused for H3.)
- `AgentBasedModel/simulator/simulator.py` — per-iteration news-bias decay (no-op when off) and
  capture of the perceived-fundamental path. The baseline is byte-identical when no shock fires.

## Requirements
Python 3.11+ (developed on 3.14). Install dependencies:
```
pip install -r requirements.txt
```

## Reproduce everything
```
python run_all.py        # 40 seeds × 500 iterations → results/ + figures/
python build_paper.py    # → report/Term_Paper_Exogenous_Shocks_ABM.docx
```
`run_all.py --quick` runs a fast smoke configuration. All randomness is seeded, so results are
deterministic. (On the authors' Windows machine use `py -3` instead of `python`.)

## Tests
```
python tests/test_shock_mechanism.py
```
Verifies that shocks fire at the correct iteration, that the baseline is unchanged when shocks
are disabled/zero, and that runs are reproducible given a seed.

## Repository layout
```
AgentBasedModel/      extended simulator package (agents, events, simulator, utils)
abm_experiments/      metrics.py (stylized-fact metrics) and scenarios.py (market + news stream)
run_all.py            single entry point: runs all H1–H3 experiments and renders all figures
build_paper.py        assembles the .docx paper from results/ (injects real numbers)
tests/                unit/smoke tests for the shock mechanism
results/              per-seed metrics, summaries, analysis.json, metrics_summary.csv (raw data)
figures/              all figures used in the paper (PNG, ≥150 DPI)
report/               Term_Paper_Exogenous_Shocks_ABM.docx (+ .pdf)
docs/codebase_map.md  internal map of the baseline simulator
requirements.txt      pinned dependencies
```

## Results (40 seeds)
- **H1 (news shocks): supported** — significant price jumps and a localised volatility increase;
  a news stream raises run-level volatility and kurtosis.
- **H2 (fundamental shocks): supported** — settled price response ≈ shock magnitude; recovery
  time and fundamentalist turnover scale with magnitude.
- **H3 (per-type aggressiveness): partially supported** — aggressive fundamentalists reduce
  mispricing and speed convergence; larger chartist/noise orders raise volatility (the effect of
  fundamentalist γ on volatility itself is only marginal).
- Baseline reproduces the stylized facts: excess kurtosis ≈ 2.0, heavy tails (Hill exponent
  approaching ≈ 3 as the tail is widened), and volatility clustering.
