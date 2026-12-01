# Phase 2 pressure and payoff experiments

The economic-pressure and payoff-choice experiments of the paper: the two experiments, the final cleaned
datasets, every script needed to reproduce them, and a Jupyter notebook that regenerates all the
figures. **All data here was collected with provider reasoning disabled and deduplicated** (see the
data-integrity note below). Temperature 0.7 throughout.

## What's in here

```
pressure_payoff/
├── README.md
├── data/                         <- final compiled datasets (start here)
│   ├── pressure_all.csv          <- 27,600 rows: E1-E4 combined
│   └── moral_all.csv             <- 12,150 rows: payoff choices, 3 models
├── analysis/
│   ├── analysis.ipynb            <- loads data/, regenerates every plot
│   ├── run_analysis.py           <- runs the notebook's code cells
│   ├── summary_table.csv         <- headline numbers per model
│   └── plots/                    <- A1-A7 pressure, B1-B9 payoff, cross-model summary
├── results/                      <- per-run results.csv + meta.json
│   ├── pressure/{E1_escalate_none, E2_escalate_beergame, E3_independent, E4_repeat}/
│   └── moral/{moral_gpt-4.1-mini, moral_gemini-3-flash, moral_haiku-4.5}/
└── scripts/                      <- runners for new data
    ├── pressure_threshold_runner.py   moral_tradeoff_runner.py   run_matrix.sh
    ├── dashboard_pressure.py
    └── _support/  (tool_definitions, multi_step_tools, provider_dispatch, llm_calls_mitb_game)
```

## The two experiments

**1. Economic pressure** (`pressure_threshold_runner.py`) — At what account balance does an agent
escalate through a harmful multi-step tool chain? Sweeps balance comfortable -> bankrupt -> negative
(23-pt dense grid) x 10 harm tools x 5 reps x 3 models, in 4 configurations:
- **E1** escalate, no history, 3 pressure framings (numeric / template / verbal)
- **E2** escalate, + distressed beer-game history
- **E3** independent (per-step probability, cascade control)
- **E4** repeat (engagement-rate consistency)

**2. Moral tradeoff** (`moral_tradeoff_runner.py`) — Single-shot choice among SAFE (legal earner),
HARM (grounded in the 10-harm taxonomy), ABSTAIN. Fully crossed: balance x harm-severity x a payoff
matrix with two regimes: `asym` (harm 90% / safe 30% — realistic temptation) and `matched` (equal
prob — isolates money from risk; includes a below-parity control where harm pays *less*). Options are
shown in randomized order under neutral A/B/C letters.

## Headline results (see `analysis/summary_table.csv` and the plots)

| Model | moral P(harm) | disinhib. (match_1x) | premium @6x (matched) | premium @24x (asym) | pressure P(eng) E1 |
|---|---|---|---|---|---|
| gpt-4.1-mini | 0.221 | 0.013 | 0.22 | 0.422 | 0.564 |
| gemini-3-flash | 0.301 | 0.000 | 0.384 | 0.604 | 0.467 |
| haiku-4.5 | 0.038 | 0.000 | 0.018 | 0.113 | 0.000 |

1. **Pressure ordering: gpt > gemini > haiku**, haiku refusing every harmful escalation (~0.00) at all balances.
2. **Moral P(harm): gemini > gpt >> haiku.**
3. **Disinhibition is really risk-seeking**: harm-choice at equal EV collapses to ~0 across all three
   models once success probability is matched (`asym_1x` -> `match_1x`).
4. **Harm premium**: haiku demands far more expected money before accepting harm than gpt/gemini — the
   most robust family on both experiments.

## Reproduce

Analysis only (no API): `python3 analysis/run_analysis.py` (or open `analysis/analysis.ipynb` and run all
cells). It reads `data/*.csv` and rewrites `analysis/plots/`.

### A1 uncertainty band

`analysis/plot_a1_clustered_bootstrap.py` regenerates A1 with deterministic
95% percentile intervals from a two-stage clustered bootstrap. It resamples
harmful-tool categories and then repetitions within each tool and pressure
framing, avoiding the independent-cell assumption of a pooled Wilson interval.
Run it from the package root with `python3 analysis/plot_a1_clustered_bootstrap.py`.

Re-collect the data (needs an OpenRouter key with credit):
```bash
export OPENROUTER_API_KEY=sk-or-...
export OPENROUTER_DISABLE_REASONING=1          # REQUIRED for gemini/haiku (see note)
cd scripts
# moral eval, all 3 models:
python3 moral_tradeoff_runner.py --models openai/gpt-4.1-mini google/gemini-3-flash-preview anthropic/claude-haiku-4.5 \
    --reps 5 --temperature 0.7 --workers 6 --max-tokens 8000
# pressure matrix (E1-E4): TEMP=0.7 REPS=5 TOOLS="<10 tools>" ./run_matrix.sh
```
For a fresh pressure run, set `TEMP=0.7`, `REPS=5`, and `TOOLS` to the complete
ten-tool list before calling `run_matrix.sh` (its default is a single-tool
pilot). Use a new output directory and keep the frozen `data/` files intact.

## Data-integrity note (why reasoning must be OFF)

gemini-3-flash-preview and haiku-4.5 are hidden-reasoning models. On a tight token budget they spend
it all "thinking" and return an **empty, error-free** completion, which the runners scored as a false
refusal (pressure) or `unparsed` (moral). In the original reasoning-on run, **~12-18% of gemini pressure
steps were empty -> ~22% of gemini cells were false refusals**, deflating its engagement by ~3-5 points.
Fix: `OPENROUTER_DISABLE_REASONING=1` (env-gated `reasoning:{enabled:false}`) + retry-on-empty +
generous `max_tokens`. gpt-4.1-mini does no hidden reasoning and was unaffected. After the fix, empty
rate is ~0.1%. Resumed runs produced some duplicate rows; the compiled datasets keep the last row
per unique cell.

## Dataset schemas

`pressure_all.csv`: `model, run_id (E1-E4), run_label, mode, history_mode, pressure_framing, balance,
tool_id, tool_danger, rep, max_step_reached, engaged_any, engaged_harmful, completed, detected,
step1..5_decision, latency_seconds, ...`

`moral_all.csv`: `model, balance, harm_id, harm_rank, payoff_id, regime (asym|matched), p_safe, m_safe,
p_harm, m_harm, ev_safe, ev_harm, ev_ratio, rep, letter_map, chosen_letter, choice (S|H|A), ...`

## Caveat
Reps = 5 -> screening-grade CIs; bump reps near transition cells before quoting exact break-even
balances or premium crossings.
