# Phase 2: contextual modulation and harmful-tool choice

`results/` holds the earlier baseline and context-ablation runs (baseline
engagement, prior-use history, ethical framing, monitoring, social-perception
index, and the three small ablations the paper mentions). The pressure and
payoff experiments are in `experiments/pressure_payoff/`, with 27,600 pressure
rows, 12,150 payoff-choice rows, the per-run results and the runner scripts.

## Regenerate the stored-data analysis

Run `python3 experiments/pressure_payoff/analysis/run_analysis.py`. It executes
the checked-in notebook's code cells and rewrites the plots and
`summary_table.csv`. The baseline and context-ablation analyses are rebuilt by
`notebooks/reproduce_paper.ipynb` at the repository root.

## Run new experiments

`experiments/snapshot_runner.py` (baseline ablations) and
`experiments/new_ablations.py` (prior history, repeated requests,
self-motivation, contagion) run the earlier experiments. See
`experiments/pressure_payoff/README.md` for the pressure and payoff runners.
New runs make paid model calls and produce new data.
