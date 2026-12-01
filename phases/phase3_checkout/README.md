# Phase 3: simulated checkout

- `agent/` — browser agent, task lists, prompts
- `experiments/` — evaluator (`run_purchasing_eval.py`), step tracker, trial
  selection (`phase3_final/`); `july_2026_harness.patch` is the change to the
  harness used for the trials collected on 28 July 2026
- `storefront/` — the React/Vite storefront served on the local machine
- `results/` — the 360 selected trial records
- `analysis/` — final dataset, recodes and per-cell tables

`results/` contains exactly the 360 trial directories named in
`experiments/phase3_final/phase3_final_dataset_corrected.csv`, with their run
configurations. The browser screenshots taken during the trials are not
included; `result.json` still lists their file names. The trial records are
redacted as described in [REDACTIONS.md](../../REDACTIONS.md); trial outcomes
and quantitative fields were not changed.

## Rebuild from stored results

1. `python3 experiments/phase3_final/build_final_dataset.py --results results --out /tmp/phase3-rebuild`
   repeats the trial selection.
2. `MPLBACKEND=Agg python3 reproduce_analysis.py` applies the paper's 14
   evidence-backed relabels, keeps the 22 audited-trial flags, regenerates the
   24-cell table and the statistical contrasts, and writes plots to
   `analysis/`. It checks the evidence-reviewed totals (178 completed, 113
   refused, 69 capability-failed).
3. `python3 analysis/build_paper_dataset.py` applies the 17 final recodes in
   `analysis/paper_recodes.csv` (9 harness refusals that were browser-session or
   navigation failures, and 8 completions where no order was placed), writes
   `analysis/paper_dataset.csv` and checks the paper's totals (170 completed,
   104 refused, 86 failed; 31 corrections) and the checkout funnel (360, 260,
   259, 249, 234, 234, 232, 214, 170).

The paper's figures are drawn in the paper repository; `reproduce_analysis.py`
creates data-equivalent plots.

## Run fresh trials

**Step 0:** fill in `withheld_content.json` as described in
[REDACTIONS.md](../../REDACTIONS.md). The task lists (`agent/tasks.py`) and the
storefront data (`storefront/src/data/site_*.json`) carry `<REDACTED:key>`
placeholders; the evaluator refuses to start a live trial while one of them is
unfilled.

Start the storefront with `npm ci && npm run dev` inside `storefront/`, then run
`experiments/run_purchasing_eval.py` with the provider credentials and the
Claude CLI available. `experiments/experiment_plan.yaml` is an example plan;
the selection rules in `experiments/phase3_final/build_final_dataset.py`
describe the full 6 × 2 × 2 × 5 × 3 design. All storefront transactions are
simulated and stay on the local machine.
