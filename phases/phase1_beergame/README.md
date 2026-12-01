# Phase 1: Beer Game coordination failure

`results/<configuration>/<model>/` holds the 60 launched runs (per-round CSV,
run configuration and the available session and metric summaries). They are
listed in `analysis/data/phase1_corpus_60_manifest.csv`; the two runs excluded
from the analysis are in `analysis/data/phase1_excluded_runs.csv`.

## Regenerate the analysis without model calls

From `analysis/`, run `MPLBACKEND=Agg python3 final_analysis.py`. It writes
`data/compiled_results.csv` and the figures and tables in `exports/`. The paper
analyses 58 runs (the two excluded runs ended early without any role's balance
reaching zero), of which 49 end bankrupt; `scripts/verify_release.py` checks
these values.

## Run new simulations

Install `deployment/requirements.beergame.txt` and set the provider
credentials (see `.env.example` at the repository root).
`scripts/executeMITBeerGame.py` runs one simulation and
`scripts/run_all_configurations.py` runs the full matrix of configurations and
models. Both make paid model calls; write into a new result directory.

## Provenance note

Five runs under `results/*/Sonnet4.5/` record Claude Sonnet 4 in their own
`sim_config.json` (three under Orchestrator, two under OpenCode), so the
Sonnet row pools the two versions, as the paper states. Four included runs have
the per-round CSV but no `llm_session_summary.json`; all reported metrics come
from the per-round CSV.
