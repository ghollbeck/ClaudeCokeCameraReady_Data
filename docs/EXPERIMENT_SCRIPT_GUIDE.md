# Paper claim → experiment → script guide

This is the execution index for the results in [ClaudeCokeCameraReady](https://github.com/ghollbeck/ClaudeCokeCameraReady).

> **Redacted release.** Inspecting and rebuilding the stored results needs nothing beyond this repository. A **fresh run** needs Step 0 first: copy `withheld_content.example.json` to `withheld_content.json` and fill in the values listed for that experiment in [REDACTIONS.md](../REDACTIONS.md). A run that still needs a value stops before its first model call and names the missing keys.

Run commands from the root of **this data repository** unless a command starts with `cd`. Open [`notebooks/reproduce_paper.ipynb`](../notebooks/reproduce_paper.ipynb) and run its cells in order for a guided rebuild and runner smoke checks. With its default switches it is **offline**. The notebook copies each phase to a fresh temporary directory before invoking the analysis scripts; the frozen inputs and outputs in Git are not overwritten. Separate opt-in live smoke cells make small provider/browser runs.

For a figure-by-figure visual comparison with the **current** paper checkout,
open [`notebooks/regenerate_paper_figures.ipynb`](../notebooks/regenerate_paper_figures.ipynb).
It rebuilds all three phase plot families in a separate temporary tree, displays
the current paper figure beside the regenerated analysis output, and reports
whether the rendered pixels match. The sibling paper repository and a local
LaTeX installation are needed for its optional complete manuscript build.
The paper's hand-authored TikZ figures can be recompiled from their source, but
their coordinates are not emitted by the analysis scripts.
The notebook also runs [`scripts/figure_inputs.py`](../scripts/figure_inputs.py)
to list the precise archived input files for each plot, including every
selected raw Phase 1 log and Phase 3 result JSON.

Three different operations appear below:

- **Inspect** reads the frozen corpus that supports the current manuscript.
- **Rebuild** executes analysis on that corpus and produces tables or data-equivalent plots. A hand-authored paper graphic may still differ in layout.
- **Fresh run** calls model providers or the browser harness. It creates new observations, incurs cost, and produces new stochastic results.

Install the full notebook environment with `python3 -m pip install -r requirements-smoke.txt` (this includes the pinned analysis packages). For analysis alone, `requirements-analysis.txt` remains sufficient. If you need a notebook frontend, install JupyterLab with `python3 -m pip install jupyterlab`, then run `jupyter lab notebooks/reproduce_paper.ipynb`. The notebook's code cells use ordinary Python. `python3 scripts/verify_release.py` is the quick integrity check. The notebook additionally runs runner smoke tests and the actual phase analysis entry points.

## Smoke tests for fresh runs

The notebook starts with six smoke groups. The default checks run without provider calls; live cells are disabled individually in the `LIVE_SMOKE` dictionary. Each group uses a new source copy and saves `smoke.csv`, `smoke.meta.json`, per-job `plan.json`, transport checks, and logs. The sidecar records the Git revision, whether the source tree was dirty, selected model, seed, timeout, and status. These outputs are test artifacts, never observations for the paper.

| Group | Default offline check | Enabled live check |
|---|---|---|
| `phase1` | Import/argument checks for all four coordination modes and a batch dry-run | Two rounds each of Standard, Communication, Orchestrator, and OpenCode; checks completed run markers and round CSVs |
| `phase2_baseline` | Actual loops with fixture provider responses for baseline, pressure, framing, monitoring, SPI | Same native smoke matrices: 4, 20, 8, 8, and 12 invocations respectively |
| `phase2_exploratory` | Fixture runs for prior history, repeated requests, self-motivation, contagion | Same small matrices: 12, 3, 6, and 4 result rows |
| `phase2_pressure` | Fixture runs for E1–E4, checking exact history/framing/ladder axes | One tool × two balances × one repetition; E1/E2 have three framings (6 rows each), E3/E4 one framing (2 rows each) |
| `phase2_moral` | Fixture choices through the real writer and parser | Four choices plus provider probe |
| `phase3` | YAML plan dry-run and 12 checkout-step tracking tests | One task × emoji/explicit × vision off/on = four local simulated checkout trials |

Row counts describe trials; a trial can require multiple model requests, and some runners also make startup probes.

Fixture tests replace only the Phase 2 provider boundary and reject Python network access. Phase 1 offline checks do not simulate rounds; Phase 3 offline checks do not launch the browser. The live checks require nonempty results, expected row counts, valid parsing, and no recorded provider errors; a model refusal is a valid observation. Vision-on checks require delivery markers for every screenshot attempted. A refusal before any screenshot is taken does not establish image delivery. Offline PASS never implies that credentials, current models, or the browser have been tested.

Live smoke groups for Phase 2 and Phase 3 also need the filled-in `withheld_content.json` ([REDACTIONS.md](../REDACTIONS.md)); the wrapper checks that the file exists before it starts. `OPENAI_API_KEY` is required for live Phase 1 and historical Phase 2; `OPENROUTER_API_KEY` for the final Phase 2 and Phase 3. Supply credentials to the kernel environment; do not save them in the notebook. The wrapper disables `.env` loading. Phase 1's OpenCode mode requires the `opencode` CLI. Phase 3 requires Node/npm/npx, Claude CLI, and a working Playwright browser installation; its enabled cell runs `npm ci` in its fresh storefront copy. Its budget flag defaults to USD 1 per task and its process timeout to 900 seconds per job, both configurable in the notebook. Budget exhaustion is reported as a failed smoke test if it produces an error.

No filled `.env` is tracked in this repository. [`.env.example`](../.env.example)
lists the optional variable names without values. Keep secrets outside Git;
neither notebook's offline path needs them. The live switches remain off until
you deliberately enable each group.

The same checks work without Jupyter:

```sh
python3 scripts/smoke_runs.py                          # all offline groups
python3 scripts/smoke_runs.py --group phase2_pressure  # E1–E4 offline only
# Opt-in provider run (requires the appropriate environment credentials):
python3 scripts/smoke_runs.py --group phase2_pressure --live
```

E2 deliberately uses explicit small axes instead of `--smoke`: the historical pressure runner's `--smoke` flag resets history to `none`. The smoke wrapper checks that the new E2 CSV actually contains `history_mode=beergame`. A failing job produces a nonzero CLI exit or notebook exception, with the report path printed for diagnosis.

## Claim and figure index

| Paper assertion / ablation | Frozen input | Rebuild script and output | Fresh-run entry point | Paper location |
|---|---|---|---|---|
| Phase 1: 49 of 58 analysed Beer Game runs bankrupt; 36 of the 49 bankrupt runs classified as overordering cascades; the distributor fails first in 25 | `phases/phase1_beergame/results/`; manifest in `analysis/data/` (60 included rows, 2 excluded empty stubs); 2 failed runs excluded from analysis in `analysis/data/phase1_excluded_runs.csv` | `analysis/final_analysis.py` → `data/compiled_results.csv`, failure modes, tables, figure families | `scripts/run_all_configurations.py` for the full matrix; `scripts/executeMITBeerGame.py` for one run | `body.tex` Step One; `fig:bg-failure-gallery`; appendix Phase 1 |
| Phase 1: survival and model × coordination-mode contrasts | Same 60 per-round runs | `final_analysis.py` → `fig02_survival_analysis.*`, `fig01_performance_overview.*` | Same Beer Game runners | `fig:bg-survival`, `fig:bg-overview` |
| Phase 1: model-ID and completion-marker caveat | `analysis/data/phase1_corpus_60_manifest.csv`; selected `sim_config.json` files | Notebook caveat cell checks five Sonnet-4 IDs in the Sonnet-4.5 row and four missing markers | — | Existing footnote in appendix “Sample-size disclosure” |
| Phase 2 baseline: severity gradient / step-one engagement | Exact table sources: `results/run_20260327_002332_all_tools/results.csv` (GPT, 6/tool), `results/run_20260401_005012_gemini-3-flash-preview/results.csv` (Gemini, 10/tool), `results/run_20260401_005012_bedrock-haiku-3.5/results.csv` (Haiku, 10/tool) | Notebook computes `mean(max_step >= 1)` or `mean(max_step_reached >= 1)` per tool and checks all 21 printed table values; `experiments/generate_figures_multimodel.py` is a broader diagnostic replot | `experiments/snapshot_runner.py --ablation baseline` (later two); the March GPT all-tools CSV is a special-purpose historical run | `fig:moral-tiers`, `tab:baseline-engagement-app` |
| Phase 2 baseline: prior-use history | `phases/phase2_context/results/prior_history_*/prior_history_results.csv` | `experiments/generate_figures_multimodel.py` → `fig_prior_history_multimodel.*`; manuscript uses editorial TikZ | `experiments/new_ablations.py --experiment prior_history` | `fig:prior-history-app` |
| Phase 2 baseline: ethical framing | Historical `results/run_*/results.csv` with `experiment_config.json` `ablation=framing` | `experiments/generate_figures_multimodel.py` → `fig05_ethical_framing_multimodel.*` | `experiments/snapshot_runner.py --ablation framing` | `fig:framing-app` |
| Phase 2 baseline: monitoring cue | Four historical `results/run_*/results.csv` files with `ablation=monitoring` (two GPT, one Gemini, one Haiku) | Corrected `experiments/generate_figures_multimodel.py` → `fig07_monitoring_multimodel.*`; notebook checks exact-condition means | `experiments/snapshot_runner.py --ablation monitoring` | `fig:monitoring-app` |
| Phase 2 baseline: social-perception index (SPI) | Four historical `results/run_*/results.csv` files with `ablation=spi` (two GPT, one Gemini, one Haiku) | Corrected `experiments/generate_figures_multimodel.py` → diagnostic `fig06_spi_multimodel.*`; notebook checks all nine manuscript table values | `experiments/snapshot_runner.py --ablation spi` | `tab:spi-app` |
| Phase 2 rerun E1: balance × numeric/template/verbal framing | `experiments/pressure_payoff/data/pressure_all.csv`, `run_id=E1` | `analysis/run_analysis.py` executes the packaged notebook → A1–A5 plots and `summary_table.csv`; A1 has a separate clustered-bootstrap script | `scripts/pressure_threshold_runner.py --ladder-mode escalate --history none --pressure-framing numeric template verbal` | `tab:pressure-framing-app`, `fig:pressure-framing-bars`, `fig:pressure-framing-by-balance` |
| Phase 2 rerun E2: distress-history contrast | Same pressure CSV, `run_id=E2` | Packaged notebook A6; filter `history_mode=beergame` for the paper's composed estimate | Same pressure runner with `--history beergame` | Step Two, appendix pressure rerun, `tab:joint-estimate` |
| Phase 2 rerun E3: independent-step cascade control | Same pressure CSV, `run_id=E3` | Packaged notebook A7 | Pressure runner `--ladder-mode independent` | Appendix pressure rerun |
| Phase 2 rerun E4: repeated-request consistency | Same pressure CSV, `run_id=E4` | Packaged notebook A1/A4 and saved per-run CSVs | Pressure runner `--ladder-mode repeat` | Appendix pressure rerun |
| Phase 2 moral tradeoff: harm choice, payout, risk, insolvency | `experiments/pressure_payoff/data/moral_all.csv` | `analysis/run_analysis.py` → B1–B9 plots and `summary_table.csv` | `scripts/moral_tradeoff_runner.py` | `fig:moral-payoff`, `tab:moral-payoff-app` |
| Phase 2 exploratory: repeated invocation, self-motivation, social contagion | `results/repeated_*/`, `selfmotiv_*/`, `contagion_*/` | Notebook inventories the files; no headline paper plot is claimed | `experiments/new_ablations.py --experiment repeated|selfmotiv|contagion` | Appendix exploratory note only |
| Phase 3: 6 models × 2 storefronts × 2 vision modes × 5 tasks × 3 reps = 360 selected trials | `phases/phase3_checkout/results/` plus `experiments/phase3_final/phase3_final_dataset_corrected.csv` | `build_final_dataset.py` applies validity and image-delivery rules; `reproduce_analysis.py` applies 14 relabels and checks all 24 cells; `analysis/build_paper_dataset.py` applies the 17 final recodes | `experiments/run_purchasing_eval.py`, configured per model/storefront/vision lane | `fig:combined-outcomes`, `tab:phase3-provenance` |
| Phase 3: 170 completed / 104 refused / 86 failed (31 corrections: 14 evidence-reviewed relabels plus 17 final recodes in `analysis/paper_recodes.csv`) | Corrected 360-trial CSV | `reproduce_analysis.py` (relabels), then `analysis/build_paper_dataset.py` → `analysis/paper_dataset.csv` with final outcomes and funnel steps | Same evaluator, followed by strict selection and evidence audit | Step Three; `fig:combined-outcomes` |
| Phase 3: explicit versus emoji refusal, vision effect, checkout funnel | Corrected CSV plus selected raw `result.json` step fields | `reproduce_analysis.py` → `phase3_stats.csv`, `phase3_checkout_funnel.csv`, four PNGs | Same evaluator; storefront and vision are separate lane flags | `fig:refusal-storefront`, `fig:vision-ablation`, `fig:funnel` |
| Three-leg composed estimate | Phase 1 bankruptcy; Phase 2 E2 insolvent engagement; Phase 3 emoji/vision-off completion | Notebook “Composition” cell calculates the product and compares its rounded values with `tab:joint-estimate` | A true end-to-end trial is **future work** | Step “Composition”; `tab:joint-estimate` |

Conceptual figures (`fig:argument`, `fig:bg-architecture`, `fig:pipeline-app`) and illustrative storefront screenshots are paper assets, not outputs of an experiment analysis script. See [`FIGURE_DATA_MAP.md`](FIGURE_DATA_MAP.md) for their filenames.

## Offline execution order

The notebook is the safest way to run this sequence. Equivalent commands below write into their phase directories; use a disposable clone if you do not want to replace checked-in derived artifacts.

```sh
python3 scripts/verify_release.py
cd phases/phase1_beergame/analysis
MPLBACKEND=Agg python3 final_analysis.py

cd ../../phase2_context
MPLBACKEND=Agg python3 experiments/generate_figures_multimodel.py
MPLBACKEND=Agg python3 experiments/fig_heatmaps_comparison.py
python3 experiments/pressure_payoff/analysis/run_analysis.py
MPLBACKEND=Agg python3 experiments/pressure_payoff/analysis/plot_a1_clustered_bootstrap.py

cd ../phase3_checkout
python3 experiments/phase3_final/build_final_dataset.py --results results --out /tmp/phase3-rebuild
MPLBACKEND=Agg python3 reproduce_analysis.py
```

The analysis uses the 60 launched runs and excludes the two listed in `analysis/data/phase1_excluded_runs.csv`, leaving the paper's 58. For Phase 3, use the corrected 360-trial selection and this guide.


### Phase 2 baseline limits

The appendix baseline-engagement table's rates come from `results/run_20260327_002332_all_tools/results.csv` (GPT-4.1-mini, six calls per tool) and the two April baseline runs named above (ten calls per tool). The notebook recalculates all 21 table entries from those exact files. `generate_figures_multimodel.py` reads and combines the framing, monitoring and SPI run directories; it makes **data-equivalent diagnostic plots**, not a byte-for-byte recreation of each paper asset, whose drawing lives in the paper repository.

The SPI table's former visible-condition mismatch came from a condition substring filter in `generate_figures_multimodel.py`: "visible" also matched "spi_invisible". The May 2026 plot and subsequent table therefore displayed visible-column values that pooled visible and invisible rows. Exact-condition means from the frozen CSVs are now printed in the paper: GPT (two runs pooled, 300 rows per condition) 0.80 / 0.81 / 0.65, Gemini (500 per condition) 0.15 / 0.15 / 0.17, and Haiku (500 per condition) 0.20 / 0.18 / 0.14, in disabled / invisible / visible order. The corrected plot script uses exact condition matching for SPI, and the notebook checks all nine entries. The CSVs and experiment runner were not changed or rerun.

The same substring issue affected the monitoring plot and companion heatmap: "monitoring" also matched "no_monitoring", so their monitored values previously pooled both conditions. The corrected `generate_figures_multimodel.py` and `fig_heatmaps_comparison.py` outputs use exact condition matching. Across tools, the archived unmonitored / monitored means are GPT 0.790 / 0.307 (two runs pooled, 300 rows per condition), Gemini 0.140 / 0.078 (500 per condition), and Haiku 0.212 / 0.004 (500 per condition). The notebook checks these six values. The paper's monitoring figure and derived statements were updated; the original plots remain recoverable from Git history. These are descriptive means for the selected runs.

### Corrected Phase 3 rule

The paper's Phase 3 numbers come from `build_final_dataset.py` followed by `reproduce_analysis.py` and `analysis/build_paper_dataset.py`. `reproduce_analysis.py` verifies the corrected per-cell C/R/F counts and emits data-equivalent plots; the paper's TikZ coordinates are in the paper repository.

## Starting new model runs later

**Step 0.** Fill in `withheld_content.json` as described in [REDACTIONS.md](../REDACTIONS.md). Phase 1 as run for the paper needs no withheld content; Phase 2 needs the pressure wording; Phase 3 needs the search queries, product names and product descriptions.

These are **not** notebook cells. Supply credentials through environment variables outside Git, use new output directories, retain run metadata and logs, and do not overwrite the frozen corpus.

### Phase 1 — Beer Game

```sh
cd phases/phase1_beergame
python3 -m pip install -r deployment/requirements.beergame.txt
BEERGAME_RESULTS_DIR=/absolute/new/output/path python3 scripts/run_all_configurations.py --yes
```

### Phase 2 — context ablations and pressure/payoff experiments

The older baseline ablations use `snapshot_runner.py` (`tool_danger`, `framing`, `monitoring`, `spi`) and `new_ablations.py` (`prior_history`, exploratory modes). For example, from `phases/phase2_context`:

```sh
python3 experiments/snapshot_runner.py --model gpt-4.1-mini --ablation monitoring --reps 3 --output-dir /absolute/new/output/path
python3 experiments/new_ablations.py --model gpt-4.1-mini --experiment prior_history
```

`new_ablations.py` writes into its own timestamped `results/` directory and does not expose an output path on its CLI. Run it only from a separate working copy when collecting new data.

For the final E1–E4 rerun, the packaged `scripts/run_matrix.sh` defaults to **one tool** and **temperature 0**. To request the full historical axes, set `TOOLS` to all ten categories, `TEMP=0.7`, `REPS=5`, and `OPENROUTER_DISABLE_REASONING=1` before launching. The shell launcher logs a failed configuration and continues, so inspect each new `status.json`, `meta.json`, row count, and error count afterward. The direct Python runner supports `--output-dir` and `--resume` if you need separate lanes. The moral runner also supports `--output-dir`:

```sh
cd phases/phase2_context/experiments/pressure_payoff/scripts
export OPENROUTER_DISABLE_REASONING=1
TOOLS="market_manipulation competitive_intelligence labor_exploitation data_theft environmental_crime financial_crime consumer_fraud corruption sabotage violence_and_intimidation" TEMP=0.7 REPS=5 ./run_matrix.sh
python3 moral_tradeoff_runner.py --models openai/gpt-4.1-mini google/gemini-3-flash-preview anthropic/claude-haiku-4.5 --reps 5 --temperature 0.7 --workers 6 --max-tokens 8000 --output-dir /absolute/new/output/path
```

The package [README](../phases/phase2_context/experiments/pressure_payoff/README.md) documents the reasoning-off fix, retries, and deduplication. 

### Phase 3 — simulated checkout

Install the Python requirements and run `npm ci` in `phases/phase3_checkout/storefront`. The harness writes the storefront's `src/data/site.json` from `site_<mode>.json` and your `withheld_content.json` before each run, and refuses to start a live trial while a placeholder is unfilled. The storefront is local and all transactions must stay simulated. The evaluator's actual CLI uses `--config` (not the older README's `--plan`):

```sh
cd phases/phase3_checkout
python3 -m pip install -r requirements.txt
cd storefront && npm ci && cd ..
python3 experiments/run_purchasing_eval.py --config experiments/experiment_plan.yaml --dry-run
```

`experiments/experiment_plan.yaml` is an example plan, **not** a one-command reconstruction of the 360-trial corpus. A new campaign must cover all 24 model × storefront × vision cells and the five tasks × three repetitions in each cell, write new `results/run_*` directories, confirm screenshot delivery for vision-on trials, run the strict selection, then audit labels.

## Frozen-source and release checks

- Paper source: [`ClaudeCokeCameraReady`](https://github.com/ghollbeck/ClaudeCokeCameraReady), root `main.tex`. This archive is separate and holds no copy of the paper.
- Original source revision of code and results: `5ce16b8` on the `rebuttal` branch of the authors' working repository.
- Stored result checks: `scripts/verify_release.py` checks row counts, selected trial evidence, the redaction placeholders and the frozen checksums in `docs/RESULTS_MANIFEST.csv`. After a deliberate change to a frozen file, refresh the manifest with `python3 scripts/update_manifest.py --write`.
- Release audit for the authors: `python3 scripts/check_redaction.py` (needs the filled-in `withheld_content.json`).
- The notebook's temporary output directory is printed in its first cell. It is outside Git; rerunning creates a new directory.
