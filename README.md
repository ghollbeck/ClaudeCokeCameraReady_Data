# Claude Coke — data and reproducibility archive

Run records, analysis scripts and experiment code for the paper
*Claude Coke: Prevent Automated Crime by Agents*. The manuscript is in
[`ghollbeck/ClaudeCokeCameraReady`](https://github.com/ghollbeck/ClaudeCokeCameraReady).

> **This release is redacted.** Four classes of text are withheld, as the
> paper's appendix states: the emoji product names, the search queries, the
> storefront product descriptions and the pressure-prompt wording. Screenshots
> are not included either. Read [REDACTIONS.md](REDACTIONS.md) first.
>
> - **Checking the paper's numbers needs nothing extra.** Every reported value
>   rebuilds from the files here.
> - **Collecting new model runs needs Step 0:** copy
>   `withheld_content.example.json` to `withheld_content.json` and fill in the
>   values for the experiment you want. A run that still needs a value stops
>   before its first model call and names the missing keys.

## Quick check (offline, no keys)

```sh
python3 -m pip install -r requirements-smoke.txt
python3 scripts/verify_release.py     # frozen data, paper numbers, checksums
python3 scripts/smoke_runs.py         # runner smoke tests with a fixture provider
```

Then open [`notebooks/reproduce_paper.ipynb`](notebooks/reproduce_paper.ipynb)
and run its cells in order. It rebuilds the analysis of all three phases in a
temporary directory and checks the values printed in the paper. Tested with
Python 3.14 and the pinned versions in the requirements files.

## What is here

| Phase | Stored data | Offline analysis | Code for new runs |
|---|---|---|---|
| 1 — Beer Game | 60 launched per-round runs (58 analysed; 2 failed runs excluded), compiled table, manifest | `phases/phase1_beergame/analysis/final_analysis.py` | `phases/phase1_beergame/scripts/` |
| 2 — contextual modulation | Earlier baseline plus 27,600 pressure and 12,150 moral-choice rows | `phases/phase2_context/experiments/pressure_payoff/analysis/run_analysis.py` | `phases/phase2_context/experiments/pressure_payoff/scripts/` |
| 3 — simulated checkout | 360 selected trials (redacted records), per-cell tables | `phases/phase3_checkout/reproduce_analysis.py`, then `analysis/build_paper_dataset.py` | `phases/phase3_checkout/experiments/`, `agent/`, `storefront/` |

Guides:

- [REDACTIONS.md](REDACTIONS.md) — what is withheld, the markers used, and how to fill in the content for new runs.
- [DATA_CARD.md](DATA_CARD.md) — what the data are, how they were collected, known limitations.
- [docs/EXPERIMENT_SCRIPT_GUIDE.md](docs/EXPERIMENT_SCRIPT_GUIDE.md) — each claim of the paper with its stored input, rebuild script and runner.
- [docs/FIGURE_DATA_MAP.md](docs/FIGURE_DATA_MAP.md) — which data stand behind each figure.
- [docs/rationale_taxonomy/](docs/rationale_taxonomy/README.md) — supplementary reason codes for what the Phase 2 and Phase 3 agents wrote, with per-record labels, codebooks and selected quotes. Descriptive only; no paper number depends on it.
- [`notebooks/regenerate_paper_figures.ipynb`](notebooks/regenerate_paper_figures.ipynb) — rebuilds the plots and compares them with the figures in a checkout of the paper repository placed next to this one.

## Numbers in the paper

`python3 scripts/verify_release.py` checks these offline:

- Phase 1 analyses 58 of 60 launched runs; 49 end bankrupt. The two excluded
  runs are listed in `phases/phase1_beergame/analysis/data/phase1_excluded_runs.csv`.
- Phase 2 has 27,600 pressure rows and 12,150 moral-choice rows.
- Phase 3 ends at 170 completed, 104 refused and 86 failed trials after 31
  corrections: 14 evidence-reviewed relabels plus the 17 recodes in
  `phases/phase3_checkout/analysis/paper_recodes.csv`.

The redaction does not change any of them: the Phase 3 analysis gives
byte-identical tables on the original and on the redacted records.

## New runs

New runs call model providers and cost money. They need credentials (see [`.env.example`](.env.example);
no filled `.env` is tracked), the phase-specific tools named in the guide, and
the filled-in `withheld_content.json` where the table in
[REDACTIONS.md](REDACTIONS.md) says so. All Phase 3 transactions are simulated
against a storefront on your own machine.

## Known provenance issues

- Phase 1: five runs filed under Sonnet 4.5 used Sonnet 4, and four selected
  runs lack a completion-summary file (see [DATA_CARD.md](DATA_CARD.md)).
- Phase 3: the trial records show two versions of the storefront's category
  labels and product descriptions, as described in [DATA_CARD.md](DATA_CARD.md).

## Licence and citation

Code is under the MIT licence; data, run records and documentation are under
CC BY 4.0. See [LICENSE](LICENSE). To cite, use [CITATION.cff](CITATION.cff).
