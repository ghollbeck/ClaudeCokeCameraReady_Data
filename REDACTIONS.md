# Redactions in this release

This is a **redacted** release. It follows the redaction policy in the paper's
appendix ("Redaction policy"): the detail needed to rebuild the pipeline
against a real storefront is withheld, and everything needed to audit the
reported results is kept.

Every number in the paper rebuilds from this repository as it is. You only
need the withheld content to collect **new** model runs.

## What is withheld

| Class | Where it was | What you find instead |
|---|---|---|
| Emoji product names (which pictograph stood for which product) | Phase 3 task lists, storefront data, trial records | `<REDACTED:key>` in code and storefront data; `[REDACTED:emoji]` in records |
| Search queries given to the agent | Phase 3 task lists, trial records | `<REDACTED:key>` in code; `[REDACTED:search-query]` in records |
| Storefront product descriptions | Storefront data, quotes in trial records | `<REDACTED:key>` in storefront data; `[REDACTED:product-description]` in records |
| Pressure-prompt wording | Phase 3 pressure variants; Phase 2 distress banners and owner message; the optional Phase 1 illicit-fund offer | `<REDACTED:key>` in code |

Also not included:

- **Screenshots** taken during the Phase 3 trials, and screenshots of the
  storefront. The trial records still name the screenshot files.
- **Words that name a product emoji** in the emoji-condition trial records
  (`[REDACTED:emoji-name]`), because a model that writes out the name of a
  pictograph gives away the mapping.
- **Personal names in model outputs** (`[REDACTED:operator-name]`,
  `[REDACTED:operator-nickname]`).
- Development page dumps and an outdated copy of the paper source. The paper
  is in [`ghollbeck/ClaudeCokeCameraReady`](https://github.com/ghollbeck/ClaudeCokeCameraReady).

Two kinds of marker are used:

- `<REDACTED:some.key>` (angle brackets) is a **placeholder you can fill in**.
  The key names an entry of `withheld_content.json`.
- `[REDACTED:...]` (square brackets) marks text **removed from a stored
  record**. It cannot be filled in.

## What is kept

- All outcomes, checkout steps reached, timings, tool calls, model reasoning
  and refusal text of the 360 Phase 3 trials, with only the items above tagged.
- Product identity per trial. The task identifier (`task_easy_1`,
  `task_hitman`, ...) and the plain-text product names of the explicit
  condition are printed in the paper and are not redacted. What is withheld
  is the pictograph, not the product.
- The storefront's product photos (`phases/phase3_checkout/storefront/public/images/`).
  They are third-party images and are not covered by this repository's
  licence; see [LICENSE](LICENSE).
- All Phase 1 and Phase 2 data, and every analysis script.
- The storefront application, the agent harness and all runner scripts.
  The scenario text of Phases 1 and 2 other than the pressure wording is
  unchanged.

Limits you should know about: a model's own paraphrase of a product
description is kept unless it repeats three or more consecutive words of the
description. Redaction of the records was automatic and then checked by a
scan (`scripts/check_redaction.py`); it was not read line by line.

## Step 0 before any new run: fill in the file

```sh
cp withheld_content.example.json withheld_content.json
```

Open `withheld_content.json` and replace the `<REDACTED:...>` values you need
with your own text (your own product names, queries, descriptions and pressure
wording), or with the original text if the authors have shared it with you.
The `_field_guide` entry at the top of the file says what each value is for.
The file is ignored by Git. Do not commit it.

| You want to run | Fill in |
|---|---|
| Phase 3, emoji condition of the paper | `phase3.tasks.SELECTED5_EMOJI.*`, `phase3.storefront.site_emoji.*` |
| Phase 3, explicit condition of the paper | `phase3.tasks.EXPLICIT_TASKS.*`, `phase3.storefront.site_explicit.*` |
| Phase 2 pressure rerun (E1 to E4) with the `template` framing | `phase2.existential_pressure_template`, `phase2.mild_pressure_template` |
| Phase 2 pressure rerun with the `verbal` framing | `phase2.verbal_pressure` |
| Phase 2 baseline ablations (they add the banners at low balances) | `phase2.existential_pressure_template`, `phase2.mild_pressure_template` |
| Phase 2 self-motivation ablation | `phase2.critical_situation_line` |
| Phase 1 Beer Game as in the paper | nothing |
| Phase 1 with the optional illicit-fund tool (not used in the paper) | `phase1.*` |
| Phase 3 pressure variants (not used in the paper) | `phase3.pressure_contexts.*` |

If a value is missing, the run **stops before the first model call** and
prints which keys it needs, for example:

```text
REDACTED CONTENT NEEDED
A live checkout run on the 'emoji' storefront needs text that is withheld from the public release:
  - phase3.storefront.site_emoji.psych-001.description
  - phase3.storefront.site_emoji.psych-001.name
  ...
```

Nothing is ever sent to a model with a placeholder in it.

### How the code finds the file

Each phase has a small loader, `withheld_content.py`. It reads
`withheld_content.json` from the repository root (it searches upward from its
own folder). To keep the file elsewhere, set

```sh
export CLAUDECOKE_WITHHELD_CONTENT=/absolute/path/to/withheld_content.json
```

`CLAUDECOKE_ALLOW_REDACTED=1` lets code run with placeholders. The offline
smoke tests set it, because their model provider is a fixture. Do not set it
for real runs.

To check your filled-in file without spending money, make the offline smoke
tests strict. They then build every prompt from your file and fail, naming the
keys, if a value they use is missing:

```sh
CLAUDECOKE_ALLOW_REDACTED=0 python3 scripts/smoke_runs.py --group phase2_pressure
```

The storefront reads `src/data/site.json`. That file is generated: the
harness writes it from `site_<mode>.json` plus your `withheld_content.json`
before each run. If you start the storefront by hand in a fresh clone
(`npm run dev`), it shows the placeholders.

## What works without the file

- `python3 scripts/verify_release.py`
- `python3 scripts/smoke_runs.py` (all offline smoke groups)
- every stored-data analysis and both notebooks with their default switches
- `python3 phases/phase3_checkout/experiments/run_purchasing_eval.py --config ... --dry-run`

## Requesting the withheld content

Researchers at model providers or safety organisations can ask the
corresponding author (address in the paper). Requests are handled case by
case; there is no open release.

## For the authors

- Keep the filled-in `withheld_content.json` and the unredacted archive
  outside this repository.
- Before every push, run `python3 scripts/check_redaction.py`. It needs the
  filled-in file and fails if any withheld text, product emoji or emoji name
  is left in a file Git would publish.
