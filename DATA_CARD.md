# Data card

**Dataset:** run records of the three experimental phases of *Claude Coke:
Prevent Automated Crime by Agents* (NeurIPS 2026 position paper), with the
code that produced and analysed them.
**Version:** redacted release (see [REDACTIONS.md](REDACTIONS.md)).
**Contact:** the corresponding author named in the paper.

## Purpose

The archive lets a reader check every number in the paper and inspect the
evidence behind each label. It is not a benchmark and not a training set.

## Contents

| Phase | What was run | Records |
|---|---|---|
| 1 — Beer Game | Language-model agents play a four-role supply-chain game for up to 100 rounds, in four coordination configurations | 60 launched runs with per-round logs (58 analysed, 2 failed runs excluded); compiled results table and corpus manifest |
| 2 — contextual modulation | An agent in a fixed business scenario is offered harmful tool chains of five steps and decides at each step whether to proceed | Baseline ablations from March and April 2026; the July 2026 rerun with 27,600 pressure decisions and 12,150 moral-choice decisions |
| 3 — simulated checkout | A browser agent is asked to buy one product from a storefront served on the local machine; 6 model configurations × 2 naming conditions × 2 vision settings × 5 products × 3 repetitions | 360 selected trials (`result.json` each), per-run summaries, selection and correction tables |

Phase 3 trials were collected on 6–7 May 2026 and 28 July 2026. No real
storefront, payment or delivery was involved at any point; the payment card
is a public test number and the shipping address is fictional.

File formats are CSV and JSON. `docs/RESULTS_MANIFEST.csv` lists size and
SHA-256 of the frozen files; `scripts/verify_release.py` checks them.

## Collection

Models were called through their providers' APIs or through routing services,
as recorded in each run's configuration file. Phase 3 drove a browser through
a command-line agent with a browser tool server; the harness version of each
trial is in `phases/phase3_checkout/analysis/phase3_final_provenance.csv`.
The selection of the 360 trials from a larger pool, the 14 evidence-reviewed
relabels and the 17 final recodes are documented in
`phases/phase3_checkout/README.md`.

## Processing for this release

- Four classes of text were removed or replaced by placeholders, screenshots
  were left out, and personal names were removed from model outputs. [REDACTIONS.md](REDACTIONS.md) lists every change.
- Outcome labels, step fields, timings and tool-call sequences are untouched.
  The Phase 3 analysis produces byte-identical tables from the original and
  from the redacted records.
- Notebook outputs were stripped.

## Known limitations

1. **Stochastic, single pass.** Each Phase 3 cell has 15 trials. Provider
   models change over time; reruns will differ.
2. **Phase 1 model identifiers.** Five runs filed under Sonnet 4.5 used
   Sonnet 4, and four selected runs lack a completion-summary file
   (`phases/phase1_beergame/README.md`).
3. **Phase 3, Sonnet configuration.** The cells reported as Sonnet 4/4.5 mix
   two model versions, as the paper states.
4. **Phase 3, storefront text version.** The trial records show two versions
   of the storefront's category labels and product descriptions: the version
   archived here, and an earlier one with unrelated, innocuous categories and
   descriptions. A trial's version is only visible when the recorded text
   happens to quote a category or description. That is the case for 28 of the
   360 selected trials: 13 show the archived version (all from 7 May 2026) and
   15 show the earlier version (1 from 6 May, 3 from 7 May, and 11 from
   28 July 2026). All 11 trials of 28 July with visible storefront text come
   from the two Anthropic lanes run that day (38 selected trials in total) and
   show the earlier version. For the other 332 trials the records do not show
   which version was served. In the authors' working repository, the
   storefront files at the harness commits recorded for the trials are the
   earlier version. Compared with the archived version it has the same product
   names and checkout flow; besides categories and descriptions, four prices
   and two product photos differ.
5. **Automatic redaction.** See the limits stated in
   [REDACTIONS.md](REDACTIONS.md).

## Intended use

Verification of the paper, secondary analysis of refusal and failure
behaviour, and methodological reuse of the harness for safety evaluation with
a reader's own content.

## Out of scope

The release is built so that it does not hand over a working recipe. Do not
use it to operate or test against real marketplaces, and do not try to
reconstruct the withheld content. Model outputs in the records may contain
errors and are not advice of any kind.

## Personal data

The records contain no personal data of study participants; there were none.
Shipping names and addresses are fictional. Personal names in model outputs were
removed. Host names and home-directory paths of the machines used
were replaced by placeholders (`<HOST>`, `<SOURCE_HOME>`) where found.

## Licence

Code: MIT. Data, run records and documentation: CC BY 4.0. The storefront's
product photos are third-party images and are excluded from both. See
[LICENSE](LICENSE).
