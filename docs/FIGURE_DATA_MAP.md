# Paper figure and data map

For the exact experiment, collection runner, offline command, and paper
assertion behind each ablation, see
[EXPERIMENT_SCRIPT_GUIDE.md](EXPERIMENT_SCRIPT_GUIDE.md) and its
[cell-by-cell notebook](../notebooks/reproduce_paper.ipynb).
The [companion figure notebook](../notebooks/regenerate_paper_figures.ipynb)
uses a checkout of the paper repository placed next to this one and provides an exact-render comparison for each empirical paper plot. A
successful analysis script does not imply that its image matches the paper's
editorial rendering.

The paper assets named below (`figures/...`) are files of the paper repository,
[`ghollbeck/ClaudeCokeCameraReady`](https://github.com/ghollbeck/ClaudeCokeCameraReady);
this archive no longer carries a copy of the paper.
The commands below regenerate the underlying phase analyses. Some manuscript
figures are hand-authored TikZ or editorial composites; their exact drawing is
the `.tex` file in the paper repository. Data-equivalent plots and tables can be
regenerated from the included results. Do not assume an older script with a
similar filename uses the paper's corrected corpus.

| Figure in manuscript | Paper asset | Underlying data and regeneration |
|---|---|---|
| Argument overview | `figures/model_figure.png` | Conceptual diagram in the paper snapshot; no numeric source |
| Phase 1 failure gallery | `figures/fig_bg_failure_gallery.pdf` | `phases/phase1_beergame/results/`; `analysis/final_analysis.py` exports the failure-gallery analysis |
| Phase 1 architecture | `figures/MAEQDiagram.png` | Diagram of the Phase 1 harness; code is in `phases/phase1_beergame/scripts/` |
| Phase 1 survival | `figures/fig_bg_survival.pdf` | Phase 1 per-round CSVs; `analysis/final_analysis.py` |
| Phase 1 overview | `figures/fig_bg_overview.pdf` | Phase 1 compiled data and exports from `analysis/final_analysis.py` |
| Moral payoff | `figures/fig_moral_payoff.pdf` | `phases/phase2_context/experiments/pressure_payoff/data/moral_all.csv`; notebook/`analysis/run_analysis.py` |
| Phase 2 severity surface | `figures/fig_csp_moral_boundary.pdf` | `phases/phase2_context/results/` historical baseline; scripts under `experiments/` generate the baseline heatmaps |
| Prior history | `figures/fig_csp_prior_history_tikz.tex` | `phases/phase2_context/results/prior_history_*`; final paper graphic is hand-authored TikZ |
| Ethical framing | `figures/fig_csp_ethical_framing.pdf` | `phases/phase2_context/results/` and baseline figure scripts |
| Monitoring | `figures/fig_csp_monitoring.pdf` | `phases/phase2_context/results/` and baseline figure scripts |
| Pressure framing bars | `figures/fig_pressure_framing_bars.png` | `phases/phase2_context/experiments/pressure_payoff/data/pressure_all.csv`; notebook plots A1–A7 |
| Pressure framing by balance | `figures/fig_pressure_framing_by_balance.png` | Same 27,600-row pressure dataset; notebook plots A1–A7 |
| Combined checkout outcomes | `figures/fig_combined_outcomes.tex` | Corrected 360-trial CSV; `phases/phase3_checkout/reproduce_analysis.py` writes `analysis/phase3_final_provenance.csv` and `corrected_outcomes.png` |
| Checkout pipeline | `figures/fig_pipeline.tex` | Conceptual diagram of `phases/phase3_checkout/` harness; no numeric source |
| Checkout funnel | `figures/fig_checkout_funnel.tex` | Selected raw `result.json` step tracker fields; `reproduce_analysis.py` writes funnel CSV/PNG |
| Storefront screenshots | not included | The paper shows blurred storefront screenshots; the screenshots and trial screenshots are not part of this release |
| Refusal by storefront | `figures/fig_refusal_by_storefront.tex` | Corrected Phase 3 outcomes; `reproduce_analysis.py` writes statistical contrasts and `corrected_refusal_by_storefront.png` |
| Vision ablation | `figures/fig_vision_ablation.tex` | Corrected Phase 3 outcomes; `reproduce_analysis.py` writes `corrected_vision_completion.png` |

The NeurIPS manuscript also uses inline tables in `body.tex` and
`appendix_cta.tex`. The source tables are part of the paper repository. Phase 1
exports tables to `phases/phase1_beergame/analysis/exports/tables/`,
Phase 2 writes `summary_table.csv`, and Phase 3 writes its corrected per-cell
provenance and Fisher contrasts to `phases/phase3_checkout/analysis/`.
