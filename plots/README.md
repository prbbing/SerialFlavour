# Manuscript figures

Open the [figure notebook](paper_figures.ipynb) to view the seven figures in manuscript order. It redraws six plots from the bundled data and displays the supplied pipeline schematic. Set `RENDER_FROM_DATA = False` to display the seven supplied PNGs. Redrawing the plots requires only the bundled plotting data.

| Path | What it contains |
| --- | --- |
| [`figure/`](figure/) | The seven manuscript figures as PNGs, including the pipeline schematic. |
| [`data/`](data/) | Six JSON files with the numerical values used in the plots. Allocation values are percentages, dataset sizes are in millions of jets, and `null` marks an unmeasured allocation point. |
| [`scripts/`](scripts/) | The [PNG renderer](scripts/reproduce_figures.py), drawing functions by topic, and [shared styling](scripts/figure_style.py). The notebook uses the same renderer. |

## Render PNGs from the command line

Run the following commands from the repository root to install the plotting dependencies and render the figures.

```bash
python -m pip install numpy matplotlib
python plots/scripts/reproduce_figures.py --output-dir local/figures
```

The command redraws the numerical plots and copies the pipeline schematic. To render a single figure, pass its filename without `.png` to `--figure`. For the training data reuse figure, use `--figure training_data_reuse`.

## Find a figure and its data

| Figure | PNG | Plot data |
| --- | --- | --- |
| 1. Post-refinement pipeline | [View](figure/pipeline.png) | |
| 2. Data allocation at 3M jets | [View](figure/data_allocation_3m.png) | [Rejection and upstream fits at six working points](data/data_allocation_3m.json) |
| 3. Light-jet rejection at 75/25 | [View](figure/light_jet_rejection_75_25.png) | [Efficiency, rejection, and ratios to the upstream Transformer](data/light_jet_rejection_75_25.json) |
| 4. Reuse of upstream training data | [View](figure/training_data_reuse.png) | [DNN-embed and DNN-ori-pair results for disjoint and reused samples](data/training_data_reuse.json) |
| 5. Auxiliary-loss weights | [View](figure/auxiliary_loss_weights.png) | [Rejection for 16 combinations of origin and pair loss weights](data/auxiliary_loss_weights.json) |
| 6. Light-jet rejection by model size | [View](figure/light_jet_rejection_by_model_size.png) | [Rejection and sample standard deviations at comparable parameter counts](data/light_jet_rejection_by_model_size.json) |
| 7. Data allocation at 1M and 5M jets | [View](figure/data_allocation_1m_5m.png) | [Appendix allocation scans and upstream fits at six working points](data/data_allocation_1m_5m.json) |
