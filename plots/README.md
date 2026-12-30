# Manuscript figures

The [figure directory](figure/) contains all eight figures from the main text and appendix. The [notebook](paper_figures.ipynb) displays all eight in manuscript order. Set `RENDER_FROM_DATA = False` to view the supplied PNGs without redrawing them.

| Path | What it contains |
| --- | --- |
| [`figure/`](figure/) | Eight pairs of PNG and PDF files, including the supplied pipeline schematic. |
| [`data/`](data/) | Seven JSON files with the plotted values. Allocations are percentages, dataset sizes are in millions of jets, and `null` marks an unmeasured point. |
| [`scripts/`](scripts/) | The [renderer](scripts/reproduce_figures.py), drawing functions by topic, and [shared styling](scripts/figure_style.py). |

## Edit figure appearance

Keep measurements, model IDs and working points in the JSON files. Edit
`scripts/figure_style.py` for model names, colours, markers, drawing priority,
reference lines and dataset line styles. `ALLOCATION_STEP` sets the spacing
between adjacent markers as a fraction of a five-percentage-point interval.
The allocation and reuse scripts define the horizontal order independently
of the marker drawing priority. Axis limits and panel titles are set by the
renderers. Visual changes do not require editing the measurements.

## Render PNG and PDF files

Run these commands from the repository root. The renderer draws seven plots from the bundled data and copies both pipeline files.

```bash
python -m pip install numpy matplotlib
python plots/scripts/reproduce_figures.py --output-dir local/rendered_figures
```

To render a single pair, add `--figure` followed by the filename without its extension, for example `--figure training_data_reuse_1m_5m`.

## Run a plotting script directly

Run any script below in your editor or from the command line. Each script reads its own JSON data and uses `figure_style.py` for shared styling and export settings. The batch renderer is optional. By default it **overwrites the corresponding PNG and PDF files** in `plots/figure/`, regardless of the working directory. For a preview, specify a separate output directory.

| Script | Figures |
| --- | --- |
| [data_allocation.py](scripts/data_allocation.py) | 2 and 7 |
| [light_jet_rejection.py](scripts/light_jet_rejection.py) | 3 |
| [training_data_reuse.py](scripts/training_data_reuse.py) | 4 and 8 |
| [auxiliary_loss_weights.py](scripts/auxiliary_loss_weights.py) | 5 |
| [model_capacity.py](scripts/model_capacity.py) | 6 |

For example, preview only Figure 2 from the repository root.

```bash
python plots/scripts/data_allocation.py --figure data_allocation_3m --output-dir local/rendered_figures
```

## Find a figure and its data

| Figure | Files | Plot data |
| --- | --- | --- |
| 1. Post-refinement pipeline | [PNG](figure/pipeline.png) / [PDF](figure/pipeline.pdf) | |
| 2. Data allocation at 3M jets | [PNG](figure/data_allocation_3m.png) / [PDF](figure/data_allocation_3m.pdf) | [Rejection at six working points](data/data_allocation_3m.json) |
| 3. Light-jet rejection at 75/25 | [PNG](figure/light_jet_rejection_75_25.png) / [PDF](figure/light_jet_rejection_75_25.pdf) | [Efficiency, rejection, and ratios to the upstream Transformer](data/light_jet_rejection_75_25.json) |
| 4. Reuse of upstream training data | [PNG](figure/training_data_reuse.png) / [PDF](figure/training_data_reuse.pdf) | [DNN-ori-pair results for disjoint and reused samples](data/training_data_reuse.json) |
| 5. Auxiliary-loss weights | [PNG](figure/auxiliary_loss_weights.png) / [PDF](figure/auxiliary_loss_weights.pdf) | [Rejection for 16 combinations of origin and pair loss weights](data/auxiliary_loss_weights.json) |
| 6. Light-jet rejection by model size | [PNG](figure/light_jet_rejection_by_model_size.png) / [PDF](figure/light_jet_rejection_by_model_size.pdf) | [Rejection and sample standard deviations at comparable parameter counts](data/light_jet_rejection_by_model_size.json) |
| 7. Data allocation at 1M and 5M jets | [PNG](figure/data_allocation_1m_5m.png) / [PDF](figure/data_allocation_1m_5m.pdf) | [Appendix allocation scans at six working points](data/data_allocation_1m_5m.json) |
| 8. Training data reuse at 1M and 5M jets | [PNG](figure/training_data_reuse_1m_5m.png) / [PDF](figure/training_data_reuse_1m_5m.pdf) | [Transformer and DNN-ori-pair results for both training protocols](data/training_data_reuse_1m_5m.json) |
