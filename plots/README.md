# SerialFlavour figures

`figure/` contains the publication graphics, related comparisons, and
individual PDF panels and legends. Run the following commands from the
repository root to check the catalogued data and rebuild the image collection
from the bundled inputs.

```bash
python -m pip install numpy pandas matplotlib
python plots/scripts/reproduce_figures.py --check
python plots/scripts/reproduce_figures.py --output-dir rendered
```

The output mirrors `figure/`. The default command copies the published pipeline
PNG. To rasterize the paper’s vector source, install `pymupdf` and pass
`--render-pipeline`.
Matplotlib, font, and PDF metadata versions can change the serialized output.
The two 1×4 rejection snapshots use the same prepared curves and use the
shared four-panel layout when rendered by the batch command.
The plotted values come from the prepared files and the published images
remain in `figure/`.

## Figure inputs

The [catalog](data/prepared/catalog.json) records the numerical input and
original sources for each plot. The [batch renderer](scripts/reproduce_figures.py)
maps image filenames to their drawing commands. For new training runs, see the
[two training examples](../configs/parallel_refine/experiments/README.md).
The prepared results include historical comparisons across allocations, dataset
sizes, auxiliary-loss weights, and model sizes.

Use the bundled inputs with `--plot-only` to redraw an individual figure.
The historical `--prepare-only` routes read the experiment results recorded
in the catalog under `local/results/`. Use `--data-dir` to save the new payload
to a separate directory.

## Training-time results

[Per-run measurements](data/benchmarks/training_wall_times.csv) contain the
6 Transformer runs and 15 refiner runs. Group rows by stage, allocation and model
and average `process_wall_seconds / 60` to recover the manuscript times.
`epoch_seconds` records the sum over epochs separately.

## Refiner names

Use these names in the configuration, on the command line, and in evaluation
paths. `Parallel` and `Transformer` are upstream baselines. The
[recipe definitions](../src/parallel_refine/config.py) specify the inputs.

| Refiner | Inputs |
| --- | --- |
| DNN-embed | Frozen jet embedding |
| DNN-origin | Jet embedding and pooled origin predictions |
| DNN-pair | Pair readout with three pair statistics |
| DNN-ori-pair | Origin and pair readouts, 107 inputs at 122k |
| DNN-graph | One graph layer and three pair statistics |

## View the figures in Jupyter

Open [`paper_figures.ipynb`](paper_figures.ipynb) from the repository root or
`plots/` and run all cells to display its seven selected PNGs. Set `RENDER_FROM_DATA = True` in the setup cell to redraw Figures 2 and
4–7 from the prepared results. Figures 1 and 3 use the bundled PNGs, including
the paper's 1×4 layout for Figure 3.

## Export individual vector panels and legends

Run from `plots/` with Python 3.11 or later and the dependencies in
`../requirements.txt`.

```sh
python scripts/export_paper_panels.py
```

The experimental figures in `figure/refactor/` are redrawn from the prepared
numerical results. The PDFs are written to `figure/paper_panels/`, with one folder
per source image stem. Each folder contains one PDF per panel and a single `legend.pdf`
with all legend rows in their original order. Use `--figure STEM` to export a
single figure.

## Redraw the experimental figures as PNGs

```sh
python scripts/statistics_update/overlay_3m_width_scan_six_working_points_with_pair_99.py --plot-only --output-dir rendered
python scripts/statistics_update/rejection_3m_refiner_comparison_with_pair.py --plot-only --output-dir rendered
python scripts/figures/auxiliary_loss_ori_pair.py --plot-only --output-dir rendered
python scripts/statistics_update/overlay_3m_width_scan_training_reuse_light_ori_pair_10pct.py --plot-only --output-dir rendered
python scripts/statistics_update/discriminant_vs_vertices_with_pair_and_jet_fractions.py --plot-only --output-dir rendered
python scripts/statistics_update/overlay_1m_5m_six_working_points_with_pair_99.py --plot-only --output-dir rendered
```

The rejection-curves script produces a 2×2 layout with the same numerical data
as the 1×4 paper PNG. The pipeline and the 1×4 paper layout are available as PNGs
in `figure/`.
