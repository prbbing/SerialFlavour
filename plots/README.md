# SerialFlavour paper figures

`figure/` contains the current paper figures and the additional comparisons
from the statistics update. The table gives the PNG in this repository for each
figure in the manuscript.

| Paper figure | Current PNG in `figure/` |
| --- | --- |
| 1. Pipeline | `pipeline.png` |
| 2. 3M allocation scan | `wp_rejection_3m_width_scan_6wp_with_pair_99.png` |
| 3. 75/25 rejection curves | `serialflavour-rejection-1x4.png` |
| 4. Auxiliary loss-weight scan | `rejection_aux_weights_ori_ver.png` |
| 5. Training-data reuse | `wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_full_range_ori_pair_10pct.png` |
| 6. Secondary-vertex discriminants | `discriminant_vs_vertices_3m_75_25_with_pair_and_jet_fractions.png` |
| 7. 1M and 5M allocation scans | `wp_rejection_1m_5m_6wp_with_pair_99.png` |

Figure 4 uses DNN-ori-pair-107 (`F3_embed_aux`). The statistics-update PNG
previously named `rejection_aux_weights_ori_ver_with_pair_99.png` was an identical
copy of that figure.

`data/prepared/catalog.json` records the numerical inputs and their provenance.
Some earlier prepared inputs are used to assemble the updated figures.
`data/render_reports/` contains the input and output checksums for the renders.
The statistics-update drawing scripts are in `scripts/statistics_update/`.

## Refiner names in the legends

Use the experiment recipe ID to find the refiner in the experiment configuration
or its evaluation outputs. The prepared plotting data use the model IDs shown
in the middle column.

| Paper legend | Plotting model ID | Experiment recipe ID |
| --- | --- | --- |
| DNN-embed | `F1` | `F1_embed` |
| DNN-origin | `F2_origin` | `F2_origin` |
| DNN-pair | `DNN-pair-99` | `DNN-pair-99` |
| DNN-ori-pair | `F3` | `F3_embed_aux` (107 inputs) |
| DNN-graph | `DNN-graph-107` | `DNN-graph-107` |

The plotting code also defines labels for comparison variants.

| Comparison legend | Plotting model ID | Experiment recipe ID |
| --- | --- | --- |
| DNN-pair-no-statistics | `F2_vertex` | `F2_vertex` |
| DNN-ori-pair-104 | `F3_embed_aux_104` | `F3_embed_aux_104` |
| DNN-graph-104 | `FG1_48d` | `FG1_48d` |
| DNN-graph-2layer | `FG2` | `FG2` |
| DNN-graph-2layer_small | `FG2_32d` | `FG2_32d` |

`Parallel` and `Transformer` labels refer to upstream baselines. See the
[plotting label map](scripts/pipeline_common.py) and
[experiment recipe definitions](../src/parallel_refine/config.py).

## View the figures in Jupyter

Open [`paper_figures.ipynb`](paper_figures.ipynb) from the repository root or
`plots/` and run all cells to display the current paper PNGs in manuscript
order. Set `RENDER_FROM_DATA = True` in the setup cell to redraw Figures 2 and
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
python scripts/statistics_update/rejection_3m_own_f1_f2_f3_with_pair_99.py --plot-only --output-dir rendered
python scripts/figures/upstream_f3_sorted.py --plot-only --output-dir rendered
python scripts/statistics_update/overlay_3m_width_scan_training_reuse_light_ori_pair_10pct.py --plot-only --output-dir rendered
python scripts/statistics_update/discriminant_vs_vertices_with_pair_and_jet_fractions.py --plot-only --output-dir rendered
python scripts/statistics_update/overlay_1m_5m_six_working_points_with_pair_99.py --plot-only --output-dir rendered
```

The rejection-curves script produces a 2×2 layout with the same numerical data
as the 1×4 paper PNG. The pipeline and the 1×4 paper layout are available as PNGs
in `figure/`.
