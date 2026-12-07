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

## Figure inputs and experiment families

The [catalog](data/prepared/catalog.json) records the prepared JSON file, its
checksum, and the source inputs used by each plot. Prepared JSON files use LF
newlines for the catalog checksums. Render reports preserve the original
input hashes from the published render runs. Figure variants share data
and training configurations where appropriate. The
[batch renderer](scripts/reproduce_figures.py) maps the image filenames to their
individual rendering commands, and [the panel exporter](scripts/export_paper_panels.py)
maps the vector panel folders to the same plotting functions.

| Outputs | Data and experiment |
| --- | --- |
| Allocation scans at 1M, 3M and 5M, including six working points and extended disjoint allocations | Prepared `wp_rejection_summary_*` and `wp_rejection_3m_width_scan_6wp_100_0_to_5_95.json`. Use [EX V2 configs](../configs/parallel_refine/experiments/experiment1_ex_v2/), the [base sweep](../scripts/production/run_experiment1_ex_v2_full.sh) and the [3M](../scripts/production/run_experiment1_ex_v2_disjoint_3m_extension.py) or [1M/5M](../scripts/production/run_experiment1_ex_v2_disjoint_1m_5m_extension.py) extension. The latter use each size’s 50/50 Y-test reference. |
| 3M 75/25 rejection and secondary-vertex studies | Prepared `p122_a075_b025_*` and `discriminant_*`. Start from the 3M 75/25 EX V2 experiment and the [supplementary recipes](../scripts/production/run_experiment1_ex_v2_refine.py). The [pair-statistics ablation](../scripts/production/run_experiment1_ex_v2_pair_statistics_ablation.sh) supplies DNN-pair-99 and DNN-ori-pair-104 results. The [graph-107 campaign](../scripts/production/run_experiment1_ex_v2_graph107_comparison.py) supplies DNN-graph-107. |
| Matched-allocation reuse, including the split-upstream variant | Prepared `wp_rejection_3m_width_scan_3wp_light_training_reuse_embed_ori_ver*`. The [matched-subset launcher](../scripts/production/run_experiment1_ex_v2_refiner25.py) uses A-train from the Transformer at each A/B allocation. |
| Fixed-100/0 reuse, with full-range, light-only, six-working-point and DNN-embed variants | Prepared `wp_rejection_3m_width_scan_*training_reuse_100_0*`. First prepare the 3M 100/0 split and Transformer checkpoint. The [fixed-upstream launcher](../scripts/production/run_experiment1_ex_v2_reuse_scan.py) selects nested A-train subsets. Use `--recipe F1_embed` for the DNN-embed sweep. |
| Auxiliary-loss comparisons | Prepared `parallel_f3_absolute_rejection_sorted_by_upstream*`. Use the [Experiment 3 grid](../configs/parallel_refine/experiments/experiment3/) and its [launcher](../scripts/production/run_experiment3_full.sh), as well as the pair-statistics ablation on the same grid for DNN-ori-pair-104. |
| Parameter-budget comparisons, including portrait and landscape layouts | [Parameter-budget data](data/prepared/light_rejection_3m_parameter_budget_bars.json) contain means, five-seed sample SDs and source hashes. The inputs are the 3M 75/25 refiner runs and 3M 100/0 [Transformer width](../configs/parallel_refine/experiments/experiment2_v2/) and [jet-only head](../configs/parallel_refine/experiments/experiment2_jet_head_v2/) runs. The [budget renderer](scripts/figures/light_rejection_parameter_budget_bars.py) also accepts `--results-dir` for existing evaluation summaries. |
| Pipeline diagram | [Vector source](data/prepared/pipeline_source.pdf) and [renderer](scripts/statistics_update/pipeline_with_pair_statistics.py). |

The main training entry points produce evaluation artifacts under their study
directories. Hold onto the saved split manifests and Y-test prediction files
when regenerating the prepared results. For individual figures that support
`--prepare-only`, arrange existing evaluation and analysis artifacts under the
`local/results/` paths recorded by that figure’s sources. Use `--data-dir` to
write revised prepared inputs independently of the bundled dataset. Upstream
rejection curves can be exported from saved locked-Y predictions using
[the rejection scan exporter](../scripts/export_parallel_rejection.py).

## Training-time results

[Per-run measurements](data/benchmarks/training_wall_times.csv) contain the
6 Transformer runs and 15 refiner runs. Group rows by stage, allocation and model
and average `process_wall_seconds / 60` to recover the manuscript times.
`epoch_seconds` records the sum over epochs separately.
The [Transformer](../scripts/production/run_experiment1_ex_v2_transformer_timing.py)
and [refiner](../scripts/production/run_experiment1_ex_v2_refiner_timing.py)
launchers and their 3M configurations are in the repository.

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
python scripts/statistics_update/rejection_3m_own_f1_f2_f3_with_pair_99.py --plot-only --output-dir rendered
python scripts/figures/upstream_f3_sorted.py --plot-only --output-dir rendered
python scripts/statistics_update/overlay_3m_width_scan_training_reuse_light_ori_pair_10pct.py --plot-only --output-dir rendered
python scripts/statistics_update/discriminant_vs_vertices_with_pair_and_jet_fractions.py --plot-only --output-dir rendered
python scripts/statistics_update/overlay_1m_5m_six_working_points_with_pair_99.py --plot-only --output-dir rendered
```

The rejection-curves script produces a 2×2 layout with the same numerical data
as the 1×4 paper PNG. The pipeline and the 1×4 paper layout are available as PNGs
in `figure/`.
