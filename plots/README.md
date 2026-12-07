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
newlines for the catalog checksums. Source paths and hashes retain the
identities of the recorded inputs. Render reports are generated with the
figures. Figure variants share data
and training configurations where appropriate. The
[batch renderer](scripts/reproduce_figures.py) maps the image filenames to their
individual rendering commands, and [the panel exporter](scripts/export_paper_panels.py)
maps the vector panel folders to the same plotting functions.

| Outputs | Data and experiment |
| --- | --- |
| Allocation scans at 1M, 3M and 5M, including six working points and extended disjoint allocations | Prepared `wp_rejection_summary_*` and `wp_rejection_3m_width_scan_6wp_100_0_to_5_95.json`. Use the [3M allocation configs](../configs/parallel_refine/experiments/training_data_allocation/) or [1M/5M scaling configs](../configs/parallel_refine/experiments/data_size_scaling/), the [base sweep](../scripts/production/allocation_sweep.sh) and the [disjoint extension](../scripts/production/extend_allocations.py) for 3M or `--total-m 1 5`. The latter use each size’s 50/50 Y-test reference. |
| 3M 75/25 rejection and secondary-vertex studies | Prepared `p122_a075_b025_n3m_rejection_*` and `discriminant_*`. Start from the 3M 75/25 EX V2 experiment and the [supplementary recipes](../scripts/production/supplementary_refiners.py). The [pair-statistics ablation](../scripts/production/pair_statistics.sh) supplies DNN-pair and DNN-ori-pair-104 results. The [graph-107 campaign](../scripts/production/compare_graph.py) supplies DNN-graph. |
| Matched-allocation reuse, including the split-upstream variant | Prepared `wp_rejection_3m_width_scan_3wp_light_training_reuse_embed_ori_ver*`. Use the [reuse configs](../configs/parallel_refine/experiments/upstream_data_reuse/). The [matched-subset launcher](../scripts/production/matched_reuse.py) with `--allocation-sweep --stage all` uses A-train from the Transformer at each A/B allocation. |
| Fixed-100/0 reuse, with full-range, light-only, six-working-point and DNN-embed variants | Prepared `wp_rejection_3m_width_scan_*training_reuse_100_0*`. Use the [reuse configs](../configs/parallel_refine/experiments/upstream_data_reuse/). First prepare the 3M 100/0 split and Transformer checkpoint. The [fixed-upstream launcher](../scripts/production/fixed_reuse.py) selects nested A-train subsets. The paper run selects DNN-embed and DNN-ori-pair at 10% intervals. Use `--step 5` to include the intermediate figure points and `--recipe` for other variants. |
| Auxiliary-loss comparisons | Prepared `ori_pair_absolute_rejection_sorted_by_upstream*`. Use the [Experiment 3 grid](../configs/parallel_refine/experiments/loss_grid_scan/) and its [launcher](../scripts/production/loss_grid.sh) for DNN-ori-pair. Use `--all-recipes` for the extended grid or the pair-statistics ablation on the same grid for DNN-ori-pair-104. |
| Parameter-budget comparisons, including portrait and landscape layouts | [Parameter-budget data](data/prepared/light_rejection_3m_parameter_budget_bars.json) contain means, five-seed sample SDs and source hashes. The inputs are the 3M 75/25 refiner runs and 3M 100/0 [Transformer width](../configs/parallel_refine/experiments/upstream_model_complexity/) and [jet-only head](../configs/parallel_refine/experiments/downstream_model_complexity/) runs. The [capacity launcher](../scripts/production/upstream_capacity.sh) selects the jet heads with `--jet-heads`. The [budget renderer](scripts/figures/light_rejection_parameter_budget_bars.py) also accepts `--results-dir` for existing evaluation summaries. |
| Pipeline diagram | [Vector source](data/prepared/pipeline_source.pdf) and [renderer](scripts/statistics_update/pipeline_with_pair_statistics.py). |

The bundled prepared inputs are sufficient to redraw the full figure
collection. To regenerate a payload from new evaluation results, use the
figure script's `--prepare-only` route and keep the saved split manifests,
Y-test predictions, and evaluation summaries. These routes read the
experiment collections under `local/results/` with paper refiner names in
the subdirectories. Source paths in the catalog document the original
inputs and their hashes. Use `--data-dir` to write regenerated payloads to a
separate directory. The [rejection scan exporter](../scripts/export_parallel_rejection.py)
can rebuild upstream curves from saved locked-Y predictions.

## Training-time results

[Per-run measurements](data/benchmarks/training_wall_times.csv) contain the
6 Transformer runs and 15 refiner runs. Group rows by stage, allocation and model
and average `process_wall_seconds / 60` to recover the manuscript times.
`epoch_seconds` records the sum over epochs separately.
The [Transformer](../scripts/production/transformer_timing.py)
and [refiner](../scripts/production/refiner_timing.py)
launchers and their 3M configurations are in the repository.

## Refiner names

Use these names in the configuration, on the command line, and in evaluation
paths. `Parallel` and `Transformer` are upstream baselines. The
[recipe definitions](../src/parallel_refine/config.py) specify the inputs.

| Refiner | Inputs or variant |
| --- | --- |
| DNN-embed | Frozen jet embedding |
| DNN-embed-double | Two copies of the jet embedding |
| DNN-origin | Jet embedding and pooled origin predictions |
| DNN-pair | Pair readout with three pair statistics |
| DNN-ori-pair | Origin and pair readouts, 107 inputs at 122k |
| DNN-graph | One graph layer and three pair statistics |
| DNN-pair-no-statistics | Pair readout without the three statistics |
| DNN-ori-pair-104 | Origin and pair readouts, 104 inputs at 122k |
| DNN-graph-104 | One graph layer with 48 hidden channels and no pair statistics |
| DNN-graph-2layer | Two graph layers with the default width |
| DNN-graph-2layer-32d | Two graph layers with 32 hidden channels |
| DNN-graph-1layer | One graph layer with the default width |
| DNN-graph-2layer-jet | Two graph layers and the frozen jet posterior |
| DNN-graph-mask | Valid-track mask as the node input |
| DNN-graph-origin | Origin probabilities as node inputs |
| DNN-aux | Auxiliary readouts |
| DNN-jet-aux | Frozen jet posterior and auxiliary readouts |
| DNN-jet-embed-aux | Frozen jet posterior, jet embedding, and auxiliary readouts |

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
