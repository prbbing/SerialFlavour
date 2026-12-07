# Experiment configurations

The directories follow the manuscript. They also include configurations for
the existing figures in [the full figure collection](../../../plots/README.md),
including the extended allocations, matched-allocation reuse, and refiner
ablations. Run the commands from the repository root after setting up the
[training environment](../../../README.md#run-a-training-experiment).

## Results

| Manuscript subsection | Configurations | Entrypoint |
| --- | --- | --- |
| Dependence on Training-Data Allocation | [training_data_allocation](training_data_allocation/README.md) | [Allocation sweep](../../../scripts/production/allocation_sweep.sh), [3M disjoint extension](../../../scripts/production/extend_allocations.py), and [supplementary refiners](../../../scripts/production/supplementary_refiners.py). Add DNN-pair with [the pair-statistics launcher](../../../scripts/production/pair_statistics.sh) using `TOTAL_M=3` and `--pair-only`. |
| Reusing the Upstream Training Data | [upstream_data_reuse](upstream_data_reuse/) | [Fixed 100/0 reuse](../../../scripts/production/fixed_reuse.py) defaults to DNN-embed and DNN-ori-pair, 10% to 100% by 10. Use `--step 5` for the extended grid. Use [matched-allocation reuse](../../../scripts/production/matched_reuse.py) with `--allocation-sweep --stage all` for the matched A-train samples. |
| Improvement across the Loss-Grid Scan | [loss_grid_scan](loss_grid_scan/README.md) | [16-point loss grid](../../../scripts/production/loss_grid.sh) defaults to DNN-ori-pair. Use `--all-recipes` for supplementary variants or run the [pair-statistics ablation](../../../scripts/production/pair_statistics.sh) for DNN-ori-pair-104. |
| Comparison with Increased Upstream Model Complexity | [upstream_model_complexity](upstream_model_complexity/) | [Transformer width scan](../../../scripts/production/upstream_capacity.sh) |

## Discussion

| Manuscript subsection | Configurations | Entrypoint |
| --- | --- | --- |
| Potential of Improved Downstream Model Complexity | [downstream_model_complexity](downstream_model_complexity/) contains the three matched-budget Transformer jet-head configurations. DNN-graph uses the [3M disjoint configs](training_data_allocation/) and the wider Transformer baselines use [upstream_model_complexity](upstream_model_complexity/). | [Capacity launcher](../../../scripts/production/upstream_capacity.sh) with `--jet-heads` for all three matched-budget Transformers. Use [DNN-graph](../../../scripts/production/compare_graph.py) with `--group disjoint --b-percent 25` for the downstream 75/25 point. |
| Implications for Practical Applications | [training_time](training_time/) contains the 3M Transformer and refiner timing configurations. | [Transformer timings](../../../scripts/production/transformer_timing.py) and [refiner timings](../../../scripts/production/refiner_timing.py) |

## Appendix

| Manuscript subsection | Configurations | Entrypoint |
| --- | --- | --- |
| Validation of Multi-Task Training Improvement | [multitask_training](multitask_training/README.md) | [Upstream auxiliary-task ablation](../../../scripts/production/multitask_ablation.sh) with `--include-baseline` for all four conditions in the appendix table. |
| Data Size Scaling | [data_size_scaling](data_size_scaling/) | [Allocation sweep](../../../scripts/production/allocation_sweep.sh) with `TOTAL_M=1` or `TOTAL_M=5`, the [disjoint extension](../../../scripts/production/extend_allocations.py) with `--total-m 1 5`, and the [DNN-graph campaign](../../../scripts/production/compare_graph.py) |
| Double the DNN-embed Input Dimension | [3M 75/25 allocation](training_data_allocation/experiment1_ex_v2_p122k_n3m_a075_b025.json) | [Single-experiment launcher](../../../scripts/run_parallel_refine_experiment.sh) includes this recipe. Use the [supplementary refiner launcher](../../../scripts/production/supplementary_refiners.py) with `--allocation 75 --recipe DNN-embed-double` to run that recipe alone on the frozen Transformer. |

## Shared inputs and output scope

- Build the disjoint 3M 100/0 Transformer once. The fixed-reuse launcher
  uses that frozen checkpoint. Matched-allocation reuse instead uses the
  checkpoint and A-train sample of each disjoint allocation.
- The baseline allocation sweep covers 100/0 through 50/50. The 3M and
  1M/5M disjoint extensions cover 45/55 through 5/95 with their recorded
  Y-test references. The DNN-graph launcher selects disjoint or fixed-reuse
  runs via the protocol and B fraction.
- The width, jet-head, and multi-task runs save per-seed Transformer
  evaluation and rejection scans. Refiner jobs also write their normal
  locked-Y seed aggregates. The timing launchers record wall-clock and
  resource summaries independently of the physics evaluation.
- Run the selected launcher with `--dry-run` to inspect the config paths,
  fractions and queue without starting a GPU job.

The launchers share the [data](../data/), [Transformer](../parallel/), and
[refiner](../refiner/) components. Experiment JSON filenames, experiment
identities, and artifact directory conventions identify each study in the
saved evaluation summaries. Refiner subdirectories use the paper names.
