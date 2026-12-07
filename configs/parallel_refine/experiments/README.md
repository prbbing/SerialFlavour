# Experiment configurations

The directories follow the manuscript. They also include configurations for
the existing figures in [the full figure collection](../../../plots/README.md),
including the extended allocations, matched-allocation reuse, and refiner
ablations. Run the commands from the repository root after setting up the
[training environment](../../../README.md#run-a-training-experiment).

## Results

| Manuscript subsection | Configurations | Entrypoint |
| --- | --- | --- |
| Dependence on Training-Data Allocation | [training_data_allocation](training_data_allocation/README.md) | [Allocation sweep](../../../scripts/production/run_experiment1_ex_v2_full.sh), [3M disjoint extension](../../../scripts/production/run_experiment1_ex_v2_disjoint_3m_extension.py), and [supplementary refiners](../../../scripts/production/run_experiment1_ex_v2_refine.py) |
| Reusing the Upstream Training Data | [upstream_data_reuse](upstream_data_reuse/) | [Fixed 100/0 reuse](../../../scripts/production/run_experiment1_ex_v2_reuse_scan.py) and [matched-allocation reuse](../../../scripts/production/run_experiment1_ex_v2_refiner25.py) |
| Improvement across the Loss-Grid Scan | [loss_grid_scan](loss_grid_scan/README.md) | [16-point loss grid](../../../scripts/production/run_experiment3_full.sh) and [pair-statistics ablation](../../../scripts/production/run_experiment1_ex_v2_pair_statistics_ablation.sh) |
| Comparison with Increased Upstream Model Complexity | [upstream_model_complexity](upstream_model_complexity/) | [Transformer width scan](../../../scripts/production/run_experiment2_v2_full.sh) |

## Discussion

| Manuscript subsection | Configurations | Entrypoint |
| --- | --- | --- |
| Potential of Improved Downstream Model Complexity | [downstream_model_complexity](downstream_model_complexity/) contains the three matched-budget Transformer jet-head configurations. DNN-graph uses the [3M disjoint configs](training_data_allocation/) and the wider Transformer baselines use [upstream_model_complexity](upstream_model_complexity/). | [Single-experiment launcher](../../../scripts/run_parallel_refine_experiment.sh) with `PARALLEL_REFINE_CONFIG` set to the selected jet-head JSON, or the [DNN-graph campaign](../../../scripts/production/run_experiment1_ex_v2_graph107_comparison.py) for the graph points |
| Implications for Practical Applications | [training_time](training_time/) contains the 3M Transformer and refiner timing configurations. | [Transformer timings](../../../scripts/production/run_experiment1_ex_v2_transformer_timing.py) and [refiner timings](../../../scripts/production/run_experiment1_ex_v2_refiner_timing.py) |

## Appendix

| Manuscript subsection | Configurations | Entrypoint |
| --- | --- | --- |
| Validation of Multi-Task Training Improvement | [multitask_training](multitask_training/README.md) | [Upstream auxiliary-task ablation](../../../scripts/production/run_upstream_aux_ablation_full.sh) |
| Data Size Scaling | [data_size_scaling](data_size_scaling/) | [Allocation sweep](../../../scripts/production/run_experiment1_ex_v2_full.sh) with `TOTAL_M=1` or `TOTAL_M=5`, the [1M/5M disjoint extension](../../../scripts/production/run_experiment1_ex_v2_disjoint_1m_5m_extension.py), and the [DNN-graph campaign](../../../scripts/production/run_experiment1_ex_v2_graph107_comparison.py) |
| Double the DNN-embed Input Dimension | [3M 75/25 allocation](training_data_allocation/experiment1_ex_v2_p122k_n3m_a075_b025.json) | [Single-experiment launcher](../../../scripts/run_parallel_refine_experiment.sh) includes this recipe. Use the [supplementary refiner launcher](../../../scripts/production/run_experiment1_ex_v2_refine.py) with `--allocation 75 --recipe DNN-embed-double` to run that recipe alone on the frozen Transformer. |

The launchers share the [data](../data/), [Transformer](../parallel/), and
[refiner](../refiner/) components. Experiment JSON filenames, experiment
identities, and artifact paths retain their historical names so they can be
matched to evaluation summaries and figure provenance.
