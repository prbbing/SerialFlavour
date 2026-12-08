# Experiment scripts

Use [`run_post_refine_experiment.sh`](run_post_refine_experiment.sh) to run an experiment from JetSet preparation through training, held-out evaluation, and seed aggregation. Follow the [repository setup](../README.md#run-a-training-experiment) to install the dependencies and point the launcher at the input HDF5 file.

From the repository root, preview the default 3M disjoint experiment and then run it.

```bash
bash scripts/run_post_refine_experiment.sh --dry-run
bash scripts/run_post_refine_experiment.sh
```

The preview prints the selected configuration, split sizes, seeds, recipes, and paths without starting any jobs. Set `POST_REFINE_EXPERIMENT_CONFIG` to the path of the [reuse example](../configs/experiments/3m_full_upstream_25_percent_reuse.json) to run that allocation.

Set `GPU_SLOTS="0 1"` to assign independent jobs to two GPUs. The launcher writes one log per job under `logs/` in the experiment output directory.

## Run one stage at a time

Each script takes `--config` with the path to an [experiment JSON](../configs/README.md). The launcher generates frozen features for B-train and B-val before refiner training, then generates Y-test features before evaluating the models.

| Script | What it does |
| --- | --- |
| [`prepare_data.py`](prepare_data.py) | Creates event-based split indices from JetSet. Add `--build-processed-caches` to also preprocess the model inputs. |
| [`train_upstream.py`](train_upstream.py) | Trains the Transformer on A-train and selects the training checkpoint using validation on A-val. |
| [`generate_cache.py`](generate_cache.py) | Loads the frozen Transformer checkpoint and stores features. Use `--split b_train --split b_val` before refiner training and `--split y_test` before evaluation. |
| [`train_downstream.py`](train_downstream.py) | Fits refiners using the frozen B-train features and selects their checkpoints using B-val. |
| [`evaluate.py`](evaluate.py) | Scores both stages on the same Y-test jets and writes predictions, jet metrics, and rejection comparisons. By default it also reports Transformer track-origin and track-pair quality. |

Use `--help` on a script to see its options. For example, after a full run you can repeat the upstream evaluation for seed 1 using the saved Y-test cache.

```bash
python scripts/evaluate.py --config configs/experiments/3m_75_25_disjoint_allocation.json --model upstream --seed 1
```

When evaluating seeds in separate invocations, use `evaluate.py --aggregate-upstream-seeds` with the same config after all per-seed results are available to write the cross-seed rejection summaries.
