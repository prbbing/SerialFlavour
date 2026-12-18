# Experiment scripts

The 10M launcher sets `--downstream-workers 5`. Each GPU runs up to five concurrent training processes for the same experiment, upstream seed and refiner. Each seed retains its own checkpoint and log. The slot is released after all members exit. Other launchers default to one downstream worker per GPU.

Use [`run_post_refine_experiment.sh`](run_post_refine_experiment.sh) to run an experiment from JetSet preparation through training, held-out evaluation, and seed aggregation. Follow the [repository setup](../README.md#run-a-training-experiment) to install the dependencies and point the launcher at the input HDF5 file.

From the repository root, preview the default 3M disjoint experiment and then run it.

```bash
bash scripts/run_post_refine_experiment.sh --dry-run
bash scripts/run_post_refine_experiment.sh
```

The preview prints the selected configuration, split sizes, seeds, recipes, and paths without starting any jobs. Set `POST_REFINE_EXPERIMENT_CONFIG` to the path of the [reuse example](../configs/experiments/3m_full_upstream_25_percent_reuse.json) to run that allocation.

The shell launcher forwards its arguments to [run_experiment.py](run_experiment.py).
Pass a JSON file, a directory, or repeat `--config`. Selected parent runs precede frozen children. The runner does not add missing parents. See the [experiment catalog](../configs/experiments/README.md).

```bash
python scripts/run_experiment.py --config configs/experiments/model_capacity --gpus 0 1 --dry-run
```

Configurations run sequentially by default. Use `--shared-queue` to let ready jobs from any selected configuration take a free GPU slot. The 10M launcher enables this option. Each frozen feature job waits for its corresponding upstream seed. Data preparation can overlap across configurations, increasing peak memory and cache usage.

Failed dependencies block their consumers. Independent jobs continue and the command exits nonzero after reporting failures. Each experiment writes `logs/status.json`. Finished training jobs use the trainers’ completion markers. On restart the runner checks the model, its parent checkpoint, and the saved evaluations. Each downstream training job runs one seed. Evaluation batches missing downstream seeds for each recipe, then rebuilds missing or stale means. A failed recipe blocks its own aggregate. Repeating a complete configuration skips data preparation. Repeat the same command to resume after the most recent completed epoch. Before the first checkpoint, the launcher archives its own partial directory under `interrupted/` and starts that model again. It preserves unrecognized partial directories.

The Transformer and refiners atomically replace `last.pt`, `last_dnn.pt` or `last_graph_refiner.pt` after each epoch. These files include AdamW, scheduler, validation history and random generator states. Restart with the same configuration, splits, parent weights, feature caches or equivalent regenerated inputs, and device type. The trainer rejects mismatches. After validation exports and `run_manifest.json` are written, the last checkpoint shrinks to plain weights. Interruptions during export replay finalization without another training epoch. Older launchers assume every last checkpoint means completion, so use this version for unfinished runs.

Periodic Transformer weight snapshots are disabled by default. Set `upstream.training.checkpoint_interval` to a positive integer to keep them. A legacy run with the former default retains its original configuration. To reuse archived best weights without a completion marker, select `downstream-only` or configure `upstream_from`. Training downstream still requires the parent configuration and split manifest. For the compact public bundles, use the [checkpoint evaluation instructions](../checkpoints/README.md).

The default mode trains both stages when B is nonempty, trains just the upstream when B is empty, and uses a frozen parent when configured. Select `--mode upstream-only`, `downstream-only`, or `evaluate-only` for a partial run. The latter two require existing models. Evaluation still prepares inputs from JetSet. Use a new experiment name for a changed configuration.

The runner reserves each output with `.runner.lock`. The OS releases the file lock when the launcher exits. After a forced kill, check for orphaned trainers before restarting. Avoid running individual stages against the same outputs concurrently. Cache stages retry once by default. Set `--cache-retries` and `--min-free-gib` as needed. The default free-space threshold is zero. The runner releases private processed splits and per-seed frozen and graph caches after the final consumer finishes. A final cleanup covers failed tasks. Split manifests, indices, logs, model outputs, pre-existing caches and custom cache roots are retained. Use `--keep-cache` to retain private caches. See [timing](timing/README.md) for optional measurements.

Set `GPU_SLOTS="0 1"` to assign independent jobs to two GPUs. The launcher writes one log per job under `logs/` in the experiment output directory.

## Run one stage at a time

Each script takes `--config` with the path to an [experiment JSON](../configs/README.md). Refiner training depends only on the B caches. Evaluation uses held-out Y features and the required completed models.

| Script | What it does |
| --- | --- |
| [`prepare_data.py`](prepare_data.py) | Creates event-based split indices from JetSet. Add `--build-processed-caches` to also preprocess the model inputs. |
| [`train_upstream.py`](train_upstream.py) | Trains the Transformer on A-train and selects the training checkpoint using validation on A-val. |
| [`generate_cache.py`](generate_cache.py) | Loads the frozen Transformer checkpoint and stores features. Use `--split b_train --split b_val` before refiner training and `--split y_test` before evaluation. |
| [`train_downstream.py`](train_downstream.py) | Fits refiners using the frozen B-train features and selects their checkpoints using B-val. |
| [`evaluate.py`](evaluate.py) | Scores both stages on the same Y-test jets and writes predictions, jet metrics, and rejection comparisons. By default it also reports Transformer track-origin and track-pair quality. |

Use `--help` on a script to see its options. For example, after a full run with `--keep-cache` you can repeat the upstream evaluation for seed 1 using the saved Y-test cache.

```bash
python scripts/evaluate.py --config configs/experiments/3m_75_25_disjoint_allocation.json --model upstream --seed 1
```

When evaluating seeds in separate invocations, use `evaluate.py --aggregate-upstream-seeds` with the same config after all per-seed results are available to write the cross-seed rejection summaries.
