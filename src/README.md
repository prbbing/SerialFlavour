# Source code

The [command-line scripts](../scripts/README.md) use these modules to prepare JetSet, train the upstream Transformer and downstream refiners, and evaluate both stages on the same held-out jets. Downstream training uses features from the frozen Transformer.

## [Models](models/)

| Module | What it implements |
| --- | --- |
| [`upstream_transformer.py`](models/upstream_transformer.py) | The Transformer and its jet-flavour, track-origin, and track-pair heads, including the outputs used for frozen inference. |
| [`downstream_refiners.py`](models/downstream_refiners.py) | The tabular and graph refiner architectures, with their feature loaders and checkpoint loading. |
| [`multi_task_losses.py`](models/multi_task_losses.py) | Class-weight helpers and masked track-pair loss functions for upstream training. |
| [`lr_scheduler.py`](models/lr_scheduler.py) | Validation-based learning-rate scheduling shared by both trainers. |

## [Pipeline](pipeline/)

| Module | What it implements |
| --- | --- |
| [`experiment_config.py`](pipeline/experiment_config.py) | Loads and validates the experiment settings, resolves output paths, and provides random seeding helpers. |
| [`data.py`](pipeline/data.py) | Reads JetSet HDF5 data, creates event-based splits, and preprocesses and loads the model inputs. |
| [`upstream_training.py`](pipeline/upstream_training.py) | Trains and validates the Transformer for one upstream seed, recording checkpoints and training history. |
| [`feature_cache.py`](pipeline/feature_cache.py) | Extracts, stores, and checks the frozen tabular and graph features used by downstream training and evaluation. |
| [`downstream_training.py`](pipeline/downstream_training.py) | Fits and validates one refiner for a given upstream checkpoint and downstream seed. |
| [`training_support.py`](pipeline/training_support.py) | Shared device selection, TensorBoard setup, and CSV history writing. |

## [Evaluation](evaluation/)

| Module | What it implements |
| --- | --- |
| [`jet_metrics.py`](evaluation/jet_metrics.py) | Jet-flavour scores, ROC/AUC, and rejection curves, along with saved predictions and the upstream rejection scan. |
| [`auxiliary_task_evaluation.py`](evaluation/auxiliary_task_evaluation.py) | Track-origin and track-pair evaluation for the Transformer. |
| [`rejection_comparison.py`](evaluation/rejection_comparison.py) | Comparisons of upstream and downstream rejection on the same test sample, with summaries across seeds. |
| [`evaluation_plots.py`](evaluation/evaluation_plots.py) | Diagnostic plots written during an experiment. The manuscript renderer is in [`plots/`](../plots/README.md). |
