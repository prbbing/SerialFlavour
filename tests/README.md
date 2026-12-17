# Tests

The tests check the model and training code, the experiment pipeline, and evaluation with pretrained checkpoints. Run them from the repository root with Python 3.11 or later.

## Run the tests

```bash
python -m pip install -r requirements.txt
python -m pytest tests
```

The suite runs on CPU with small inputs and the files bundled in this repository. The checkpoint tests use pytest-managed temporary directories for their outputs.

## What each file covers

| File | What it checks |
| --- | --- |
| [test_models.py](test_models.py) | Refiner input features, DNN-graph architecture and inference, and learning-rate scheduling. |
| [test_resume.py](test_resume.py) | Restart equivalence with shuffled batches, atomic writes, and legacy checkpoint reuse. |
| [test_training.py](test_training.py) | Upstream and downstream training entry points, weighted loss, early stopping, and best-checkpoint selection. |
| [test_pipeline.py](test_pipeline.py) | Experiment settings, event-safe JetSet splits, feature cache handling, evaluation metrics, and incomplete seed results. |
| [test_checkpoint_evaluation.py](test_checkpoint_evaluation.py) | End-to-end evaluation for both example allocations, including jet predictions, track-origin and track-pair metrics, and rejection averages across seeds. |
| [jetset_y_test.h5](jetset_y_test.h5) | The 256 held-out JetSet jets and matching upstream normalization statistics used by the checkpoint tests. |

## Run the checkpoint example and keep the results

```bash
python tests/test_checkpoint_evaluation.py
```

The command runs the disjoint 75/25 example and writes predictions, metrics, and plots to `local/runs/results/post_refine/3m_75_25_disjoint_allocation_jetset_y_test/evaluation/`. The [checkpoint guide](../checkpoints/README.md#evaluate-the-bundled-models) shows how to run the reuse example and where to find the seed averages.
