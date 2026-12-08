# Trained checkpoints

Use these pretrained weights to evaluate the upstream Transformer and downstream refiners on the included JetSet sample. Each bundle contains five upstream seeds and five downstream seeds for every listed refiner and upstream seed.

| Checkpoint bundle | Training allocation | Included refiners |
| --- | --- | --- |
| [3M disjoint 75/25](3m_75_25_disjoint_allocation/) | 1,575,000 upstream training jets and 525,000 separate downstream training jets | DNN-embed, DNN-origin, DNN-pair, DNN-ori-pair, DNN-graph |
| [3M full upstream, 25% reuse](3m_full_upstream_25_percent_reuse/) | 2,100,000 upstream training jets, with 525,000 reused for downstream training | DNN-embed, DNN-ori-pair, DNN-graph |

## Bundle layout

| Path within a bundle | Files |
| --- | --- |
| `upstream/<upstream_seed>/` | Transformer weights (`best_jet.pt`) and training configuration (`config.json`). |
| `downstream/<refiner>/<upstream_seed>/<downstream_seed>/` | Refiner weights (`best_dnn.pt` or `best_graph_refiner.pt`), model description (`model.json`), and feature normalization (`normalization.npz`). |

Pair each refiner with the Transformer from the same bundle and upstream seed. For example, `downstream/DNN-embed/upstream_seed1/downstream_seed1/` uses features from `upstream/upstream_seed1/best_jet.pt`. The bundles preserve the original weights and normalization arrays.

## Evaluate the bundled models

From the repository root, use Python 3.11 or later and install the dependencies if needed. Then choose the evaluation you want to run.

```bash
python -m pip install -r requirements.txt
```

| Example | Command |
| --- | --- |
| 3M disjoint 75/25 | `python tests/test_checkpoint_evaluation.py` |
| 3M full upstream, 25% reuse | `python tests/test_checkpoint_evaluation.py --experiment 3m_full_upstream_25_percent_reuse` |

Both commands run on CPU and pair upstream seeds 1 and 2 with downstream seeds 1 and 2. The disjoint example evaluates all five refiners. The reuse example evaluates DNN-embed and DNN-ori-pair, as selected by the [reuse experiment config](../configs/experiments/3m_full_upstream_25_percent_reuse.json).

The script prints the path to `local/runs/results/post_refine/<experiment>_jetset_y_test/evaluation/`. Look under `upstream_seed1/` or `upstream_seed2/` for per-seed predictions, plots, and metrics. Each upstream seed also has track-origin and track-pair results in `upstream/auxiliary_tasks/`. Rejection comparisons are averaged across downstream seeds inside each upstream seed's refiner folder. The comparison averaged across upstream seeds is in `evaluation/<refiner>/`. Set `POST_REFINE_RUN_ROOT` to change the base directory.

The [included sample](../tests/jetset_y_test.h5) contains 256 simulated ATLAS JetSet jets from the held-out split shared by both allocations. It includes the normalization statistics from each allocation's upstream training split. The reported metrics describe those 256 jets. The HDF5 `source_index` dataset maps sample rows to the original `mc-flavtag-ttbar-medium.h5` rows. [ATLAS JetSet record (CC0 1.0)](https://doi.org/10.7483/OPENDATA.ATLAS.QG8W.TO8P)

For evaluation on the full dataset, follow the [experiment script guide](../scripts/README.md) to prepare the Y-test split and generate frozen features. To compare directly with the original evaluation, verify the regenerated split against the original indices or their hashes. See the [test guide](../tests/README.md) for the automated checks.
