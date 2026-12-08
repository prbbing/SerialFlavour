# Trained checkpoints

Each bundle contains five Transformer seeds and five downstream seeds for
every Transformer and listed refiner.

| Checkpoint bundle | Training allocation | Refiners |
| --- | --- | --- |
| [3M disjoint 75/25](3m_75_25_disjoint_allocation/) | 1,575,000 upstream jets and 525,000 separate downstream jets | DNN-embed, DNN-origin, DNN-pair, DNN-ori-pair, DNN-graph |
| [3M full upstream, 25% reuse](3m_full_upstream_25_percent_reuse/) | 2,100,000 upstream jets, with 525,000 reused for downstream training | DNN-embed, DNN-ori-pair, DNN-graph |

The [experiment configurations](../configs/README.md) describe both
allocations. The reuse bundle includes DNN-graph alongside the two refiners
selected by the example config, DNN-embed and DNN-ori-pair.

| Path within a bundle | Files needed to load a model |
| --- | --- |
| `upstream/<upstream seed>/` | `best_jet.pt` and the Transformer `config.json` |
| `downstream/<refiner>/<upstream seed>/<downstream seed>/` | `best_dnn.pt` or `best_graph_refiner.pt`, `model.json`, and `normalization.npz` |

For example, `downstream/DNN-embed/upstream_seed1/downstream_seed1/` was
trained on frozen features from `upstream/upstream_seed1/best_jet.pt`
in the same bundle. Pair each refiner with the Transformer named by its
upstream seed.

The weights and normalization files are byte-for-byte copies of the training
artifacts. The model descriptions use the current names and omit paths from
the original training machine.

Held-out JetSet evaluation also requires split indices and frozen features.
The [experiment scripts](../scripts/README.md) describe how to prepare splits
and generate Y-test features. Exact comparison with the original evaluation
requires checking the regenerated split against the original indices or hashes.

## Evaluate the bundled models

Install the dependencies from the repository root, then run the example.

```bash
python -m pip install -r requirements.txt
python tests/test_checkpoint_evaluation.py
```

The example runs the 3M disjoint 75/25 Transformer and all five configured
refiners. It pairs upstream seeds 1 and 2 with downstream seeds 1 and 2 so
that both levels of seed aggregation can run. To evaluate the reuse
configuration and its two refiners, run the same command with
`--experiment 3m_full_upstream_25_percent_reuse`.

The [bundled Y-test sample](../tests/jetset_y_test.h5) contains 256 jets drawn
from the original held-out split shared by both allocations. It includes the
input normalization statistics from the corresponding upstream training
splits. The example uses CPU and the included files.

The command prints the results path after writing predictions, jet and
auxiliary metrics, plots, and seed-averaged rejection comparisons to
`local/runs/results/post_refine/<experiment>_jetset_y_test/evaluation/`.
Set `POST_REFINE_RUN_ROOT` to choose a different run root. The reported
metrics describe the 256-jet sample.

The sample is derived from the ATLAS JetSet
`mc-flavtag-ttbar-medium.h5` file under CC0 1.0. Its HDF5 `source_index`
dataset maps sample rows to the original JetSet rows. [ATLAS JetSet record](https://doi.org/10.7483/OPENDATA.ATLAS.QG8W.TO8P)
