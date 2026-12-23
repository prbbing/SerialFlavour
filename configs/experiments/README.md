# Research experiments

Run from the repository root. Each JSON file is a standalone configuration. Use a directory to select a group. Append `--dry-run` to inspect pending jobs. The launcher sorts selected parents ahead of frozen children and does not silently start missing parent experiments.

| Directory | Configs | Protocol |
| --- | ---: | --- |
| This directory | 2 | Original 3M 75/25 disjoint and independent 100/0 + 25% reuse examples |
| data_allocation | 58 | 1M, 3M, 5M disjoint allocations, 5% to 100% upstream in 5% steps. Two 3M points reuse existing configurations below. |
| training_reuse | 60 | Frozen full-pool Transformer, 20 nested subsets at each scale |
| scaling_10m | 4 | 10M baseline, disjoint 75/25 and frozen reuse at 25% and 50% |
| scaling_20m | 4 | 20M baseline, disjoint 75/25 and frozen reuse at 25% and 50% |
| matched_reuse | 11 | 3M matched 50/50 through 95/5 and the separate 100/0 + 25% control |
| model_capacity | 8 | Three backbone widths, three jet-head widths and two wider shared task-head settings |
| auxiliary_ablation | 4 | 3M 100/0 full supervision, jet only, jet + origin, jet + pair |
| loss_weights | 16 | 3M 75/25 origin and pair weights independently chosen from 0.2, 0.5, 1.0 and 1.5 |
| feature_ablation | 1 | Published recipes and extra tabular and graph variants using the 3M 75/25 parent |

## 10M scaling study

Set `POST_REFINE_JETSET` to the training HDF5 and `POST_REFINE_RUN_ROOT` to a persistent run directory. Preview with `bash scripts/run_scaling_10m.sh --dry-run`. Remove `--dry-run` to train, evaluate and aggregate. Repeat the same command after interruption to resume. GPU slots default to 0 1 2 3 and can be changed with `--gpus`.

The disjoint run reserves separate event pools for A (5.25M) and B (1.75M) and applies flavour sampling and kinematic resampling separately. The 100/0 baseline samples 7M jets independently. Both reuse runs freeze this baseline and select whole events from its training set with seed 42 and increments of 350,000 jets (5%). The 25% subset is contained in the 50% subset. Disjoint and reuse match the unique training budget, without requiring identical jet indices. Each configuration uses 1M shared validation jets and 2M test jets.

## 20M scaling study

The 20M study follows the 10M sampling protocol with 14M training jets, 2M shared validation jets and 4M test jets. Disjoint training allocates 10.5M jets to A and 3.5M to B. Both reuse runs freeze the 20M baseline and select nested subsets of 3.5M and 7M jets from A using seed 42 and a 700,000-jet step. These are targets before track selection.

Set `POST_REFINE_JETSET` to the path of `mc-flavtag-ttbar-large.h5` and `POST_REFINE_RUN_ROOT` to the run directory. Preview the job graph with the following command. One CPU slot prepares one configuration at a time with one worker. Four GPU slots share ready jobs. Each GPU trains one Transformer, one DNN-ori-pair seed, or one DNN-graph seed at a time. Omit `--dry-run` to start or resume.

```bash
bash scripts/run_scaling_20m.sh --dry-run
```

## Full disjoint grid

The two existing 3M points are supplied explicitly to avoid duplicating experiment identities.

```bash
python scripts/run_experiment.py --config configs/experiments/data_allocation --config configs/experiments/3m_75_25_disjoint_allocation.json --config configs/experiments/auxiliary_ablation/3m_100_0_baseline.json --gpus 0 1 2 3
```

The pool contains 700,000, 2,100,000 or 3,500,000 training jets. A-val and B-val share the same 10% of the sample. The other 20% is reserved for Y. Compare test indices and event hashes in split manifests before pairing measurements from different allocations.

## Fixed upstream reuse

```bash
python scripts/run_experiment.py --config configs/experiments/data_allocation/1m_100_0_baseline.json --config configs/experiments/auxiliary_ablation/3m_100_0_baseline.json --config configs/experiments/data_allocation/5m_100_0_baseline.json --config configs/experiments/training_reuse --gpus 0 1 2 3
```

Each scale has its own 100/0 parent. The reuse fraction runs from 5% to 100% in 5% steps. Seed 42 orders whole events. Each point repeats the smaller increments before adding the next events. The step is 35,000, 105,000 or 175,000 jets. The 1M and 5M studies train only DNN-ori-pair. The 3M files enable all eight controls from the original scan configuration, including the earlier embedding and no-statistics comparisons.

## Matched reuse and feature controls

After the disjoint grid, use `--config configs/experiments/matched_reuse` or `--config configs/experiments/feature_ablation`. A matched child reconstructs the original disjoint split, then replaces B-train with the same number of jets from whole A-train events. A-train, A-val and Y must match the corresponding parent. The separate 100/0 control samples 25% in a single step.

All children use `experiment.upstream_from` to read a sibling run under the same output root. They use their own cache and result directories. Keep the original JetSet input, split manifests and completed parent checkpoints.

## Research model names

The five standard recipes remain `DNN-embed`, `DNN-origin`, `DNN-pair`, `DNN-ori-pair` and `DNN-graph`. The two tabular controls `DNN-pair-no-stats` and `DNN-ori-pair-no-stats` also retain their names.

Use the dev-v2 names in JSON recipes and with `--recipe`. The same names identify model and evaluation directories. The legacy IDs below refer to historical dev runs. All [extra graph refiners](../../src/models/extra_refiners.py) omit the pooled pair statistics but retain the pair probabilities as graph edges. A suffix like `2L64` means two message layers of hidden width 64. The `jet` feature is the frozen three-class jet posterior.

| Legacy ID | dev-v2 recipe | Feature or architecture change |
| --- | --- | --- |
| `F1_double` | `DNN-embed-double` | Repeat the pooled embedding twice. |
| `F2_jet_aux` | `DNN-jet-ori-pair` | Combine jet probabilities with origin and pair features, excluding the pooled embedding. |
| `F4_all` | `DNN-all` | Combine jet probabilities, the pooled embedding, origin features and pair features. |
| `FG1_48d` | `DNN-graph-no-stats` | Track embeddings, one layer, width 48. This matches the default graph architecture. |
| `FG0` | `DNN-graph-no-stats-mask-2L64` | Use the valid-track mask as the node input. |
| `FG1` | `DNN-graph-no-stats-origin-2L64` | Use per-track origin probabilities as the node input. This requires the extra origin cache. |
| `FG2` | `DNN-graph-no-stats-2L64` | Use track embeddings as the node input. |
| `FG2s` | `DNN-graph-no-stats-1L64` | Use track embeddings with one message layer. |
| `FG2_32d` | `DNN-graph-no-stats-2L32` | Use track embeddings with a smaller hidden width. |
| `FG4` | `DNN-graph-no-stats-2L64-jet` | Add the frozen jet probabilities to the pooled context. |

These are fresh experiments under the dev-v2 pipeline. They do not import previous results or machine-specific paths. Use a new experiment name when changing a configuration that already has outputs.
