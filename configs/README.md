# Configuration

Choose a JSON file in [`experiments/`](experiments/) to run an experiment. Each file selects the shared data, Transformer, and refiner settings and overrides values specific to that run.

| Directory | What it contains |
| --- | --- |
| [`experiments/`](experiments/) | Two paper examples and the [research catalog](experiments/README.md). Each names the experiment, references the shared files, and sets experiment-specific overrides. |
| [`data/`](data/) | [`jetset_3m.json`](data/jetset_3m.json) defines the JetSet inputs, sampling, split defaults, and preprocessing for a 3M-jet sample. |
| [`upstream/`](upstream/) | [`transformer_122k.json`](upstream/transformer_122k.json) defines the Transformer architecture, training settings, and seeds. |
| [`downstream/`](downstream/) | [`refiners_default.json`](downstream/refiners_default.json) defines the refiner recipes, training settings, seeds, and frozen feature cache. |

## Choose an experiment

Both examples use 300,000 validation jets shared by the two stages and 600,000 held-out test jets.

| Experiment | Transformer training (A-train) | Refiner training (B-train) |
| --- | --- | --- |
| [3M disjoint 75/25 allocation](experiments/3m_75_25_disjoint_allocation.json) | 1,575,000 jets | 525,000 separate jets. Trains DNN-embed, DNN-origin, DNN-pair, DNN-ori-pair, and DNN-graph. |
| [3M full upstream, 25% reuse](experiments/3m_full_upstream_25_percent_reuse.json) | All 2,100,000 training jets | 525,000 jets selected by event from A-train using `overrides.data.reuse_seed`. Trains DNN-embed and DNN-ori-pair. |

## How the files fit together

The loader resolves the three `components` paths relative to the experiment JSON and then applies `overrides`. Both examples explicitly set `overrides.upstream.loss_weights` to 1.0 for jet flavour, 0.5 for track origin, and 1.5 for track-pair prediction. The reuse example also sets the event-selection seed and selects two refiners.

Pass an experiment JSON to the [training scripts](../scripts/README.md). The launcher uses the disjoint example by default.
