# Configuration

Start with an experiment file in [`experiments/`](experiments/). It tells the
training scripts which data, Transformer, and refiner settings to use for
one complete run.

| Directory | What it contains |
| --- | --- |
| [`experiments/`](experiments/) | Two runnable examples. Each names the experiment, references the shared files, and sets experiment-specific overrides. |
| [`data/`](data/) | [`jetset_3m.json`](data/jetset_3m.json) defines the JetSet inputs, sampling, split defaults, and preprocessing for a 3M-jet sample. |
| [`upstream/`](upstream/) | [`transformer_122k.json`](upstream/transformer_122k.json) defines the Transformer architecture, training settings, and seeds. |
| [`downstream/`](downstream/) | [`refiners_default.json`](downstream/refiners_default.json) defines the refiner recipes, training settings, seeds, and frozen feature cache. |

## Choose an experiment

Both examples use 300,000 validation jets shared by the two stages and
600,000 held-out test jets.

| Experiment | Transformer training (A-train) | Refiner training (B-train) |
| --- | --- | --- |
| [3M disjoint 75/25 allocation](experiments/3m_75_25_disjoint_allocation.json) | 1,575,000 jets | 525,000 separate jets. Trains DNN-embed, DNN-origin, DNN-pair, DNN-ori-pair, and DNN-graph. |
| [3M full upstream, 25% reuse](experiments/3m_full_upstream_25_percent_reuse.json) | All 2,100,000 training jets | 525,000 jets selected by event from A-train using `data.reuse_seed`. Trains DNN-embed and DNN-ori-pair. |

## How the files fit together

The loader reads the three paths in `components` relative to the
experiment file, then applies its `overrides`. Both examples explicitly
set `overrides.upstream.loss_weights` to 1.0 for jet flavour, 0.5 for
track origin, and 1.5 for track-pair prediction. The reuse example also
sets the event-selection seed and limits the refiner list.

Pass an experiment JSON to the [training scripts](../scripts/README.md).
The launcher uses the disjoint example by default.
