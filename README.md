# Post-refine

Post-refine trains a GN2-inspired Transformer on ATLAS Open Data, freezes
it, then trains lightweight jet-flavour refiners using its embeddings and
auxiliary predictions. Both stages are evaluated on held-out jets.

![Two-stage jet flavour tagging workflow](plots/figure/pipeline.png)

To try the models on the included JetSet sample, follow the
[checkpoint evaluation example](checkpoints/README.md#evaluate-the-bundled-models).

## Run a training experiment

From the repository root, use Python 3.11 or later, Bash, and a CUDA-enabled
PyTorch environment. Download `mc-flavtag-ttbar-medium.h5` from the
[CERN Open Data record for ATLAS JetSet](https://opendata.cern.ch/record/atlas-93940).

```bash
python -m pip install -r requirements.txt
export POST_REFINE_JETSET=/absolute/path/to/mc-flavtag-ttbar-medium.h5
export POST_REFINE_RUN_ROOT=/absolute/path/to/post-refine-runs
```

### Disjoint 75/25 allocation

The default example uses 3M jets. It trains the Transformer on 1,575,000 jets
and the five refiners on 525,000 separate jets.

```bash
bash scripts/run_post_refine_experiment.sh --dry-run
bash scripts/run_post_refine_experiment.sh
```

### Reuse 25% of the upstream training pool

The Transformer trains on all 2,100,000 training jets. DNN-embed and
DNN-ori-pair train on a subset of 525,000 jets selected by event from the
same pool. The launcher builds the subset directly from JetSet.

```bash
export POST_REFINE_EXPERIMENT_CONFIG=configs/experiments/3m_full_upstream_25_percent_reuse.json
bash scripts/run_post_refine_experiment.sh --dry-run
bash scripts/run_post_refine_experiment.sh
```

`GPU_SLOTS` defaults to GPU 0. Set `GPU_SLOTS="0 1"` to run two jobs in parallel,
one per listed slot. The launcher prepares the splits, runs
[upstream Transformer training](scripts/train_upstream.py) and
[downstream refiner training](scripts/train_downstream.py), evaluates both
stages on the same Y-test sample, and aggregates the seed results.
The default evaluation also
reports Transformer track-origin and track-pair quality in `auxiliary_tasks/`.

Each experiment writes `data/`, `upstream/`, `downstream/`, `evaluation/`,
`cache/`, and `logs/` under
`$POST_REFINE_RUN_ROOT/results/post_refine/<experiment.name>/`.
The experiment name matches its configuration filename without `.json`.
If omitted, the run root defaults to `local/runs/` and the JetSet path
defaults to `local/data/mc-flavtag-ttbar-medium.h5` in the repository.

The [experiment configs](configs/README.md) share
the data, Transformer, and [refiner settings](configs/downstream/refiners_default.json).
The five refiner names are DNN-embed, DNN-origin, DNN-pair, DNN-ori-pair, and DNN-graph.
See the [script guide](scripts/README.md) for individual stages and the
[source guide](src/README.md) for the implementation.

## Reproduce the manuscript figures

Open the [figure notebook](plots/paper_figures.ipynb) to view the seven manuscript
figures and regenerate the numerical plots from the bundled data. The
[plotting guide](plots/README.md) lists the inputs and the PNG rendering command.
