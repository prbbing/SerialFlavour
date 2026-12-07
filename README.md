# SerialFlavour

SerialFlavour studies post-hoc refinement of multi-task jet flavour tagging on ATLAS Open Data. It asks whether lightweight downstream classifiers can improve on a GN2-inspired Transformer by using its learned representations and auxiliary predictions about track origins and shared vertices. The experiments compare embedding-only, auxiliary-feature, and graph-based refiners across training-data sizes, upstream/downstream allocations, and tagging working points.

## Pipeline

![Two-stage jet flavour tagging workflow with a frozen upstream Transformer and downstream refiners](plots/figure/pipeline.png)

1. **Train the upstream Transformer.** A GN2-inspired Transformer learns a shared representation from jet and track features. It is trained jointly to classify jet flavour, predict each track's origin, and predict whether two tracks come from the same vertex.
2. **Freeze the Transformer and train the refiners.** The selected upstream checkpoint produces fixed inputs for downstream training. The tabular refiners use the pooled jet embedding, with optional features derived from track-origin and track-pair predictions. The graph refiner uses frozen track embeddings as nodes and predicted pair probabilities as edge weights. All refiners train on jet-flavour labels.
3. **Evaluate both stages on held-out jets.** The standard allocation scan uses disjoint upstream and downstream training partitions. The Transformer and refiners are evaluated on the same held-out Y-test sample within each configuration, comparing background rejection at fixed tagging efficiencies.

## Reproduce the bundled figures

Install the plotting dependencies, verify the prepared inputs, and render to a
separate directory. The bundled data contain the numerical results needed for
this step.

```bash
python -m pip install numpy pandas matplotlib
python plots/scripts/reproduce_figures.py --check
python plots/scripts/reproduce_figures.py --output-dir rendered
```

The [plotting guide](plots/README.md) maps the figures and their source data to
the experiments, model recipes, and renderers.

## Run a training experiment

Install the dependencies with Python 3.11 or later from the repository root.
Use Bash and a CUDA-enabled PyTorch environment for the GPU launchers. Download
`mc-flavtag-ttbar-medium.h5` from the [CERN Open Data record for ATLAS JetSet](https://opendata.cern.ch/record/atlas-93940).

```bash
python -m pip install -r requirements.txt
export SERIALFLAVOUR_JETSET=/absolute/path/to/mc-flavtag-ttbar-medium.h5
export SERIALFLAVOUR_RUN_ROOT=/absolute/path/to/serialflavour-runs
mkdir -p "$SERIALFLAVOUR_RUN_ROOT"

# List the configuration, resolved paths, seeds, recipes and GPU slots.
GPU_SLOTS="0 1 1 2 2" bash scripts/run_parallel_refine_experiment.sh --dry-run

# Choose GPU slots for your machine, then run the same command without --dry-run.
GPU_SLOTS="0 1 1 2 2" bash scripts/run_parallel_refine_experiment.sh
```

The [3M-jet, 75/25 configuration](configs/parallel_refine/experiments/experiment1_ex_v2/experiment1_ex_v2_p122k_n3m_a075_b025.json)
is the default. Select another experiment with `PARALLEL_REFINE_CONFIG`.
`GPU_SLOTS` is a space-separated list of physical devices, repeated across seed
assignments as needed. The [production launchers](scripts/production/) have
their own `GPU_POOL` or `--gpus` controls and support dry runs. The published
JSON files retain the run parameters and the original experiment identities.
`SERIALFLAVOUR_JETSET` and `SERIALFLAVOUR_RUN_ROOT` resolve the original storage
paths at launch time, including split references, selection files, cache roots
and outputs. Reuse the same environment variables across stages of a campaign.

The end-to-end launcher prepares the data, trains the Transformer and
configured refiners, and evaluates them on the held-out Y-test sample. The
example has 1,575,000 A-train jets, 525,000 B-train jets, 300,000 shared
validation jets, and 600,000 Y-test jets. The fixed 100/0 and
allocation-matched reuse studies have separate launchers in the
[experiment-to-figure map](plots/README.md#figure-inputs-and-experiment-families).

## Experiment configurations

| Study | Configuration |
| --- | --- |
| Data allocation at 1M, 3M, and 5M jets, including refiner ablations | [Experiment 1 EX V2](configs/parallel_refine/experiments/experiment1_ex_v2/README.md) |
| Transformer width at fixed data size | [Experiment 2 V2](configs/parallel_refine/experiments/experiment2_v2/) |
| Standard and enhanced task heads | [Experiment 2 EX V2](configs/parallel_refine/experiments/experiment2_ex_v2/) |
| Auxiliary-loss weight scan | [Experiment 3](configs/parallel_refine/experiments/experiment3/README.md) |
| Upstream auxiliary-task ablation | [Upstream auxiliary ablation](configs/parallel_refine/experiments/upstream_aux_ablation/README.md) |

The refiners shown in the current paper figures use these [recipe IDs](src/parallel_refine/config.py).

| Paper label | Recipe ID |
| --- | --- |
| DNN-embed | `F1_embed` |
| DNN-origin | `F2_origin` |
| DNN-pair | `DNN-pair-99` |
| DNN-ori-pair | `F3_embed_aux` |
| DNN-graph | `DNN-graph-107` |

The [figure notebook](plots/paper_figures.ipynb) displays a selection of seven bundled figures. Use the batch rendering command above for the full figure collection and its vector panels and legends.

## Repository layout and outputs

| Path | Contents |
| --- | --- |
| [`src/`](src/) | Transformer, refiner models, data processing, and evaluation |
| [`scripts/`](scripts/) | Training and evaluation entry points, including [production launchers](scripts/production/) |
| [`configs/parallel_refine/`](configs/parallel_refine/) | Reusable components and experiment configurations |
| [`plots/`](plots/) | Current paper PNGs, vector panels and legends, prepared plotting data, and drawing scripts |

For the example run, the launcher writes data manifests, upstream checkpoints, refiner checkpoints, and Y-test results under `<output_root>/<experiment.name>/`, in `data/`, `parallel/`, `refiner/`, and `evaluation/`, respectively. Launcher logs are written to `logs/parallel_refine/<experiment.name>/`.
