# Post-hoc refinement of multi-task jet flavour tagging with auxiliary readouts

Post-refine studies how to divide a fixed sample of jets between two stages of flavour tagging and how reusing upstream training jets affects the downstream refiner.

![Two-stage jet-flavour tagging pipeline showing the frozen upstream Transformer and its inputs to the downstream refiner](plots/figure/pipeline.png)

The upstream GN2-inspired Transformer jointly predicts jet flavour, track origin, and whether two tracks share a vertex. We freeze the Transformer and train lightweight refiners on its jet embedding and selected features from the auxiliary predictions. We evaluate the Transformer and refiners on the same held-out jets.

```text
.
├── scripts/      Experiment launcher and individual stage commands
├── src/          Models, training pipeline, and evaluation
├── configs/      Shared settings and example experiment configurations
├── checkpoints/  Pretrained weights and model metadata
├── plots/        Manuscript figures, plotting data, and rendering tools
└── tests/        Automated checks and the held-out JetSet sample
```

## Run a training experiment

Download `mc-flavtag-ttbar-medium.h5` from the [ATLAS JetSet record on CERN Open Data](https://opendata.cern.ch/record/atlas-93940). Training requires Python 3.11 or later, Bash, and a CUDA-enabled PyTorch environment.

The commands below run the disjoint 75/25 example. From the repository root, replace the JetSet path with your download location. The dry run shows the split sizes, seeds, and output directory before training starts.

```bash
python -m pip install -r requirements.txt
export POST_REFINE_JETSET="/absolute/path/to/mc-flavtag-ttbar-medium.h5"
export POST_REFINE_EXPERIMENT_CONFIG=configs/experiments/3m_75_25_disjoint_allocation.json
bash scripts/run_post_refine_experiment.sh --dry-run
bash scripts/run_post_refine_experiment.sh
```

The launcher prepares the data, trains both stages, and evaluates them on the held-out Y-test split. It reports jet-flavour and auxiliary-task metrics and averages rejection results across seeds. The [script guide](scripts/README.md) lists the commands for running individual stages.

Find checkpoints, evaluation outputs, and logs under `local/runs/results/post_refine/3m_75_25_disjoint_allocation/`. Set `POST_REFINE_RUN_ROOT` to use a different run root.

## Example configurations and pretrained checkpoints

Both examples use a 3M-jet sample with the same 300,000 validation jets and 600,000 held-out test jets. They differ in how the remaining jets are allocated for training.

| Example | Upstream training | Downstream training |
| --- | --- | --- |
| [Disjoint 75/25 allocation](configs/experiments/3m_75_25_disjoint_allocation.json) | 1,575,000 jets | 525,000 separate jets, used to train all five refiners |
| [Full upstream, 25% reuse](configs/experiments/3m_full_upstream_25_percent_reuse.json) | All 2,100,000 training jets | 525,000 jets selected by event from the upstream training pool, used to train DNN-embed and DNN-ori-pair |

To switch examples, set `POST_REFINE_EXPERIMENT_CONFIG` to the path of the corresponding JSON file before running the launcher. The [configuration guide](configs/README.md) explains which settings the examples share and which values they override.

### Test the pretrained checkpoints

Use the [pretrained checkpoints](checkpoints/README.md#evaluate-the-bundled-models) to evaluate both stages on CPU with the included sample of 256 held-out JetSet jets. From the repository root, run the disjoint example with the following commands.

```bash
python -m pip install -r requirements.txt
python tests/test_checkpoint_evaluation.py
```

The script prints the results directory, which contains predictions, metrics, plots, and seed averages. Add `--experiment 3m_full_upstream_25_percent_reuse` to evaluate the reuse example. To check both allocations with pytest, run `python -m pytest tests/test_checkpoint_evaluation.py`.

## Reproduce the manuscript figures

Open the [figure notebook](plots/paper_figures.ipynb) to view the pipeline schematic and redraw the six numerical plots from the bundled data. The [plotting guide](plots/README.md) links to the PNGs and data and shows how to render the figures from the command line.
