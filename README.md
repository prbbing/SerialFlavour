# Post-hoc refinement of multi-task jet flavour tagging with auxiliary readouts

Can a small classifier improve an already trained jet tagger? We explore this question with a GN2-inspired Transformer that predicts jet flavour, the origins of individual tracks, and whether pairs of tracks share a decay vertex.

Once the Transformer is trained, we freeze it and train a lightweight classifier, called a refiner, to predict jet flavour. The refiner uses the jet embedding and can also draw on the Transformer's auxiliary predictions. This can improve tagging at selected operating points, even when the refiner trains on jets the Transformer has already seen.

![Two-stage jet-flavour tagging pipeline showing how the frozen Transformer feeds the downstream refiners](plots/figure/pipeline.png)

```text
Repo structure
├── scripts/      Experiment launcher and individual stage commands
├── src/          Models, training pipeline, and evaluation
├── configs/      Shared settings and example experiment configurations
├── checkpoints/  Pretrained weights and model metadata
├── plots/        Manuscript figures, plotting data, and rendering tools
└── tests/        Automated checks and the held-out JetSet sample
```

## Run a training experiment

Download `mc-flavtag-ttbar-medium.h5` from the [ATLAS JetSet record on CERN Open Data](https://opendata.cern.ch/record/atlas-93940). To train the models, you'll need Python 3.11 or later, Bash, and a CUDA-enabled installation of PyTorch.

Run these commands from the repository root to train the disjoint 75/25 example. Replace the example JetSet path with the location of your downloaded file. The dry run shows the data split, seeds, and output directory.

```bash
python -m pip install -r requirements.txt
export POST_REFINE_JETSET="/absolute/path/to/mc-flavtag-ttbar-medium.h5"
export POST_REFINE_EXPERIMENT_CONFIG=configs/experiments/3m_75_25_disjoint_allocation.json
bash scripts/run_post_refine_experiment.sh --dry-run
bash scripts/run_post_refine_experiment.sh
```

The launcher prepares the data, trains both stages, and evaluates them on the same held-out jets. The [script guide](scripts/README.md) shows how to run each stage on its own.

The example saves checkpoints, evaluation results, and logs in `local/runs/results/post_refine/3m_75_25_disjoint_allocation/`. To store runs elsewhere, set `POST_REFINE_RUN_ROOT`.

## Example configurations and pretrained checkpoints

Both examples use the same sample of three million jets, with shared validation and test sets.

| Example                                                                           | Upstream training        | Downstream training           |
| --------------------------------------------------------------------------------- | ------------------------ | ----------------------------- |
| [Disjoint allocation](configs/experiments/3m_75_25_disjoint_allocation.json)      | 75% of the training pool | The remaining 25%             |
| [Reuse upstream data](configs/experiments/3m_full_upstream_25_percent_reuse.json) | The full training pool   | A 25% subset of the same pool |

Choose an example by setting `POST_REFINE_EXPERIMENT_CONFIG` to its JSON path before running the launcher. The [configuration guide](configs/README.md) explains which settings the examples share and where they differ.

### Test the pretrained checkpoints

To try the full evaluation workflow on CPU, run these commands from the repository root. The script uses the included JetSet sample and the [pretrained checkpoints](checkpoints/README.md#evaluate-the-bundled-models) for the disjoint example.

```bash
python -m pip install -r requirements.txt
python tests/test_checkpoint_evaluation.py
```

The script prints the path to the evaluation results. Add `--experiment 3m_full_upstream_25_percent_reuse` to evaluate the reuse checkpoints.

## Reproduce the manuscript figures

Open the [figure notebook](plots/paper_figures.ipynb) to redraw the paper's plots from the bundled data. The [plotting guide](plots/README.md) links each figure to its data and shows how to render the plots from the command line.
