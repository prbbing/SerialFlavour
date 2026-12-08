# Manuscript figures

`figure/` contains PNG copies of the seven manuscript figures. Open
[`paper_figures.ipynb`](paper_figures.ipynb) to reproduce the numerical plots
and view the pipeline schematic in the order they appear in the paper.

## Render the PNGs

From the repository root, install NumPy and Matplotlib, then run

```bash
python -m pip install numpy matplotlib
python plots/scripts/reproduce_figures.py --output-dir local/figures
```

Use `--figure NAME` to render one PNG. `NAME` is the filename without `.png`.
The renderer reads the included JSON data and copies the pipeline schematic
from `figure/pipeline.png`.

## Figure inputs

| Figure | Data | Contents |
| --- | --- | --- |
| 1. Post-refinement pipeline | [PNG](figure/pipeline.png) | Transformer training and downstream refinement |
| 2. Data allocation at 3M jets | [JSON](data/data_allocation_3m.json) | Rejection means, sample standard deviations, and upstream fits at six working points |
| 3. Light-jet rejection at 75/25 | [JSON](data/light_jet_rejection_75_25.json) | Efficiency, rejection and ratios to the upstream Transformer, with sample standard deviations |
| 4. Reuse of upstream training data | [JSON](data/training_data_reuse.json) | DNN-embed and DNN-ori-pair results for disjoint and reused downstream samples |
| 5. Auxiliary-loss weights | [JSON](data/auxiliary_loss_weights.json) | Rejection for each of the 16 origin and pair loss-weight combinations |
| 6. Light-jet rejection by model size | [JSON](data/light_jet_rejection_by_model_size.json) | Rejection and sample standard deviations at comparable parameter counts |
| 7. Data allocation at 1M and 5M jets | [JSON](data/data_allocation_1m_5m.json) | Appendix allocation scans and upstream fits at six working points |

The JSON files provide the numerical values used to draw the figures.
Allocation values are percentages, and dataset sizes are in millions of jets.
`null` marks an unmeasured point in an allocation scan.

For the two end-to-end training examples, see the
[experiment configurations](../configs/parallel_refine/experiments/README.md).
