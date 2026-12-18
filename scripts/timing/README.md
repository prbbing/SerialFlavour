# Isolated GPU timing experiments

Run from the repository root on Linux with NVIDIA GPUs, `nvidia-smi`, `ps` and GNU `/usr/bin/time`. Both launchers support `--dry-run` without GPU access or writes. Provide JetSet and the run root as in the normal pipeline. These are separate experiments with dedicated configs, logs, checkpoints and resource samples.

## Transformer

```bash
python scripts/timing/transformer.py --gpus 0 1 2
```

This trains the 3M 75/25 and 100/0 Transformers for three seeds each. The two runs for a seed use the same physical GPU. The launcher persists the UUID assignment and requires the same ordering when resuming. Preparation precedes timing. The summary includes the paired difference in total epoch time (100/0 minus 75/25), the mean and the sample standard deviation per allocation. Default report location is `local/runs/results/timing/transformer_3m/timing/summary.json`.

## Refiners

```bash
python scripts/run_experiment.py --config configs/experiments/3m_75_25_disjoint_allocation.json --mode upstream-only --gpus 0 1 2
python scripts/timing/refiner.py --gpus 0 1 2
```

Skip the first command if the standard five upstream seeds are complete. This benchmark uses the standard 75/25 checkpoints, independently of the three-seed Transformer timing experiment. It prepares B-train and B-val for all five seeds before measuring DNN-embed, DNN-ori-pair and DNN-graph with downstream seed 1. Default report location is `local/runs/results/post_refine/3m_75_25_refiner_timing/timing/summary.json`.

## Measurement and resume

Each measured task owns its GPU. The launcher excludes busy GPUs or rejects a busy pinned GPU and fails a measurement if it observes another CUDA process. Each timestamped attempt has a log, GNU time output and `resources.json`. Measurements include process wall time, CPU user/system time, maximum single-process RSS, summed process-group RSS, device utilization and memory, GPU memory attributed to the job, and foreign PIDs. Samples target one-second intervals and can miss short peaks. Device utilization is card-wide. A valid completion needs observed CUDA memory, both checkpoints and a consistent training history. Repeat the same command to retry unfinished runs. Completed records are reused, and interrupted model directories are archived.

## Optional utilities

`python scripts/timing/summarize.py local/runs/results/post_refine` prints training costs from existing manifests. `python scripts/timing/measure.py --output local/timing/run01 run_experiment --dry-run` measures an arbitrary launcher invocation in a fresh folder. This optional wrapper reports device-wide stats and does not isolate training processes.
