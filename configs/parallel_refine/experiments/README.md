# Experiment examples

Both examples use the same [training launcher](../../../scripts/run_parallel_refine_experiment.sh)
and 3M ATLAS JetSet jets. They share 300,000 validation jets between the two
stages within each experiment and keep 600,000 jets for held-out evaluation.

| Config | Transformer training | Refiner training |
| --- | --- | --- |
| [3M disjoint 75/25 allocation](3m_75_25_disjoint_allocation.json) | 1,575,000 jets | 525,000 separate jets, all five refiners |
| [3M full upstream, 25% reuse](3m_full_upstream_25_percent_reuse.json) | All 2,100,000 training jets | 525,000 jets from upstream training events, DNN-embed and DNN-ori-pair |

The reuse example selects events deterministically using `data.reuse_seed`.
The split manifest records the selected index and event hashes for both
training splits and for the validation and test splits.

Each experiment declares its jet, track-origin, and track-pair loss weights in
`overrides.parallel.loss_weights`. Other Transformer settings come from the
[shared configuration](../parallel/transformer_122k.json).
