"""Read checked DNN-graph working points from allocation summaries."""
from math import isclose, isfinite

from figures.overlay_1m_5m import _select_wp, refiner_evaluation
from pipeline_common import refiner_output_id
from pipeline_common import SEEDS, read_json

GRAPH = 'DNN-graph'
SUFFIX = 'graph107_comparison_v1'
AGGREGATE = 'rejection_comparison_parallel_seed_mean.json'


def disjoint_summary(allocation, *, total_m=3):
    return refiner_evaluation(total_m, allocation, SUFFIX) / refiner_output_id(GRAPH) / AGGREGATE


def working_point_rows(path, working_points, baseline, *, require_same_baseline=True, total_m=3):
    summary = read_json(path)
    if 'mean over 5 Parallel seeds' not in summary['definition']['seed_aggregation']:
        raise ValueError(f'Expected a five-upstream-seed summary: {path}')
    for wp, label in working_points:
        cell = _select_wp(summary, wp)
        reference = baseline[wp]
        paired, paired_sd = cell['parallel_rejection'], cell['parallel_rejection_sample_sd']
        if not (isfinite(paired) and paired >= 1 and isfinite(paired_sd) and paired_sd >= 0):
            raise ValueError(f'Invalid DNN-graph upstream rejection at {wp}: {path}')
        if require_same_baseline and not (isclose(paired, reference['mean'], rel_tol=1e-12)
                                         and isclose(paired_sd, reference['sample_sd'], rel_tol=1e-12)):
            raise ValueError(f'DNN-graph upstream baseline differs at {wp}: {path}')
        mean, sd = cell['dnn_rejection'], cell['dnn_rejection_sample_sd']
        if not (isfinite(mean) and mean >= 1 and isfinite(sd) and sd >= 0):
            raise ValueError(f'Invalid DNN-graph rejection at {wp}: {path}')
        yield dict(total_m=total_m, working_point=wp, label=label, source_model=GRAPH, recipe=GRAPH,
                   n_upstream_seeds=len(SEEDS), mean=mean, sample_sd=sd,
                   paired_upstream_mean=paired, paired_upstream_sample_sd=paired_sd,
                   paired_upstream_relative_difference=paired / reference['mean'] - 1)


def disjoint_rows(upstream, working_points, *, total_m=3):
    baseline = {(row['a_percent'], row['working_point']): row
                for row in upstream if row['total_m'] == total_m}
    rows, sources = [], []
    for allocation in range(95, 49, -5):
        path = disjoint_summary(allocation, total_m=total_m)
        sources.append(path)
        reference = {wp: baseline[allocation, wp] for wp, _ in working_points}
        # The disjoint graph evaluation has its own upstream summary. Plot its absolute rejection.
        for row in working_point_rows(
                path, working_points, reference, require_same_baseline=False, total_m=total_m):
            rows.append(dict(row, a_percent=allocation, b_percent=100-allocation))
    return rows, sources
