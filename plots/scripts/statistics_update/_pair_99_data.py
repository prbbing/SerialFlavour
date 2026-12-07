"""Load DNN-pair working points from the completed allocation scans."""
from math import isclose, isfinite

from figures.overlay_1m_5m import _select_wp, refiner_evaluation
from pipeline_common import refiner_output_id
from pipeline_common import PAIR_99, PAIR_99_SUFFIX, SEEDS, read_json


SUMMARY = 'rejection_comparison_parallel_seed_mean.json'


def add_pair_99(data, sources, working_points, model_styles):
    upstream = {(r['total_m'], r['a_percent'], r['working_point']): r
                for r in data['rows'] if r['source_model'] == 'Parallel'}
    for size in data['sizes']:
        for allocation in range(95, 49, -5):
            path = refiner_evaluation(size, allocation, PAIR_99_SUFFIX) / refiner_output_id(PAIR_99) / SUMMARY
            summary = read_json(path)
            if 'mean over 5 Parallel seeds' not in summary['definition']['seed_aggregation']:
                raise ValueError(f'Expected a five-upstream-seed summary: {path}')
            sources.append(path)
            paired_reference = None
            if size == 5:
                # The legacy upstream overlay and the 5M ablations evaluated different baselines.
                paired_path = refiner_evaluation(size, allocation, 'refiner_ablation_v1') / refiner_output_id('DNN-pair-no-statistics') / SUMMARY
                paired_reference = read_json(paired_path)
                sources.append(paired_path)
            for wp, label in working_points:
                cell = _select_wp(summary, wp)
                reference = upstream[size, allocation, wp]
                expected = (reference['mean'], reference['sample_sd'])
                if paired_reference is not None:
                    paired = _select_wp(paired_reference, wp)
                    expected = paired['parallel_rejection'], paired['parallel_rejection_sample_sd']
                if not (isclose(cell['parallel_rejection'], expected[0], rel_tol=1e-12)
                        and isclose(cell['parallel_rejection_sample_sd'], expected[1], rel_tol=1e-12)):
                    raise ValueError(f'DNN-pair upstream differs at {wp}: {path}')
                mean, sd = cell['dnn_rejection'], cell['dnn_rejection_sample_sd']
                if not (isfinite(mean) and mean >= 1 and isfinite(sd) and sd >= 0):
                    raise ValueError(f'Invalid DNN-pair rejection at {wp}: {path}')
                data['rows'].append(dict(total_m=size, working_point=wp, label=label,
                    a_percent=allocation, b_percent=100-allocation, source_model=PAIR_99,
                    n_upstream_seeds=len(SEEDS), mean=mean, sample_sd=sd,
                    paired_upstream_mean=cell['parallel_rejection'],
                    paired_upstream_relative_difference=cell['parallel_rejection'] / reference['mean'] - 1))
    data['rows'] = [row for row in data['rows'] if row['source_model'] != 'DNN-pair-no-statistics']
    data['models'] = [model for model in data.get('models', model_styles) if model != 'DNN-pair-no-statistics']
    data['models'].insert(data['models'].index('DNN-ori-pair'), PAIR_99)
    data['model_styles'] = {model: style for model, style in model_styles.items() if model != 'DNN-pair-no-statistics'}
    data['model_styles'][PAIR_99] = {'marker': 'P', 'offset': .24}
    data['caption'] = data.get('caption', '') + ' DNN-pair uses the disjoint B allocation.'
    if 5 in data['sizes']:
        data['caption'] += (' Its 5M points use the paired evaluation baseline of the DNN-pair ablation; '
                            'the plotted values are absolute rejections.')
    return data, sources
