"""Paths, serialization and contracts shared by the two independent stages."""
from pathlib import Path
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.refiner_names import LEGACY_REFINER_NAMES, refiner_output_id

DATA = ROOT / 'data'
PREPARED = DATA / 'prepared'
FIGURE = ROOT / 'figure'
SEEDS = [1, 2, 3, 4, 5]
DEFAULT_GRAPH_REFINER = 'DNN-graph-104'
ORI_PAIR_104 = 'DNN-ori-pair-104'
ORI_PAIR_104_SUFFIX = 'pair_statistics_ablation_v1_f3_104'
PAIR_99 = 'DNN-pair'
PAIR_99_SUFFIX = 'pair_statistics_ablation_v1_pair_99'
# One series palette for every current figure. Baselines remain neutral.
MODEL_COLORS = {
    'Transformer': '#777777',
    'Parallel': '#777777',
    'Parallel (100/0)': '#777777',
    'DNN-embed': '#3B78A5',
    'DNN-origin': '#B18B3C',
    'DNN-pair-no-statistics': '#8172AA',
    'DNN-ori-pair': '#4A9885',
    ORI_PAIR_104: '#BD6754',
    PAIR_99: '#895B9D',
    'DNN-graph-104': '#A57C52',
    'DNN-graph': '#C5694B',
    'DNN-graph-2layer': '#B66D91',
    'DNN-graph-2layer-32d': '#718552',
}
UPSTREAM_FIT_COLOR = '#454545'
WIDTH_REFERENCE_STYLE = {
    # Smaller models use wider, sparser dashes; larger models shorter, denser dots.
    '122k': ('#A6A6A6', (0, (8, 5))),
    '142k': ('#858585', (0, (5, 4))),
    '164k': ('#636363', (0, (2.5, 3))),
    '188k': ('#404040', (0, (1, 2))),
}
_PLOT_ALIASES = {
    **LEGACY_REFINER_NAMES,
    'F1': 'DNN-embed',
    'F3': 'DNN-ori-pair',
    'DNN-graph-2layer_small': 'DNN-graph-2layer-32d',
}
MODEL_NAME_PATTERN = re.compile(
    r'(?<![A-Za-z0-9_-])('
    + '|'.join(re.escape(name) for name in sorted(_PLOT_ALIASES, key=len, reverse=True))
    + r')(?![A-Za-z0-9_-])'
)


def model_name(value):
    return _PLOT_ALIASES.get(value, value)


def display_name(text):
    return MODEL_NAME_PATTERN.sub(lambda match: model_name(match[0]), text)


def _normalize_model_ids(value):
    if isinstance(value, dict):
        normalized = {model_name(key): _normalize_model_ids(item) for key, item in value.items()}
        if len(normalized) != len(value):
            raise ValueError("Plot data contains conflicting names for the same model")
        return normalized
    if isinstance(value, list):
        return [_normalize_model_ids(item) for item in value]
    if isinstance(value, str):
        return model_name(value)
    return value


OVERLAY_123 = 'wp_rejection_summary_by_recipe_1m_3m_5m_with_upstream_fit_overlay_2026-11-02'
OVERLAY_13 = 'wp_rejection_summary_by_recipe_1m_3m_with_upstream_fit_overlay_2026-10-28'
OVERLAY_15_SIX_WP = 'wp_rejection_summary_by_recipe_1m_5m_with_upstream_fit_overlay_six_working_points_2026-11-11'
OVERLAY_3M_WIDTHS = 'wp_rejection_summary_by_recipe_3m_with_upstream_fit_overlay_width_scan_2026-11-04'
STRUCTURE = 'discriminant_change_vs_n_sv_ge2_a075'
HEATMAP = 'four_experiments_absolute_rejection_heatmap_light_only_clean'
E3 = 'parallel_fg2_absolute_rejection_sorted_by_upstream'
# Stable scientific IDs map to concise, content-based image filenames.
FIGURE_FILENAMES = {
    'discriminant_change_vs_n_sv_ge2_a075': 'discriminant_vs_vertices_3m_75_25.png',
    'discriminant_change_vs_n_sv_ge2_a075_with_graph_107': 'discriminant_vs_vertices_3m_75_25.png',
    'discriminant_change_vs_n_sv_ge2_a075_with_graph_107_and_pair_99': 'discriminant_vs_vertices_3m_75_25_with_pair_99.png',
    'four_experiments_absolute_rejection_heatmap_light_only_clean': 'rejection_heatmap_3m_122k_variants.png',
    'p122_a075_b025_n3m_rejc': 'rejection_3m_75_25_embed_ori_ver_graph.png',
    'p122_a075_b025_n3m_rejc_100_baseline': 'rejection_3m_75_25_embed_ori_ver_graph_vs_100_0.png',
    'p122_a075_b025_n3m_rejc_F1_F2origin_F2vertex_F3_2026-11-04': 'rejection_3m_75_25_four_refiners.png',
    'p122_a075_b025_n3m_rejc_F1_F2origin_F2vertex_F3_2026-11-04_with_pair_99': 'rejection_3m_75_25_four_refiners_with_pair_99.png',
    'p122_a075_b025_n3m_rejc_100_baseline_F1_F2origin_F2vertex_F3_2026-11-04': 'rejection_3m_75_25_four_refiners_vs_100_0.png',
    'parallel_f3_absolute_rejection_sorted_by_upstream': 'rejection_aux_weights_ori_ver.png',
    'parallel_f3_absolute_rejection_sorted_by_upstream_with_ori_pair_104': 'rejection_aux_weights_ori_ver_with_ori_pair_104.png',
    'parallel_f3_absolute_rejection_sorted_by_upstream_with_pair_99': 'rejection_aux_weights_ori_ver_with_pair_99.png',
    'parallel_fg2_absolute_rejection_sorted_by_upstream': 'rejection_aux_weights_graph_2layer.png',
    'pipeline': 'pipeline.png',
    'wp_rejection_summary_by_recipe_1m_3m_5m_with_upstream_fit_overlay_2026-11-02': 'wp_rejection_1m_3m_5m.png',
    'wp_rejection_summary_by_recipe_1m_3m_with_upstream_fit_overlay_2026-10-28': 'wp_rejection_1m_3m.png',
    'wp_rejection_summary_by_recipe_1m_5m_with_upstream_fit_overlay_2026-11-07': 'wp_rejection_1m_5m.png',
    OVERLAY_15_SIX_WP: 'wp_rejection_1m_5m_6wp.png',
    OVERLAY_15_SIX_WP + '_with_pair_99': 'wp_rejection_1m_5m_6wp_with_pair_99.png',
    'wp_rejection_summary_by_recipe_3m_with_upstream_fit_overlay_width_scan_2026-11-04': 'wp_rejection_3m_width_scan.png',
    'wp_rejection_summary_by_recipe_3m_with_upstream_fit_overlay_width_scan_all_refiners_2026-11-04': 'wp_rejection_3m_width_scan_graph.png',
    'wp_rejection_summary_by_recipe_3m_with_upstream_fit_overlay_width_scan_six_working_points_2026-11-07': 'wp_rejection_3m_width_scan_6wp.png',
    'wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_without_reuse_baseline': 'wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0.png',
    'wp_rejection_summary_by_recipe_3m_with_upstream_fit_overlay_width_scan_six_working_points_2026-11-07_with_pair_99': 'wp_rejection_3m_width_scan_6wp_with_pair_99.png',
    'wp_rejection_summary_by_recipe_3m_with_upstream_fit_overlay_width_scan_six_working_points_2026-11-07_with_pair_99_and_graph_107': 'wp_rejection_3m_width_scan_6wp_with_pair_99_and_graph_107.png',
}
FIGURE_IDS_BY_FILENAME = {filename: identity for identity, filename in FIGURE_FILENAMES.items()}


def figure_filename(figure_id):
    return FIGURE_FILENAMES.get(figure_id, figure_id+'.png')


def figure_identity(filename):
    return FIGURE_IDS_BY_FILENAME.get(filename, Path(filename).stem)


WORKING_POINTS = [('b_light_70', 'b/light 70%'), ('b_light_85', 'b/light 85%'),
                  ('c_light_30', 'c/light 30%')]
SPECS = [('b tagging: c rejection', 'b/c', 'b-jet', 'c-jet', .60, 1.),
         ('b tagging: light rejection', 'b/light', 'b-jet', 'light-jet', .60, 1.),
         ('c tagging: b rejection', 'c/b', 'c-jet', 'b-jet', .10, .40),
         ('c tagging: light rejection', 'c/light', 'c-jet', 'light-jet', .10, .40)]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return _normalize_model_ids(json.loads(Path(path).read_text(encoding='utf-8-sig')))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def source_record(path):
    path = Path(path).resolve()
    relative = path.relative_to(REPO).as_posix()
    validate_result_source(relative)
    return {'path': relative, 'sha256': sha(path)}


def validate_result_source(relative):
    """Reject non-v2 result provenance without opening original data in plot mode."""
    path = Path(relative.replace('\\', '/'))
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Expected repository-relative source: {relative}')
    parts = path.parts
    if parts[:2] == ('local', 'results'):
        if len(parts) < 3 or not parts[2].endswith('_v2'):
            raise ValueError(f'Only v2 result sources are allowed: {relative}')


def checked_child(directory, relative):
    path = (Path(directory) / relative).resolve()
    if not path.is_relative_to(Path(directory).resolve()):
        raise ValueError(f'Path escapes prepared data directory: {relative}')
    return path
