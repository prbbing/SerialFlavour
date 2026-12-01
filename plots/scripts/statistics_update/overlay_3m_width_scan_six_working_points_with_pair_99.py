"""Add DNN-pair-99 to the paper's six-panel 3M allocation figure."""
from _figure_cli import run_cli
from _pair_99_data import add_pair_99
from figure_runtime import checked_input
from figures import overlay_3m_width_scan_six_working_points as original
from pipeline_common import read_json

FIGURE_ID = original.FIGURE_ID + '_with_pair_99'


def prepare_data():
    _, source = checked_input(original.FIGURE_ID, original.KIND)
    data = read_json(source)['payload']
    return add_pair_99(data, [source], original.WORKING_POINTS, original.MODEL_STYLE)


if __name__ == '__main__':
    run_cli(FIGURE_ID, original.KIND, prepare_data, original.draw)
