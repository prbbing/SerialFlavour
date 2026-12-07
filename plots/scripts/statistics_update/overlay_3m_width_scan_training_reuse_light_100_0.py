"""Render the fixed-100/0 overlay with a single Transformer baseline marker."""
from functools import partial

from _figure_cli import run_cli
from figures import overlay_3m_width_scan_training_reuse_light_100_0 as original

FIGURE_ID = original.FIGURE_ID + '_without_reuse_baseline'


def prepare_data():
    data, sources = original.prepare_data()
    data['caption'] = data['caption'].removesuffix(
        ' Crosses mark the paired 100/0 Transformer baseline reported by the reuse evaluations.')
    return data, sources


if __name__ == '__main__':
    run_cli(FIGURE_ID, original.reference.KIND, prepare_data,
            partial(original.draw, recipes=original.reference.SELECTED_RECIPES,
                    working_points=original.WORKING_POINTS, fixed_upstream_reuse=True,
                    show_reuse_baseline=False))
