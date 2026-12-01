"""Run the statistics-update figures from the shared plots directory."""
from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SCRIPTS_DIR), str(SCRIPTS_DIR / 'figures')]

from figure_runtime import run_cli as run_figure_cli
from pipeline_common import FIGURE

def pair_first_legend(ax, pair_label, ori_pair_label):
    handles, labels = ax.get_legend_handles_labels()
    index = labels.index(pair_label)
    handle = handles.pop(index)
    label = labels.pop(index)
    target = labels.index(ori_pair_label)
    handles.insert(target, handle)
    labels.insert(target, label)
    return handles, labels


def run_cli(figure_id, kind, prepare, draw):
    run_figure_cli(figure_id, kind, prepare, draw, default_output_dir=FIGURE)
