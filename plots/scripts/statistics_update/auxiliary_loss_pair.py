"""Render the E3 loss-weight figure in the statistics-update collection."""
from _figure_cli import run_cli
import auxiliary_loss_ori_pair as original

# Keep the existing figure ID and filename for the collection.
FIGURE_ID = original.FIGURE_ID + '_with_pair_99'


if __name__ == '__main__':
    run_cli(FIGURE_ID, original.KIND, original.prepare_data, original.draw)
