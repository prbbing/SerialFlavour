"""Render the manuscript figures from the bundled data."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

from matplotlib import pyplot as plt

import auxiliary_loss_weights
import data_allocation
import light_jet_rejection
import model_capacity
import training_data_reuse


PLOTS_DIR = Path(__file__).resolve().parents[1]
DRAW_FIGURE = {
    "data_allocation_3m": data_allocation.draw,
    "light_jet_rejection_75_25": light_jet_rejection.draw,
    "training_data_reuse": training_data_reuse.draw,
    "auxiliary_loss_weights": auxiliary_loss_weights.draw,
    "light_jet_rejection_by_model_size": model_capacity.draw,
    "data_allocation_1m_5m": data_allocation.draw,
    "training_data_reuse_1m_5m": training_data_reuse.draw_sizes,
}
FIGURES = ("pipeline", *DRAW_FIGURE)


def render_figure(name: str, output_dir: Path) -> Path:
    """Write PNG and PDF files and return the PNG path for notebook display."""
    output = output_dir / f"{name}.png"
    if name == "pipeline":
        output_dir.mkdir(parents=True, exist_ok=True)
        for target in (output, output.with_suffix(".pdf")):
            source = PLOTS_DIR / "figure" / target.name
            if target.resolve() != source.resolve():
                copyfile(source, target)
        return output

    draw = DRAW_FIGURE[name]
    data_file = PLOTS_DIR / "data" / f"{name}.json"
    data = json.loads(data_file.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(plt.rcParamsDefault):
        figure = draw(data)
        try:
            figure.savefig(output, facecolor="white", dpi=300)
            with plt.rc_context({"pdf.fonttype": 42}):
                figure.savefig(output.with_suffix(".pdf"), facecolor="white")
        finally:
            plt.close(figure)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for PNG and PDF files")
    parser.add_argument("--figure", choices=FIGURES, help="Render one figure")
    options = parser.parse_args()
    plt.switch_backend("Agg")
    for figure in ((options.figure,) if options.figure else FIGURES):
        png = render_figure(figure, options.output_dir)
        print(png, png.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
