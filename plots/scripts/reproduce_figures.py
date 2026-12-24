"""Render the manuscript figures from the bundled data."""

import argparse
from pathlib import Path
from shutil import copyfile

from matplotlib import pyplot as plt

import auxiliary_loss_weights
import data_allocation
import light_jet_rejection
import model_capacity
import training_data_reuse


PLOTS_DIR = Path(__file__).resolve().parents[1]
RENDERERS = {
    "data_allocation_3m": data_allocation.render,
    "light_jet_rejection_75_25": light_jet_rejection.render,
    "training_data_reuse": training_data_reuse.render,
    "auxiliary_loss_weights": auxiliary_loss_weights.render,
    "light_jet_rejection_by_model_size": model_capacity.render,
    "data_allocation_1m_5m": data_allocation.render,
    "training_data_reuse_1m_5m": training_data_reuse.render,
}
FIGURES = ("pipeline", *RENDERERS)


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

    return RENDERERS[name](name, output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for PNG and PDF files")
    parser.add_argument("--figure", choices=FIGURES, help="Render one figure")
    options = parser.parse_args()
    plt.switch_backend("Agg")
    for name in ((options.figure,) if options.figure else FIGURES):
        png = render_figure(name, options.output_dir)
        print(png, png.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
