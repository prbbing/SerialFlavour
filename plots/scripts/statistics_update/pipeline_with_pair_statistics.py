"""Rasterize the vector pipeline diagram distributed with the paper."""

from argparse import ArgumentParser
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUTPUT_DIR = REPO / 'plots' / 'figure'
SOURCE = REPO / 'plots/data/prepared/pipeline_source.pdf'


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    try:
        import pymupdf
    except ImportError:
        parser.exit(1, 'Install pymupdf to rasterize the vector pipeline diagram.')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(SOURCE) as document:
        page, = document
        page.get_pixmap(dpi=384, alpha=True).save(args.output_dir / 'pipeline.png')


if __name__ == '__main__':
    main()
