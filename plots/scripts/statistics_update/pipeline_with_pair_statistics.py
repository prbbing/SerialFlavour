"""Render the pipeline schematic with the 99-input DNN-pair specification."""
from argparse import ArgumentParser
from pathlib import Path
import re
import subprocess

REPO = Path(__file__).resolve().parents[3]
OUTPUT_DIR = REPO / 'plots' / 'figure'
SOURCE = REPO / 'local/figures_rename/figure/pipeline.svg'


def prepare_svg():
    svg = SOURCE.read_text(encoding='utf-8')
    labels = {
        'Inputs can include:': 'DNN-pair (99 inputs)',
        '• jet probabilities': '• Global jet embedding (48)',
        '• auxiliary-task outputs': '• Pair-weighted embedding (48)',
        '• pooled track representation': '• Pair mean, max and sum (3)',
    }
    for old, new in labels.items():
        pattern = r'(>\s*)' + re.escape(old) + r'(\s*</text>)'
        svg, count = re.subn(pattern, lambda match: match[1] + new + match[2], svg)
        if count != 1:
            raise ValueError(f'Expected one schematic label: {old}')
    connections = '''
  <path d="M 660 290 H 1050 Q 1100 290 1130 335" class="arrow-soft"/>
  <text x="890" y="281" text-anchor="middle" class="tiny">Global pooling</text>
  <path d="M 1020 552 C 1090 552, 1085 445, 1130 445" class="arrow-soft"/>
'''
    svg, count = re.subn(r'<!-- Heads -> Refiner -->.*?(?=<!-- Refined output -->)',
                         lambda _: connections, svg, flags=re.S)
    if count != 1:
        raise ValueError('Expected one set of schematic refiner connections')
    return svg


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    sharp = (Path.home() / '.cache/codex-runtimes/codex-primary-runtime'
             / 'dependencies/node/node_modules/sharp')
    render = """
const fs = require('node:fs');
const sharp = require(process.argv[1]);
sharp(fs.readFileSync(0), {density: 180}).png().toFile(process.argv[2])
  .catch(error => { console.error(error); process.exitCode = 1; });
"""
    subprocess.run(['node', '-e', render, str(sharp), str(output_dir / 'pipeline.png')],
                   input=prepare_svg(), encoding='utf-8', check=True)


if __name__ == '__main__':
    main()
