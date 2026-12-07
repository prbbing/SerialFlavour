"""Export the six-working-point allocation scan at 10-point intervals."""

from wp_rejection_3m_width_scan_6wp_100_0_to_5_95 import render


STEM = 'wp_rejection_3m_width_scan_6wp_100_0_to_10_90_10pct'


if __name__ == '__main__':
    render(step=10, stem=STEM)
