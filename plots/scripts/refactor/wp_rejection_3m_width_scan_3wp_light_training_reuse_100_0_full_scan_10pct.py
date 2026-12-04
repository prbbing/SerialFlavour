"""Export the full three-working-point reuse comparison at 10-point intervals."""

from wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_full_scan import render


STEM = 'wp_rejection_3m_width_scan_3wp_light_training_reuse_100_0_full_scan_10pct'


if __name__ == '__main__':
    render(step=10, stem=STEM)
