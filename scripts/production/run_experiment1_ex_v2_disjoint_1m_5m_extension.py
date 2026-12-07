#!/usr/bin/env python3
"""Run 45/55 through 5/95 with three paper refiners at 1M, then at 5M."""

from run_experiment1_ex_v2_disjoint_3m_extension import REFERENCE, main
from src.parallel_refine.config import GRAPH_107_RECIPE


RECIPES = ("F1_embed", "F3_embed_aux", GRAPH_107_RECIPE)
CAMPAIGNS = tuple(
    (REFERENCE.with_name(f"experiment1_ex_v2_p122k_n{total_m}m_a050_b050.json"), RECIPES)
    for total_m in (1, 5)
)


if __name__ == "__main__":
    raise SystemExit(main(campaigns=CAMPAIGNS, description=__doc__, pin_y_test=True))
