"""Paper refiner names and the IDs used by previously published artifacts."""

# Output-directory segments are stable across public name changes.
_OUTPUT_IDS = {
    "DNN-aux": "F0_aux",
    "DNN-embed": "F1_embed",
    "DNN-embed-double": "F1_double",
    "DNN-origin": "F2_origin",
    "DNN-pair-no-statistics": "F2_vertex",
    "DNN-pair": "DNN-pair-99",
    "DNN-jet-aux": "F2_jet_aux",
    "DNN-ori-pair": "F3_embed_aux",
    "DNN-ori-pair-104": "F3_embed_aux_104",
    "DNN-jet-embed-aux": "F4_all",
    "DNN-graph-mask": "FG0",
    "DNN-graph-origin": "FG1",
    "DNN-graph-2layer": "FG2",
    "DNN-graph-1layer": "FG2s",
    "DNN-graph-104": "FG1_48d",
    "DNN-graph-2layer-32d": "FG2_32d",
    "DNN-graph-2layer-jet": "FG4",
    "DNN-graph": "DNN-graph-107",
}
LEGACY_REFINER_NAMES = {output_id: name for name, output_id in _OUTPUT_IDS.items()}
LEGACY_REFINER_NAMES.update({
    "F1O": "DNN-origin",
    "F1V": "DNN-pair-no-statistics",
    "F1OJ": "embed-origin-jet-context",
    "F2_origin_pair_stats": "embed-origin-pair-statistics-context",
})


def canonical_refiner_name(recipe: str) -> str:
    """Resolve a historical name supplied by a caller or artifact."""
    return LEGACY_REFINER_NAMES.get(recipe, recipe)


def refiner_output_id(recipe: str) -> str:
    """Use the original on-disk identity for checkpoints and evaluation results."""
    name = canonical_refiner_name(recipe)
    return _OUTPUT_IDS.get(name, name)
