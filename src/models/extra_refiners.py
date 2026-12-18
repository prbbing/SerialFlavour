"""Research controls. Keep published feature names and graph defaults unchanged."""

AUX = ("origin", "pair_weighted_embedding", "pair_statistics")
CONTEXT = ("embedding", "origin")
TABULAR_CONTROLS = {
    "DNN-pair-no-stats": ("embedding", "pair_weighted_embedding"),
    "DNN-ori-pair-no-stats": (*CONTEXT, "pair_weighted_embedding"),
    "DNN-embed-double": ("embedding", "embedding"),
    "DNN-jet-ori-pair": ("jet_probability", *AUX),
    "DNN-all": ("jet_probability", "embedding", *AUX),
}

# Each graph variant specifies its node field, hidden width and message layers.
GRAPH_CONTROLS = {
    "DNN-graph-no-stats-mask-2L64": ("valid", 64, 2),
    "DNN-graph-no-stats-origin-2L64": ("origin_probs", 64, 2),
    "DNN-graph-no-stats-2L64": ("track_embedding", 64, 2),
    "DNN-graph-no-stats-1L64": ("track_embedding", 64, 1),
    "DNN-graph-no-stats": ("track_embedding", 48, 1),
    "DNN-graph-no-stats-2L32": ("track_embedding", 32, 2),
    "DNN-graph-no-stats-2L64-jet": ("track_embedding", 64, 2),
}
EXTRA_RECIPES = {
    **TABULAR_CONTROLS,
    **{name: CONTEXT for name in GRAPH_CONTROLS},
    "DNN-graph-no-stats-2L64-jet": ("jet_probability", *CONTEXT),
}


def graph_options(config, recipe):
    options = dict(config)
    if recipe in GRAPH_CONTROLS:
        _, width, layers = GRAPH_CONTROLS[recipe]
        options.update(hidden_dim=width, num_layers=layers)
    return options


def node_field(recipe):
    if recipe in GRAPH_CONTROLS:
        return GRAPH_CONTROLS[recipe][0]
    return "track_embedding"


def needs_origin_probs(recipes):
    return any(node_field(recipe) == "origin_probs" for recipe in recipes)


def node_values(graph, recipe):
    field = node_field(recipe)
    if field == "valid":
        return graph.track_mask[..., None]
    if field == "origin_probs":
        if graph.origin_probs is None:
            raise ValueError(f"{recipe} requires per-track origin probabilities. Regenerate the graph cache.")
        return graph.origin_probs
    return graph.track_embedding
