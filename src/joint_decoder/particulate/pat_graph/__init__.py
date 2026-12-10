"""Optional PAT graph branch, independent of the frozen segmentation encoder."""


def graph_config(values=None):
    # The disabled path must not import geometry/native code or consume RNG.
    if not values or not values.get("enabled", False):
        return None
    result = dict(enabled=True, after_layers=[2, 4], num_anchors=512,
                  hidden_dim=256, num_heads=8, chunk_size=4096,
                  geometry_threads=1, curvature_strength=3.0,
                  train_point_counts=[2048, 4096],
                  train_point_probabilities=[0.75, 0.25],
                  checkpoint_point_ffn_4096=False)
    unknown = set(values) - set(result)
    if unknown:
        raise ValueError(f"Unknown pat_graph options: {sorted(unknown)}")
    result.update(dict(values))
    for key in ("num_anchors", "hidden_dim", "num_heads", "chunk_size", "geometry_threads"):
        if not isinstance(result[key], int) or result[key] < 1:
            raise ValueError(f"pat_graph.{key} must be a positive integer")
    if result["hidden_dim"] % result["num_heads"]:
        raise ValueError("pat_graph.hidden_dim must be divisible by num_heads")
    import math
    if not math.isfinite(result['curvature_strength']) or result['curvature_strength'] < 0:
        raise ValueError('pat_graph.curvature_strength must be finite and nonnegative')
    if list(result["after_layers"]) != [2, 4]:
        raise ValueError("PAT graph insertion layers must be [2, 4]")
    if (list(result["train_point_counts"]) != [2048, 4096]
            or list(result["train_point_probabilities"]) != [0.75, 0.25]):
        raise ValueError("PAT graph training requires 75% 2048 and 25% 4096 points")
    return result
