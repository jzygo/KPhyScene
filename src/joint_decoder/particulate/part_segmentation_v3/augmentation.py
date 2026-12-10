"""Align delivered meshes to +Z up, augment yaw, then normalize object space."""
import numpy as np


def normalize_mesh(vertices, *, rotation=None, bound=1.0, source_up_axis="+Z", faces=None):
    """Convert source up before rotation, AABB centering and unit-radius scaling.

    Frame transforms map directly between the delivered asset and local space,
    including the fixed source-axis conversion. Already Z-up inputs stay Z-up.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("vertices must be finite, nonempty [N,3]")
    if source_up_axis not in {"+Y", "+Z"}:
        raise ValueError("source_up_axis must be +Y or +Z")
    source_to_upright = (np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
                         if source_up_axis == "+Y" else np.eye(3))
    augmentation_rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
    rotation = augmentation_rotation @ source_to_upright
    rotated = vertices @ rotation.T
    lower, upper = rotated.min(0), rotated.max(0)
    center = (lower + upper) / 2
    extent = np.linalg.norm(rotated - center, axis=1).max()
    if extent <= 0 or not 0 < bound <= 1:
        raise ValueError("nonzero mesh extent and bound in (0,1] required")
    scale = bound / extent
    local = (rotated - center) * scale
    output = local.astype(np.float32)
    if faces is not None:
        # Tiny valid faces can collapse when normalized coordinates round to
        # float32. Retain float64 mesh vertices only for those objects; sampled
        # points and all model inputs still use their existing float32 dtypes.
        triangles = output[np.asarray(faces)].astype(np.float64)
        normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
        if (np.linalg.norm(normals, axis=1) == 0).any():
            output = local
    matrix = np.eye(4)
    matrix[:3, :3] = scale * rotation
    matrix[:3, 3] = -scale * center
    return output, {
        "local_from_asset": matrix.tolist(), "asset_from_local": np.linalg.inv(matrix).tolist(),
        "rotation": rotation.tolist(), "bbox_center_rotated": center.tolist(), "scale": float(scale),
        "augmentation_rotation": augmentation_rotation.tolist(),
        "source_up_axis": source_up_axis, "up_axis": "+Z",
    }


def augment_mesh(vertices, rng, config, *, training=True, source_up_axis="+Z"):
    """Uniform training yaw in [0, 2*pi); fixed up, centering and scale."""
    rotation = None
    if training:
        angle = rng.uniform(0., 2 * np.pi)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    return normalize_mesh(vertices, rotation=rotation, bound=config.canonical_bound,
                          source_up_axis=source_up_axis)
