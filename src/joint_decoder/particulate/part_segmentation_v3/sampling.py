"""Area-uniform mesh surface sampling with exact source-face correspondence."""
import numpy as np

from .augmentation import normalize_mesh


def surface_normals(vertices, faces, face_indices):
    """Unit source-face normals in the same frame as the sampled points."""
    triangles = np.asarray(vertices, dtype=np.float64)[np.asarray(faces)[face_indices]]
    normals = np.cross(triangles[:, 1] - triangles[:, 0],
                       triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths <= 0).any():
        raise ValueError("sampled faces must have finite nonzero normals")
    return (normals / lengths).astype(np.float32)


def sample_surface(vertices, faces, count, rng):
    vertices, faces = np.asarray(vertices, dtype=np.float64), np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= len(vertices) or count < 1):
        raise ValueError("finite vertices, valid triangles and positive point count required")
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=-1)
    if not np.isfinite(areas).all() or areas.sum() <= 0:
        raise ValueError("mesh has no finite positive-area surface")
    face_indices = rng.choice(len(faces), size=count, p=areas / areas.sum())
    uv = rng.random((count, 2))
    reflected = uv.sum(-1) > 1
    uv[reflected] = 1 - uv[reflected]
    selected = triangles[face_indices]
    points = (selected[:, 0] + uv[:, :1] * (selected[:, 1] - selected[:, 0])
              + uv[:, 1:] * (selected[:, 2] - selected[:, 0]))
    return points.astype(np.float32), face_indices


def sample_reference_cloud(vertices, faces, query_points, data_config):
    local_vertices, frame = normalize_mesh(vertices, bound=data_config.canonical_bound, faces=faces)
    matrix = np.asarray(frame["local_from_asset"])
    local_queries = (np.asarray(query_points) @ matrix[:3, :3].T + matrix[:3, 3]).astype(np.float32)
    # Derive the generator from NumPy's seeded worker RNG.
    rng = np.random.default_rng(np.random.randint(0, 2**32))
    points, point_faces = sample_surface(local_vertices, faces, data_config.num_points, rng)
    return local_vertices, local_queries, points, point_faces

