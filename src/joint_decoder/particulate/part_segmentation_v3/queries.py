"""Independent surface queries against a fixed, already encoded anchor cloud.

Adapted from Stage1's data.preparation.build_query_inputs. Queries join the
surface graph, but never change the encoder samples, anchors or pooling graph.
"""
import numpy as np
from scipy.spatial import cKDTree

from .geometry import build_surface_graph, neighborhood_curvature
from .sampling import surface_normals


def prepare_query_geometry(vertices, faces, reference, points, face_indices,
                           data_config, model_config):
    """Prepare one shared query graph and bounded per-point curvature statistics.

    All coordinates must already use the reference mesh's canonical frame.
    Returned dense indices address reference anchors, not the combined points.
    """
    points = np.asarray(points, np.float32).reshape(-1, 3)
    face_indices = np.asarray(face_indices, np.int64)
    if (not len(points) or face_indices.shape != (len(points),)
            or not np.isfinite(points).all()
            or face_indices.min() < 0 or face_indices.max() >= len(faces)):
        raise ValueError("surface queries require nonempty finite points and aligned source faces")
    base = reference["points"]
    source_faces = reference["point_face_indices"]
    combined = np.concatenate((base, points))
    combined_faces = np.concatenate((source_faces, face_indices))
    graph = build_surface_graph(vertices, faces, combined, combined_faces, data_config.weld_tolerance,
                                threads=data_config.geometry_threads)
    queries = graph.sample_nodes[len(base):]
    anchors = reference["anchor_indices"]
    neighbors, _, near, distance = graph.query_neighborhoods(
        queries, anchors, max(data_config.curvature_neighbors), model_config.dense_neighbors,
        threads=data_config.geometry_threads)
    normals = surface_normals(vertices, faces, combined_faces)
    curvature = neighborhood_curvature(
        combined, normals, points, normals[len(base):], neighbors,
        data_config.curvature_neighbors, threads=data_config.geometry_threads)

    # As in Stage1, coincident anchor queries preserve reference descriptors.
    d, matches = cKDTree(base[anchors]).query(points)
    exact = (d <= 1e-9) & (face_indices == source_faces[anchors[matches]])
    query_normals = normals[len(base):].copy()
    query_normals[exact] = reference["normals"][anchors[matches[exact]]]
    curvature[exact] = reference["curvature"][anchors[matches[exact]]]
    return dict(points=points, normals=query_normals, curvature=curvature,
                dense_indices=near, dense_distances=distance)
