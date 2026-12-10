"""Query-independent surface topology and bounded-memory PAT point mappings."""
from dataclasses import dataclass
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError
import torch

from ..part_segmentation_v3.config import DataConfig
from ..part_segmentation_v3.geometry import (
    component_quotas, prepare_reference_features, unique_index_pairs,
)
from ..part_segmentation_v3.sampling import sample_reference_cloud, surface_normals
from .native import native


def _barycentric(points, corners):
    u, v, w = corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0], points-corners[:, 0]
    uu, uv, vv = (u*u).sum(-1), (u*v).sum(-1), (v*v).sum(-1)
    wu, wv = (w*u).sum(-1), (w*v).sum(-1)
    denominator = np.maximum(uu*vv-uv*uv, 1e-30)
    b, c = (vv*wu-uv*wv)/denominator, (uu*wv-uv*wu)/denominator
    return np.column_stack((1-b-c, b, c))


@dataclass
class ReferenceSurface:
    positions: np.ndarray
    triangles: np.ndarray
    sample_nodes: np.ndarray
    csr: object
    edges: np.ndarray
    components: np.ndarray
    single_nodes: np.ndarray
    multiple: dict
    triangulation_fallbacks: int = 0

    def attachments(self, points, face_indices):
        """Locate in a fixed subdivision, without inserting query nodes."""
        points = np.asarray(points, np.float64)
        faces = np.asarray(face_indices, np.int64)
        nodes = self.triangles[faces].copy()
        single = self.single_nodes[faces] >= 0
        if single.any():
            corners = self.positions[nodes[single]]
            center = self.single_nodes[faces[single]]
            anchor_bary = _barycentric(self.positions[center], corners)
            query_bary = _barycentric(points[single], corners)
            omitted = np.argmin(query_bary / np.maximum(anchor_bary, 1e-20), axis=1)
            source = nodes[single]
            row = np.arange(len(source))
            nodes[single] = np.column_stack((source[row, (omitted+1) % 3],
                                             source[row, (omitted+2) % 3], center))
        # Only multiply-sampled faces need Qhull point location. Sort once and
        # process each face in a bounded vectorized call, including dense boxes.
        selected = np.flatnonzero(np.isin(faces, list(self.multiple)))
        if len(selected):
            order = selected[np.argsort(faces[selected], kind="stable")]
            boundaries = np.r_[0, np.flatnonzero(np.diff(faces[order]))+1, len(order)]
            for lo, hi in zip(boundaries[:-1], boundaries[1:]):
                rows = order[lo:hi]
                node_ids, origin, u, v, triangulation = self.multiple[int(faces[rows[0]])]
                relative = points[rows]-origin
                uv = np.column_stack((relative @ u, relative @ v))
                simplex = triangulation.find_simplex(uv, tol=1e-6)
                valid = simplex >= 0
                found = simplex[valid]
                transform = triangulation.transform[found]
                bary2 = np.einsum('nij,nj->ni', transform[:, :2], uv[valid]-transform[:, 2])
                bary = np.column_stack((bary2, 1-bary2.sum(1)))
                boundary = np.abs(bary) <= 2e-6
                at_vertex = boundary.sum(1) >= 2
                # Qhull uses the preceding query to seed its walk. On a shared
                # edge it can return either face, so canonically pick the lower
                # simplex ID instead of making geometry depend on query order.
                neighbor = triangulation.neighbors[found]
                candidates = np.where(boundary & (neighbor >= 0), neighbor, found[:, None])
                canonical = np.minimum(found, candidates.min(1))
                attached = node_ids[triangulation.simplices[canonical]]
                if at_vertex.any():
                    vertex = node_ids[triangulation.simplices[found[at_vertex]]]
                    exact = vertex[np.arange(len(vertex)), bary[at_vertex].argmax(1)]
                    attached[at_vertex] = exact[:, None]
                nodes[rows[valid]] = attached
                # Tiny float32 boundary errors use original face corners; no
                # foreign face or Euclidean neighbor is ever substituted.
        return nodes


def build_reference_surface(vertices, faces, points, point_faces, tolerance=0.0):
    vertices, points = np.asarray(vertices, np.float64), np.asarray(points, np.float64)
    faces, point_faces = np.asarray(faces, np.int64), np.asarray(point_faces, np.int64)
    if tolerance > 0:
        _, first, inverse = np.unique(np.rint(vertices/tolerance).astype(np.int64),
                                      axis=0, return_index=True, return_inverse=True)
        vertices, triangles = vertices[first], inverse[faces]
    else:
        triangles = faces.copy()
    sample_nodes = len(vertices)+np.arange(len(points), dtype=np.int64)
    positions = np.concatenate((vertices, points))
    edges = [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
    single_nodes = np.full(len(faces), -1, np.int64)
    multiple = {}
    fallbacks = 0
    order = np.argsort(point_faces, kind="stable")
    boundaries = np.r_[0, np.flatnonzero(np.diff(point_faces[order]))+1, len(points)]
    counts = np.diff(boundaries)
    singles = order[boundaries[:-1][counts == 1]]
    single_faces = point_faces[singles]
    single_nodes[single_faces] = sample_nodes[singles]
    edges.append(np.column_stack((np.repeat(sample_nodes[singles], 3),
                                  triangles[single_faces].reshape(-1))))
    # Cross products share one vectorized call; the per-face projections and
    # Qhull inputs below retain their original arithmetic and ordering.
    multiple_groups = np.flatnonzero(counts > 1)
    corners_xyz = positions[triangles[point_faces[order[boundaries[multiple_groups]]]]]
    directions = corners_xyz[:, 1]-corners_xyz[:, 0]
    face_normals = np.cross(directions, corners_xyz[:, 2]-corners_xyz[:, 0])
    for group, u, normal in zip(multiple_groups, directions, face_normals):
        lo, hi = boundaries[group:group+2]
        ids = order[lo:hi]
        face = int(point_faces[ids[0]])
        corners = triangles[face]
        node_ids = np.r_[corners, sample_nodes[ids]]
        xyz = positions[node_ids]
        # Coalesce coincident nodes within this source face only. Duplicate
        # reference samples retain a short attachment to their representative.
        _, first, inverse = np.unique(xyz, axis=0, return_index=True, return_inverse=True)
        representatives = node_ids[first]
        duplicate = representatives[inverse] != node_ids
        if duplicate.any():
            edges.append(np.column_stack((node_ids[duplicate], representatives[inverse[duplicate]])))
        length = np.linalg.norm(normal)
        if length < 1e-20:
            # Such faces have zero surface measure and no uniform reference
            # samples in normal data. Preserve indexed attachments if supplied.
            edges.append(np.column_stack((sample_nodes[ids], np.full(len(ids), corners[0]))))
            continue
        u /= max(np.linalg.norm(u), 1e-30)
        a = normal/length
        v = np.array([a[1]*u[2]-a[2]*u[1], a[2]*u[0]-a[0]*u[2],
                      a[0]*u[1]-a[1]*u[0]])
        origin = xyz[0]
        relative = positions[representatives]-origin
        uv = np.column_stack((relative @ u, relative @ v))
        try:
            triangulation = Delaunay(uv)
        except QhullError:
            # QJ resolves nearly-collinear input without adding any foreign
            # vertex or cross-face edge. All segments stay in the source face.
            triangulation = Delaunay(uv, qhull_options='QJ Qbb Qc Q12')
            fallbacks += 1
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edges.append(representatives[triangulation.simplices[:, [a, b]]])
        multiple[face] = (representatives, origin, u, v, triangulation)
    pairs = np.concatenate(edges)
    pairs.sort(axis=1)
    pairs = unique_index_pairs(pairs[pairs[:, 0] != pairs[:, 1]])
    lengths = np.maximum(np.linalg.norm(positions[pairs[:, 0]]-positions[pairs[:, 1]], axis=1), 1e-12)
    csr = coo_matrix((np.r_[lengths, lengths],
                      (np.r_[pairs[:, 0], pairs[:, 1]], np.r_[pairs[:, 1], pairs[:, 0]])),
                     shape=(len(positions), len(positions))).tocsr()
    _, components = connected_components(csr, directed=False)
    return ReferenceSurface(positions, triangles, sample_nodes, csr, pairs,
                            components, single_nodes, multiple, fallbacks)


def _curvature_score(curvature):
    raw = sum(weight*(curvature[:, 2*s]+curvature[:, 2*s+1])
              for s, weight in enumerate((1., .5, .25)))
    return np.clip(raw/max(float(np.percentile(raw, 99)), 1e-3), 0, 1)


def prepare_pat_graph_geometry(vertices, faces, query_points, query_faces, config):
    """Build PAT graph inputs for an encoder that does not supply mesh geometry."""
    data_config = DataConfig()
    local_vertices, local_queries, points, point_faces = sample_reference_cloud(
        vertices, faces, query_points, data_config)
    _, reference, _ = prepare_reference_features(local_vertices, faces, points, point_faces, data_config)
    reference.update(points=points, point_face_indices=point_faces,
                     query_normals=surface_normals(local_vertices, faces, query_faces))
    return prepare_pat_graph(local_vertices, faces, reference, local_queries, query_faces,
                             config, data_config.weld_tolerance)


def prepare_pat_graph(vertices, faces, reference, query_points, query_faces, config, tolerance=0.0):
    began = time.perf_counter()
    surface = build_reference_surface(vertices, faces, reference["points"],
                                      reference["point_face_indices"], tolerance)
    csr = surface.csr
    args = (csr.indptr.astype(np.int64), csr.indices.astype(np.int64), csr.data.astype(np.float64))
    sampled_components = surface.components[surface.sample_nodes]
    _, groups = np.unique(sampled_components, return_inverse=True)
    score = _curvature_score(reference["curvature"])
    importance = 1+config["curvature_strength"]*score
    count = min(config["num_anchors"], len(score))
    quotas = component_quotas(groups, importance, count)
    anchors = np.asarray(native().fps(*args, surface.sample_nodes, importance, groups, quotas))
    anchor_nodes = surface.sample_nodes[anchors]
    near, distance = native().nearest(*args, anchor_nodes, 3)
    near, distance = np.asarray(near), np.asarray(distance)
    owner = near[:, 0]
    owners = owner[surface.edges]
    valid = (owners >= 0).all(1) & (owners[:, 0] != owners[:, 1])
    pairs = owners[valid].copy()
    pairs.sort(axis=1)
    pairs = unique_index_pairs(pairs)
    directed = np.concatenate((pairs, pairs[:, ::-1]))
    if len(directed):
        directed = directed[np.lexsort((directed[:, 1], directed[:, 0]))]
    rows = np.r_[0, np.cumsum(np.bincount(directed[:, 0], minlength=count))].astype(np.int64)
    edge_distance = np.asarray(native().edge_distances(*args, anchor_nodes, rows,
                              directed[:, 1], config["geometry_threads"]))
    scale = np.full(count, 1e-4, np.float32)
    ref_owner = owner[surface.sample_nodes]
    ref_distance = distance[surface.sample_nodes, 0]
    for a in range(count):
        selected = ref_distance[ref_owner == a]
        if len(selected):
            scale[a] = max(float(np.percentile(selected, 90)), 1e-4)

    # A query is a virtual leaf attached to its three fixed simplex vertices.
    # Top-3 at each endpoint suffice for top-3 in this leaf-attachment metric.
    points = np.asarray(query_points, np.float32)
    nodes = surface.attachments(points, query_faces)
    leg = np.linalg.norm(surface.positions[nodes]-points[:, None], axis=-1)
    candidates = near[nodes].reshape(len(points), 9).copy()
    candidate_distance = (distance[nodes]+leg[:, :, None]).reshape(len(points), 9)
    candidate_distance[candidates < 0] = np.inf
    query_near = np.full((len(points), 3), -1, np.int64)
    query_distance = np.full((len(points), 3), np.inf, np.float32)
    for j in range(3):
        # Deterministic distance/anchor-ID ordering even at equal distances.
        sort = np.lexsort((candidates, candidate_distance), axis=1)[:, 0]
        row = np.arange(len(points))
        picked, picked_distance = candidates[row, sort], candidate_distance[row, sort]
        finite = np.isfinite(picked_distance)
        query_near[finite, j], query_distance[finite, j] = picked[finite], picked_distance[finite]
        candidate_distance[candidates == picked[:, None]] = np.inf
    query_owner = query_near[:, 0].copy()
    adjacency = np.eye(count, dtype=bool)
    adjacency[directed[:, 0], directed[:, 1]] = True
    allowed = ((query_near >= 0) & (query_owner[:, None] >= 0)
               & adjacency[query_owner.clip(0)[:, None], query_near.clip(0)])
    query_near[~allowed] = -1
    # Stable Gaussian interpolation, including tiny regions and exact anchors.
    logits = -.5*(query_distance/scale[query_near.clip(0)])**2
    logits[~allowed] = -np.inf
    maximum = np.max(logits, axis=1, keepdims=True)
    maximum[~np.isfinite(maximum)] = 0
    weights = np.exp(logits-maximum)
    exact = (query_distance <= 1e-9) & allowed
    has_exact = exact.any(1)
    weights[has_exact] = exact[has_exact]
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-30)
    # Owner grouping is static across both graph layers and checkpoint replay.
    pool_order = np.argsort(query_owner, kind="stable").astype(np.int64)
    safe_owner = query_owner.clip(0)
    delta = (points-reference["points"][anchors][safe_owner])/scale[safe_owner, None]
    normal = reference["query_normals"]
    normal_dot = np.abs((normal*reference["normals"][anchors][safe_owner]).sum(-1)).clip(0, 1)
    radial = np.where(query_owner >= 0, query_distance[:, 0]/scale[safe_owner], 0)
    # Self edges ensure finite segment softmax for single-anchor components.
    edge_index = np.concatenate((directed, np.column_stack((np.arange(count), np.arange(count)))))
    edge_distance = np.r_[edge_distance, np.zeros(count, np.float32)]
    source, target = edge_index.T
    p, n, c = (reference[key][anchors] for key in ("points", "normals", "curvature"))
    edge_scale = np.maximum((scale[source]+scale[target])*.5, 1e-4)
    edge_delta = p[target]-p[source]
    edge_geometry = np.column_stack((edge_delta/edge_scale[:, None], edge_distance/edge_scale,
        np.linalg.norm(edge_delta, axis=-1)/np.maximum(edge_distance, 1e-8),
        np.abs((n[source]*n[target]).sum(-1)).clip(0, 1), c[target]-c[source])).astype(np.float32)
    result = dict(anchor_indices=anchors, anchor_components=groups[anchors],
        anchor_geometry=np.concatenate((p, n, c), -1), anchor_scale=scale,
        edge_index=edge_index.T, edge_geometry=edge_geometry,
        pool_owner=query_owner, pool_order=pool_order,
        pool_geometry=np.column_stack((delta, normal, radial, normal_dot)).astype(np.float32),
        interp_indices=query_near, interp_weights=weights.astype(np.float32))
    output = {key: torch.from_numpy(np.ascontiguousarray(value)) for key, value in result.items()}
    output["diagnostics"] = dict(seconds=time.perf_counter()-began,
        reference_nodes=csr.shape[0], reference_edges=len(surface.edges), anchors=count,
        anchor_edges=len(directed), sampled_components=len(quotas),
        triangulation_fallbacks=surface.triangulation_fallbacks,
        covered_reference_fraction=float((ref_owner >= 0).mean()),
        covered_query_fraction=float((query_owner >= 0).mean()))
    return output
