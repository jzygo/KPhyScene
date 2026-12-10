"""Label-free intrinsic mesh graph, multiscale geometry and weighted FPS."""
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError, cKDTree
from .native import native
from .sampling import surface_normals


@dataclass
class SurfaceGraph:
    csr: object
    sample_nodes: np.ndarray
    components: np.ndarray
    metadata: dict

    def neighborhoods(self, anchor_indices, pool_k, graph_k, dense_k, *, threads=1,
                      with_dense=True, dense_query_indices=None):
        """Exact neighborhoods with one shared search per anchor source."""
        nodes = self.sample_nodes[anchor_indices]
        samples = np.full(self.csr.shape[0], -1, np.int64)
        anchors = np.full_like(samples, -1)
        samples[self.sample_nodes] = np.arange(len(self.sample_nodes))
        anchors[nodes] = np.arange(len(nodes))
        # Dense queries at an anchor are self + its nearest other anchors.
        search_k = max(graph_k, dense_k - 1)
        pool_ids, pool_dist, graph_ids, graph_dist = native().anchor_nearest(
            self.csr.indptr.astype(np.int64, copy=False),
            self.csr.indices.astype(np.int64, copy=False),
            self.csr.data.astype(np.float64, copy=False),
            nodes, samples, anchors, pool_k, search_k, threads)
        if not with_dense:
            return {"pool_indices":pool_ids,"pool_distances":pool_dist,
                    "graph_indices":graph_ids[:,:graph_k].copy(),
                    "graph_distances":graph_dist[:,:graph_k].copy()}
        query_indices = (np.arange(len(self.sample_nodes), dtype=np.int64)
                         if dense_query_indices is None else np.asarray(dense_query_indices, np.int64))
        if (query_indices.ndim != 1 or (query_indices < 0).any()
                or (query_indices >= len(self.sample_nodes)).any()):
            raise ValueError("dense query indices must index the sampled point cloud")
        dense_ids = np.full((len(query_indices), dense_k), -1, np.int64)
        dense_dist = np.full(dense_ids.shape, np.inf, np.float32)
        sample_to_anchor = np.full(len(self.sample_nodes), -1, np.int64)
        sample_to_anchor[anchor_indices] = np.arange(len(nodes))
        query_anchors = sample_to_anchor[query_indices]
        at_anchor = query_anchors >= 0
        matched_anchors = query_anchors[at_anchor]
        dense_ids[at_anchor, 0] = matched_anchors
        dense_dist[at_anchor, 0] = 0
        dense_ids[at_anchor, 1:] = graph_ids[matched_anchors, :dense_k-1]
        dense_dist[at_anchor, 1:] = graph_dist[matched_anchors, :dense_k-1]
        remaining = ~at_anchor
        dense_ids[remaining], dense_dist[remaining] = self.nearest(
            self.sample_nodes[query_indices[remaining]], nodes, dense_k, threads=threads)
        return {"pool_indices": pool_ids, "pool_distances": pool_dist,
                "graph_indices": graph_ids[:, :graph_k].copy(),
                "graph_distances": graph_dist[:, :graph_k].copy(),
                "dense_indices": dense_ids, "dense_distances": dense_dist}

    def nearest(self, query_nodes, target_nodes, k, *, exclude_self=False, threads=1):
        targets = np.full(self.csr.shape[0], -1, np.int64)
        targets[target_nodes] = np.arange(len(target_nodes))
        return native().nearest(self.csr.indptr.astype(np.int64, copy=False),
                                self.csr.indices.astype(np.int64, copy=False),
                                self.csr.data.astype(np.float64, copy=False),
                                np.asarray(query_nodes, np.int64), targets, int(k),
                                bool(exclude_self), int(threads))

    def query_neighborhoods(self, query_nodes, anchor_indices, curvature_k, dense_k, *, threads=1):
        """One exact Dijkstra per query for both curvature and dense targets.

        Preserve nearest() ordering, float64 path sums and -1/inf padding. Only
        curvature excludes the source; dense includes exact anchor locations.
        """
        samples = np.full(self.csr.shape[0], -1, np.int64)
        anchors = np.full_like(samples, -1)
        samples[self.sample_nodes] = np.arange(len(self.sample_nodes))
        anchors[self.sample_nodes[anchor_indices]] = np.arange(len(anchor_indices))
        return native().anchor_nearest(
            self.csr.indptr.astype(np.int64, copy=False),
            self.csr.indices.astype(np.int64, copy=False),
            self.csr.data.astype(np.float64, copy=False),
            np.asarray(query_nodes, np.int64), samples, anchors,
            int(curvature_k), int(dense_k), int(threads), True, False)


def build_surface_graph(vertices, faces, points, point_faces, tolerance=0.0, *, threads=1):
    vertices, points = np.asarray(vertices, np.float64), np.asarray(points, np.float64)
    faces, point_faces = np.asarray(faces, np.int64), np.asarray(point_faces, np.int64)
    if (not np.isfinite(vertices).all() or not np.isfinite(points).all()
            or not np.isfinite(tolerance) or tolerance < 0 or len(points) != len(point_faces)):
        raise ValueError("invalid surface graph geometry")
    # Coordinate-only quantization repairs duplicated seam/triangle-soup vertices.
    # Labels, visual IDs and rigid ownership are deliberately unavailable here.
    if tolerance == 0:
        # Preserve indexed connectivity, including coincident vertices created
        # by automatic cuts. Even exact-coordinate welding would undo a cut.
        welded = vertices
        triangles = faces
    else:
        _, first, inverse = np.unique(np.rint(vertices / tolerance).astype(np.int64),
                                      axis=0, return_index=True, return_inverse=True)
        welded = vertices[first]
        triangles = inverse[faces]
    nv = len(welded)
    sample_nodes = nv + np.arange(len(points), dtype=np.int64)
    positions = np.concatenate([welded, points])
    edges = [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
    for corner in range(3):
        edges.append(np.column_stack([sample_nodes, triangles[point_faces, corner]]))
    order = np.argsort(point_faces, kind="stable")
    bounds = np.r_[0, np.flatnonzero(np.diff(point_faces[order])) + 1, len(points)]
    corners_xyz = positions[triangles[point_faces[order[bounds[:-1]]]]]
    directions = corners_xyz[:, 1]-corners_xyz[:, 0]
    face_normals = np.cross(directions, corners_xyz[:, 2]-corners_xyz[:, 0])
    def face_edges(index):
        lo, hi = bounds[index:index+2]
        if hi-lo < 2:
            return [], 0
        ids = order[lo:hi]
        tri = triangles[point_faces[ids[0]]]
        node_ids = np.r_[tri, sample_nodes[ids]]
        xyz = positions[node_ids]
        u = directions[index].copy()
        normal = face_normals[index].copy()
        u = u / max(np.linalg.norm(u), 1e-30)
        normal /= max(np.linalg.norm(normal), 1e-30)
        v = np.array([normal[1]*u[2]-normal[2]*u[1],
                      normal[2]*u[0]-normal[0]*u[2], normal[0]*u[1]-normal[1]*u[0]])
        uv = np.column_stack([(xyz-xyz[0]) @ u, (xyz-xyz[0]) @ v])
        try:
            simplices = Delaunay(uv).simplices
            return [node_ids[simplices[:, [a,b]]] for a,b in ((0,1),(1,2),(2,0))], 0
        except QhullError:
            # All added segments remain inside this source triangle. Degenerate
            # welded faces retain their original source-point corner attachments.
            _, near = cKDTree(xyz).query(xyz, k=min(9, len(xyz)))
            return [np.column_stack([np.repeat(node_ids, near.shape[1]-1),
                                     node_ids[near[:, 1:].reshape(-1)]])], 1

    # Qhull releases the GIL. Parallelize only large faces, retaining the same
    # per-face triangulations and collection order; small faces stay in-process.
    large = np.flatnonzero(np.diff(bounds) >= 256)
    parallel = {}
    if threads > 1 and len(large) > 1:
        with ThreadPoolExecutor(max_workers=min(threads, len(large))) as pool:
            results = pool.map(face_edges, large)
            parallel = dict(zip(large, results))
    fallback_faces = 0
    for index in np.flatnonzero(np.diff(bounds) > 1):
        added, fallback = parallel[index] if index in parallel else face_edges(index)
        edges.extend(added)
        fallback_faces += fallback
    edges = np.concatenate(edges)
    edges.sort(axis=1)
    edges = unique_index_pairs(edges[edges[:,0] != edges[:,1]])
    lengths = np.linalg.norm(positions[edges[:,0]]-positions[edges[:,1]], axis=1)
    # Positive floor also prevents zero-weight cycles for coincident samples.
    lengths = np.maximum(lengths, 1e-12)
    csr = coo_matrix((np.r_[lengths, lengths],
                      (np.r_[edges[:,0], edges[:,1]], np.r_[edges[:,1], edges[:,0]])),
                     shape=(len(positions), len(positions))).tocsr()
    _, labels = connected_components(csr, directed=False)
    _, components = np.unique(labels[sample_nodes], return_inverse=True)
    return SurfaceGraph(csr, sample_nodes, components.astype(np.int64), {
        "original_vertices": len(vertices), "welded_vertices": nv,
        "welding_enabled": bool(tolerance > 0), "weld_tolerance": float(tolerance),
        "graph_nodes": len(positions), "graph_edges": len(edges),
        "sampled_components": int(components.max())+1,
        "triangulation_fallback_faces": fallback_faces})


def unique_index_pairs(pairs):
    """Lexicographic unique integer pairs without sorting NumPy record rows.

    Node IDs are nonnegative. Packing two uint32 IDs into one uint64 preserves
    exactly the old lexicographic order while halving the sorting payload.
    Keep the general implementation for meshes exceeding that index range.
    """
    pairs = np.asarray(pairs, np.int64).reshape(-1, 2)
    if not len(pairs):
        return pairs.copy()
    if pairs.min() < 0 or pairs.max() >= 2**32:
        return np.unique(pairs, axis=0)
    packed = (pairs[:, 0].astype(np.uint64) << np.uint64(32)) | pairs[:, 1].astype(np.uint64)
    packed = np.unique(packed)
    return np.column_stack((packed >> np.uint64(32), packed & np.uint64(0xffffffff))).astype(np.int64)


def neighborhood_curvature(points, normals, queries, query_normals, neighbors,
                           scales=(16, 32, 64), *, threads=1):
    """Float64 centered moments with bounded scratch space and LAPACK eigenvalues."""
    covariance, dispersion, counts = native().curvature_moments(
        np.asarray(points, np.float64), np.asarray(normals, np.float64),
        np.asarray(queries, np.float64), np.asarray(query_normals, np.float64),
        np.asarray(neighbors, np.int64), np.asarray(scales, np.int64), int(threads))
    eigen = np.maximum(np.linalg.eigvalsh(covariance), 0)
    variation = eigen[..., 0] / eigen.sum(-1).clip(1e-18)
    variation[counts < 3] = 0
    features = np.empty((len(queries), 2*len(scales)), np.float32)
    features[:, 0::2], features[:, 1::2] = variation, dispersion
    return features


def curvature_features(points, normals, neighbors, scales=(16,32,64), *, threads=1):
    """PCA variation and unoriented normal dispersion at each geodesic scale."""
    features = neighborhood_curvature(points, normals, points, normals, neighbors,
                                      scales, threads=threads)
    raw = sum(weight*(features[:,2*s] + features[:,2*s+1])
              for s,weight in enumerate((1.,.5,.25)))
    scale = max(float(np.percentile(raw,99)), 1e-3)
    score = np.clip(raw/scale,0,1).astype(np.float32)
    return features, score


def component_quotas(components, weights, count):
    sizes = np.bincount(components)
    masses = np.bincount(components, weights=weights)
    if count > sizes.sum() or count < 1:
        raise ValueError("FPS budget must be between 1 and the number of points")
    quotas = np.zeros(len(sizes), np.int64)
    if len(sizes) > count:
        priority = np.argsort(-masses, kind="stable")[:count]
        quotas[priority] = 1
        return quotas
    quotas[:] = 1
    remaining = count - len(sizes)
    while remaining:
        available = sizes-quotas
        active = available > 0
        share = masses*active
        ideal = remaining*share/share.sum()
        add = np.minimum(np.floor(ideal).astype(np.int64), available)
        if not add.any():
            order = np.argsort(-(ideal-np.floor(ideal)),kind="stable")
            order = order[active[order]][:remaining]
            add[order] = 1
        quotas += add
        remaining -= int(add.sum())
    return quotas


def curvature_fps(points, score, components, count=4096, strength=3.):
    weights = (1+strength*np.asarray(score)).astype(np.float32)
    quotas = component_quotas(components,weights,count)
    return np.asarray(native().fps(np.asarray(points,np.float32),weights,
                                  np.asarray(components,np.int64),quotas),np.int64)


def prepare_reference_features(vertices, faces, points, point_faces, data_config):
    """Calculate normals and multiscale curvature on the sampled surface."""
    normals = surface_normals(vertices, faces, point_faces)
    threads = data_config.geometry_threads
    graph = build_surface_graph(vertices,faces,points,point_faces,data_config.weld_tolerance,
                                threads=threads)
    curve_ids,_ = graph.nearest(graph.sample_nodes,graph.sample_nodes,
                               max(data_config.curvature_neighbors),exclude_self=True,threads=threads)
    curvature,score = curvature_features(points,normals,curve_ids,data_config.curvature_neighbors,
                                        threads=threads)
    return graph, dict(normals=normals, curvature=curvature, curvature_score=score), curve_ids


def prepare_geometry(vertices, faces, points, point_faces, data_config, model_config,
                     *, with_neighbors=True, with_dense=True, return_graph=False,
                     dense_query_indices=None):
    began = time.monotonic()
    graph, result, curve_ids = prepare_reference_features(vertices, faces, points, point_faces, data_config)
    threads = data_config.geometry_threads
    score = result["curvature_score"]
    anchors = curvature_fps(points,score,graph.components,model_config.num_anchors,
                            data_config.curvature_strength)
    result.update(anchor_indices=anchors, components=graph.components)
    if return_graph:
        result.update(surface_graph=graph, local_indices=curve_ids[:, :32].copy())
    if with_neighbors:
        result.update(graph.neighborhoods(anchors, model_config.pool_neighbors,
            model_config.graph_neighbors, model_config.dense_neighbors, threads=threads,
            with_dense=with_dense, dense_query_indices=dense_query_indices))
    covered = np.isin(graph.components,np.unique(graph.components[anchors]))
    result["diagnostics"] = {**graph.metadata,
        "anchor_points":len(anchors),"component_point_coverage":float(covered.mean()),
        "curvature_before_mean":float(score.mean()),
        "curvature_after_mean":float(score[anchors].mean()),
        "geometry_seconds":time.monotonic()-began}
    return result
