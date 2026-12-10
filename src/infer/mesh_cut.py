"""Mesh-only ours 4200 cuts with unchanged triangle coordinates and order."""

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra, maximum_flow
from threadpoolctl import threadpool_limits


def _graph(count, edges, values):
    a, b = edges.T
    return coo_matrix((np.tile(values, 2), (np.r_[a, b], np.r_[b, a])), shape=(count, count)).tocsr()


@njit
def _contract(area, edges, order, limit):
    parent = np.arange(len(area))
    mass = area.copy()
    for i in order:
        a, b = edges[i]
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        while parent[b] != b:
            parent[b] = parent[parent[b]]
            b = parent[b]
        if a == b or mass[a] + mass[b] > limit:
            continue
        if mass[a] < mass[b]:
            a, b = b, a
        parent[b] = a
        mass[a] += mass[b]
    for i in range(len(parent)):
        j = i
        while parent[j] != j:
            j = parent[j]
        parent[i] = j
    return parent


@njit
def _orientation(indptr, indices, parity):
    signs = np.zeros(len(indptr) - 1, np.int8)
    queue = np.empty(len(signs), np.int64)
    for root in range(len(signs)):
        if signs[root] != 0:
            continue
        head, tail = 0, 1
        queue[0], signs[root] = root, 1
        while head < tail:
            face = queue[head]
            head += 1
            for i in range(indptr[face], indptr[face + 1]):
                neighbour = indices[i]
                if signs[neighbour] == 0:
                    signs[neighbour] = signs[face] * parity[i]
                    queue[tail] = neighbour
                    tail += 1
    return signs


def _face_graph(vertices, faces, tri, areas, normals, centres):
    import igl

    adjacent, _ = igl.triangle_triangle_adjacency(faces)
    a, edge_index = np.nonzero(adjacent > np.arange(len(faces))[:, None])
    pairs = np.column_stack((a, adjacent[a, edge_index]))
    edges, lengths, parities = [], [], []
    # Non-manifold input can contain duplicate triangles. Those share three
    # indices and have no unique common edge to score.
    for block in np.array_split(pairs, max(1, (len(pairs) + 249999) // 250000)):
        fa, fb = faces[block[:, 0]], faces[block[:, 1]]
        shared = (fa[:, :, None] == fb[:, None, :]).any(axis=2)
        valid = shared.sum(axis=1) == 2
        fa, fb = fa[valid], fb[valid]
        ids = fa[shared[valid]].reshape(-1, 2)
        a0 = (fa == ids[:, :1]).argmax(axis=1)
        a1 = (fa == ids[:, 1:]).argmax(axis=1)
        b0 = (fb == ids[:, :1]).argmax(axis=1)
        b1 = (fb == ids[:, 1:]).argmax(axis=1)
        flipped = ((a1 - a0) % 3 == 1) == ((b1 - b0) % 3 == 1)
        edges.append(block[valid])
        lengths.append(np.linalg.norm(vertices[ids[:, 0]] - vertices[ids[:, 1]], axis=1))
        parities.append(np.where(flipped, -1, 1).astype(np.int8))
    edges, length, parity = map(np.concatenate, (edges, lengths, parities))

    graph = _graph(len(faces), edges, parity)
    _, components = connected_components(graph, directed=False)
    signs = _orientation(graph.indptr, graph.indices, graph.data)
    a, b = edges.T
    ambiguity = signs[a] * signs[b] != parity
    volumes = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) * signs
    signed_volume = np.bincount(components, weights=volumes)
    signs *= np.where(signed_volume[components] < 0, -1, 1).astype(np.int8)
    fixed = normals * signs[:, None]
    angle = np.arccos(np.clip(np.einsum("ij,ij->i", fixed[a], fixed[b]), -1.0, 1.0))
    concave = np.einsum("ij,ij->i", fixed[a] - fixed[b], centres[a] - centres[b]) < 0
    angle[ambiguity] = 0
    concave[ambiguity] = False
    affinity = np.ones(len(edges))
    affinity[concave] = 0.005 + 0.995 * np.exp(-4 * (angle[concave] / np.deg2rad(25)) ** 2)
    order = np.argsort(angle + concave * np.pi, kind="stable")
    face_nodes = np.unique(_contract(areas, edges, order, areas.sum() * 0.00025),
                           return_inverse=True)[1]
    count = int(face_nodes.max()) + 1
    mass = np.bincount(face_nodes, weights=areas)
    positions = np.column_stack([np.bincount(face_nodes, weights=areas * axis) for axis in centres.T])
    positions /= mass[:, None]
    neighbours = face_nodes[edges]
    kept = neighbours[:, 0] != neighbours[:, 1]
    neighbours = np.sort(neighbours[kept], axis=1)
    keys, inverse = np.unique(neighbours[:, 0] * count + neighbours[:, 1], return_inverse=True)
    return (face_nodes, mass, positions, np.column_stack(divmod(keys, count)),
            np.bincount(inverse, weights=(length * affinity)[kept]),
            np.bincount(inverse, weights=length[kept]))


def _min_cut(base, source_nodes, sink_nodes):
    count = base.shape[0]
    base = base.tocoo()
    rows = np.r_[base.row, np.full(len(source_nodes), count), sink_nodes]
    cols = np.r_[base.col, source_nodes, np.full(len(sink_nodes), count + 1)]
    data = np.r_[base.data, np.full(len(source_nodes) + len(sink_nodes), 10**9)]
    capacity = coo_matrix((data, (rows, cols)), shape=(count + 2, count + 2)).tocsr()
    residual = capacity - maximum_flow(capacity, count, count + 1).flow
    residual.data = residual.data > 0
    residual.eliminate_zeros()
    reachable = breadth_first_order(residual, count, return_predecessors=False)
    mask = np.zeros(count + 2, dtype=bool)
    mask[reachable] = True
    return mask[:count]


def _region_seeds(graph, mass, total):
    seed = np.random.default_rng(7612).choice(len(mass), p=mass / mass.sum())
    distances = []
    used = []
    closest = np.full(len(mass), np.inf)
    weight = np.minimum(mass / np.median(mass), 2) ** 0.25
    for _ in range(min(16, len(mass))):
        distance = dijkstra(graph, indices=seed, directed=False)
        distances.append(distance)
        used.append(seed)
        closest = np.minimum(closest, distance)
        score = closest * weight
        score[mass < total * 1e-6] = -1
        score[used] = -1
        seed = score.argmax()
    return distances


def _ball(distance, area, target):
    order = np.argsort(distance, kind="stable")
    count = np.searchsorted(np.cumsum(area[order]), target) + 1
    return order[:count]


def _stable_regions(edges, mass, positions, cap, lengths, total):
    a, b = edges.T
    weights = np.clip(np.round(cap / max(np.median(cap[cap > 0]), 1e-12) * 1000), 1, 10**7)
    capacity = _graph(len(mass), edges, weights.astype(np.int64))
    travel = np.linalg.norm(positions[a] - positions[b], axis=1) / np.maximum(cap / lengths, 0.04)
    graph = _graph(len(mass), edges, np.maximum(travel, 1e-10))
    clusters = []
    for seed, distance in enumerate(_region_seeds(graph, mass, total)):
        far = np.argmax(np.where(mass > total * 1e-6, distance, -1))
        sinks = _ball(dijkstra(graph, indices=far, directed=False), mass, min(total * 0.008, mass.sum() * 0.1))
        for fraction in (0.004, 0.008):
            sources = _ball(distance, mass, min(total * fraction, mass.sum() * 0.1))
            if np.intersect1d(sources, sinks).size:
                continue
            region = _min_cut(capacity, sources, sinks)
            if mass[region].sum() > mass.sum() * 0.5:
                region = ~region
            area = mass[region].sum()
            if not 0.02 <= area / total <= 0.45:
                continue
            boundary = region[a] != region[b]
            cost = float(cap[boundary].sum() / np.sqrt(area))
            length = float(lengths[boundary].sum() / np.sqrt(area))
            for cluster in clusters:
                initial = cluster[0][0]
                if mass[region & initial].sum() >= 0.85 * mass[region | initial].sum():
                    cluster.append((region, seed, cost, length))
                    break
            else:
                clusters.append([(region, seed, cost, length)])
    accepted = []
    for cluster in clusters:
        region, _, cost, length = min(cluster, key=lambda candidate: candidate[2])
        support = len({candidate[1] for candidate in cluster})
        if support >= 3 and cost <= 0.2 and length <= 0.5:
            accepted.append((support, cost, region))
    return sorted(accepted, key=lambda row: (-row[0], row[1]))


def _dominant_axes(normals, areas):
    rng = np.random.default_rng(912)
    sample = normals[rng.choice(len(areas), min(12000, len(areas)), p=areas / areas.sum())]
    possible = sample[np.linspace(0, len(sample) - 1, min(240, len(sample))).astype(int)]
    first = possible[(np.abs(possible @ sample.T) > 0.985).sum(axis=1).argmax()]
    perpendicular = possible[np.abs(possible @ first) < 0.12]
    second = (perpendicular[(np.abs(perpendicular @ sample.T) > 0.985).sum(axis=1).argmax()]
              if len(perpendicular) else np.eye(3)[np.abs(first).argmin()])
    second = second - first * (second @ first)
    second /= np.linalg.norm(second)
    return np.column_stack([first, second, np.cross(first, second)])


def _is_interior_plate(nodes, face_nodes, areas, normals, projected, mass, extent):
    faces = np.isin(face_nodes, nodes)
    ns, weights = normals[faces], areas[faces]
    covariance = (ns.T * weights) @ ns / weights.sum()
    if np.linalg.eigvalsh(covariance)[-1] <= 0.75:
        return False
    remaining = np.ones(len(mass), dtype=bool)
    remaining[nodes] = False
    bounds = []
    for axis in projected[remaining].T:
        order = np.argsort(axis)
        cumulative = np.cumsum(mass[remaining][order])
        bounds.append(np.interp(np.array([0.005, 0.995]) * cumulative[-1], cumulative, axis[order]))
    low, high = np.asarray(bounds).T
    outside = ((projected[nodes] < low - extent * 0.005)
               | (projected[nodes] > high + extent * 0.005)).any(axis=1)
    return mass[nodes[outside]].sum() / mass[nodes].sum() < 0.15


def _neck_cut_labels(vertices, faces, tri, areas, normals, centres):
    fn, mass, positions, edges, cap, length = _face_graph(vertices, faces, tri, areas, normals, centres)
    _, components = connected_components(_graph(len(mass), edges, np.ones(len(edges))), directed=False)
    component_area = np.bincount(components, weights=mass)
    total = mass.sum()
    order = np.argsort(-component_area)
    labels = np.zeros(len(mass), dtype=np.int64)
    next_label = 1
    for component in order[1:]:
        if component_area[component] >= total * 0.005:
            labels[components == component] = next_label
            next_label += 1

    projected = positions @ _dominant_axes(normals, areas)
    extent = np.ptp(projected, axis=0).max()
    cuts = 0
    for component in order[component_area[order] >= total * 0.02]:
        ids = np.flatnonzero(components == component)
        kept = components[edges[:, 0]] == component
        if not kept.any():
            continue
        local_edges = np.searchsorted(ids, edges[kept])
        region_mass = mass[ids]
        accepted = []
        for _, _, region in _stable_regions(local_edges, region_mass, positions[ids],
                                             cap[kept], length[kept], total):
            if _is_interior_plate(ids[region], fn, areas, normals, projected, mass, extent):
                continue
            if any(region_mass[region & old].sum() > 0.1 * min(region_mass[region].sum(), region_mass[old].sum())
                   for old in accepted):
                continue
            labels[ids[region]] = next_label
            next_label += 1
            cuts += 1
            accepted.append(region)
    return labels[fn], cuts


def vertex_components(count, faces, areas):
    a, b, c = faces.T
    graph = coo_matrix((np.ones(2 * len(a), dtype=bool), (np.r_[a, b], np.r_[b, c])),
                       shape=(count, count)).tocsr()
    _, labels = connected_components(graph, directed=False)
    face_labels = labels[a]
    used, local = np.unique(face_labels, return_inverse=True)
    areas = np.bincount(local, weights=areas, minlength=len(used))
    order = np.argsort(-areas)
    return np.argsort(order)[local], areas[order]


def split_faces(vertices, faces, labels):
    """Duplicate indices per region, preserving input face IDs and positions."""
    keys = labels[:, None] * len(vertices) + faces
    original, inverse = np.unique(keys, return_inverse=True)
    return vertices[original % len(vertices)], inverse.reshape(faces.shape)


def cut_mesh(vertices, faces):
    from .planar_cut import planar_arm

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3
            or not np.isfinite(vertices).all() or not len(faces)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Invalid decoded mesh")
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    areas = np.linalg.norm(cross, axis=1) * 0.5
    good = areas > 0
    if not good.any():
        raise ValueError("Decoded mesh has no positive-area triangles")
    clean = tri[good]
    with threadpool_limits(limits=4):
        labels, cuts = _neck_cut_labels(vertices, faces[good], clean, areas[good],
                                        cross[good] / (2 * areas[good, None]), clean.mean(axis=1))
        planar = False
        if cuts == 0:
            arm = planar_arm(vertices, faces[good], clean, areas[good], cross[good] / (2 * areas[good, None]))
            if arm is not None:
                labels = labels * 2 + arm
                planar = True
    full_labels = np.zeros(len(faces), dtype=np.int64)
    full_labels[good] = labels
    new_v, new_f = split_faces(vertices, faces, full_labels)
    if not np.array_equal(new_v[new_f], tri):
        raise RuntimeError("Mesh cut changed triangle coordinates")
    _, before = vertex_components(len(vertices), faces, areas)
    _, after = vertex_components(len(new_v), new_f, areas)
    return new_v, new_f, {
        "neck_cuts": cuts,
        "planar_cut": planar,
        "macro_components_before": int((before >= areas.sum() * 0.005).sum()),
        "macro_components_after": int((after >= areas.sum() * 0.005).sum()),
        "zero_area_faces": int((~good).sum()),
        "triangle_coordinates_preserved": True,
    }
