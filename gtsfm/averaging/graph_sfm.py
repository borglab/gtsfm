"""Graph-based image clustering and spanning-tree sub-model merging (GraphSfM).

Implements the image clustering with maximum-spanning-tree (MaxST) subgraph
expansion and the minimum-spanning-tree (MinST) + minimum-height-tree (MHT)
sub-model merging algorithm from Chen et al., "Graph-Based Parallel Large Scale
Structure from Motion", arXiv:1912.10659, Sections 3.1–3.2 (Algorithms 1 and 2).
"""

from __future__ import annotations

from collections import deque
from typing import NamedTuple

import networkx as nx
import numpy as np
from gtsam import Pose3, Rot3, Similarity3
from scipy.sparse import diags
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh


class ClusterPartition(NamedTuple):
    """Result of GraphSfM normalized-cut clustering and MaxST expansion.

    Attributes:
        base_clusters: Disjoint primary camera sets from recursive normalized cut.
        expanded_clusters: Overlapping camera sets after MaxST and completeness expansion.
        maxst_edges: Cluster-pair edges ``(k1, k2)`` selected in the expansion MaxST.
        completeness_ratios: Final completeness ratio ``eta(k)`` for each cluster.
    """

    base_clusters: list[set[int]]
    expanded_clusters: list[set[int]]
    maxst_edges: list[tuple[int, int]]
    completeness_ratios: list[float]


class LocalSubmodel(NamedTuple):
    """Camera poses and triangulated 3D observations from one local cluster.

    Attributes:
        poses: Registered camera-to-world poses ``wTi`` keyed by image ID.
        points3d: 3D landmark positions in the local frame keyed by local point ID.
        observations: Mapping from ``(image_id, point2d_idx)`` to local point ID.
    """

    poses: dict[int, Pose3]
    points3d: dict[int, np.ndarray]
    observations: dict[tuple[int, int], int]


class PairwiseEdge(NamedTuple):
    """Pairwise similarity transformation and symmetric MSD between two clusters.

    Attributes:
        k1: First cluster index (``k1 < k2``).
        k2: Second cluster index.
        k1Sk2: Similarity transform mapping coordinates from cluster ``k2`` to ``k1``.
        msd: Symmetric Mean Square Distance ``max(mse_k1k2, mse_k2k1)`` (Eq. 11).
        num_common_cameras: Number of shared registered cameras.
        num_common_points: Number of 3D correspondences used for ``msd``.
    """

    k1: int
    k2: int
    k1Sk2: Similarity3
    msd: float
    num_common_cameras: int
    num_common_points: int


class MergeResult(NamedTuple):
    """Merged global camera poses and spanning-tree diagnostics.

    Attributes:
        anchor: Index of the MHT root/base cluster.
        transforms: Composed ``anchorSk`` similarity transform per merged cluster.
        poses: Merged world-from-camera poses ``wTi`` in the anchor cluster frame.
        camera_source: Cluster index that supplied each merged camera's pose.
        cluster_edges: All valid pairwise edges in the cluster graph.
        minst_edges: Pairwise edges selected in the Kruskal MinST of the kept component.
        dropped_clusters: Cluster indices not connected to the kept component.
    """

    anchor: int
    transforms: dict[int, Similarity3]
    poses: dict[int, Pose3]
    camera_source: dict[int, int]
    cluster_edges: list[PairwiseEdge]
    minst_edges: list[PairwiseEdge]
    dropped_clusters: list[int]


def normalized_cut(graph: nx.Graph, max_cameras: int, min_cluster_size: int = 3) -> list[set[int]]:
    """Recursively partition an inlier-weighted image graph via normalized cut.

    Args:
        graph: Connected camera graph with positive edge weights (inlier counts).
        max_cameras: Upper bound ``S_max`` on base cluster size.
        min_cluster_size: Minimum cameras required per base cluster for local SfM.

    Returns:
        Disjoint primary camera clusters sorted by minimum camera ID.
    """
    if len(graph) <= max_cameras:
        return [set(graph)]
    ids = sorted(graph)
    weights = nx.to_scipy_sparse_array(graph, nodelist=ids, dtype=float, format="csr")
    degrees = np.asarray(weights.sum(axis=1)).ravel()
    if np.any(degrees <= 0):
        raise ValueError("Normalized cut requires a connected subgraph with positive weights")
    normalized = laplacian(weights, normed=True).asformat("csr")
    if len(ids) <= 128:
        values, vectors = np.linalg.eigh(normalized.toarray())
        fiedler = (degrees**-0.5) * vectors[:, 1]
    else:
        values, vectors = eigsh(normalized, k=2, which="SM", v0=np.arange(1.0, len(ids) + 1))
        fiedler = (diags(degrees**-0.5) @ vectors)[:, np.argsort(values)[1]]
    arrangement = np.argsort(fiedler, kind="stable")
    total = float(np.sum(degrees))
    volume, crossing = 0.0, 0.0
    in_left = np.zeros(len(ids), dtype=bool)
    best_score, best_split = np.inf, None
    for position, index in enumerate(arrangement, 1):
        start, stop = weights.indptr[index : index + 2]
        neighbors = weights.indices[start:stop]
        crossing += degrees[index] - 2.0 * float(weights.data[start:stop][in_left[neighbors]].sum())
        volume += degrees[index]
        in_left[index] = True
        if min(position, len(ids) - position) < min_cluster_size:
            continue
        score = crossing * (1.0 / volume + 1.0 / (total - volume))
        if score < best_score:
            best_score, best_split = score, position
    if best_split is None:
        return [set(ids)]
    left = [ids[i] for i in arrangement[:best_split]]
    right = [ids[i] for i in arrangement[best_split:]]
    components: list[set[int]] = []
    tiny: list[set[int]] = []
    for part in (left, right):
        for comp in nx.connected_components(graph.subgraph(part)):
            if len(comp) < min_cluster_size:
                tiny.append(set(comp))
            else:
                components.append(set(comp))
    if not components:
        return [set(ids)]
    # Reattach any disconnected tiny fragments to their strongest neighboring component.
    for fragment in tiny:
        best_target = max(
            range(len(components)),
            key=lambda idx: sum(
                float(graph[u][v].get("weight", 1.0)) for u in fragment for v in components[idx] if graph.has_edge(u, v)
            ),
        )
        components[best_target].update(fragment)
    if len(components) == 1:
        return components
    result: list[set[int]] = []
    for comp in components:
        result.extend(normalized_cut(graph.subgraph(comp), max_cameras, min_cluster_size))
    return sorted(result, key=min)


def _completeness_ratio(clusters: list[set[int]], k: int) -> float:
    """Compute completeness ratio ``eta(k) = sum_{j != k} |C_k ∩ C_j| / |C_k|``.

    Args:
        clusters: Current expanded camera clusters.
        k: Index of the cluster to evaluate.

    Returns:
        Completeness ratio for cluster ``k``.
    """
    if not clusters[k]:
        return 0.0
    overlap = sum(len(clusters[k] & clusters[other]) for other in range(len(clusters)) if other != k)
    return overlap / len(clusters[k])


def cluster_and_expand(
    graph: nx.Graph,
    max_cameras: int,
    completeness_ratio: float = 0.5,
    max_overlap: int | None = None,
    min_cluster_size: int = 3,
    min_mst_overlap: int = 3,
    seed: int = 0,
) -> ClusterPartition:
    """Partition an image graph and expand clusters along a MaxST (Algorithm 1).

    Args:
        graph: Connected inlier-weighted image graph.
        max_cameras: Maximum size ``S_max`` of a base cluster before expansion.
        completeness_ratio: Target completeness ratio ``C`` per cluster.
        max_overlap: Optional cap ``O_max`` on shared images between two clusters.
        min_cluster_size: Minimum size of each base cluster.
        min_mst_overlap: Minimum overlapping cameras targeted on each MaxST edge.
        seed: Random seed for non-MaxST edge selection in Algorithm 1, line 11.

    Returns:
        Base clusters, expanded overlapping clusters, MaxST edges, and completeness ratios.
    """
    base_clusters = normalized_cut(graph, max_cameras=max_cameras, min_cluster_size=min_cluster_size)
    num_clusters = len(base_clusters)
    if num_clusters <= 1:
        return ClusterPartition(
            base_clusters=base_clusters,
            expanded_clusters=[set(c) for c in base_clusters],
            maxst_edges=[],
            completeness_ratios=[0.0] * num_clusters,
        )

    owner = {i: k for k, cluster in enumerate(base_clusters) for i in cluster}
    lost_edges: dict[tuple[int, int], list[tuple[float, int, int]]] = {}
    for u, v, data in graph.edges(data=True):
        k1, k2 = owner[u], owner[v]
        if k1 == k2:
            continue
        if k1 > k2:
            k1, k2 = k2, k1
            u, v = v, u
        weight = float(data.get("weight", 1.0))
        lost_edges.setdefault((k1, k2), []).append((weight, u, v))
    for pair in lost_edges:
        lost_edges[pair].sort(key=lambda item: (-item[0], item[1], item[2]))

    # Build cluster graph weighted by number of lost image edges and compute MaxST via Kruskal.
    cluster_graph = nx.Graph()
    cluster_graph.add_nodes_from(range(num_clusters))
    for (k1, k2), edges in lost_edges.items():
        cluster_graph.add_edge(k1, k2, weight=len(edges))
    maxst = nx.maximum_spanning_tree(cluster_graph, weight="weight", algorithm="kruskal")
    maxst_edges = sorted((min(k1, k2), max(k1, k2)) for k1, k2 in maxst.edges())
    maxst_edges.sort(key=lambda pair: (-len(lost_edges[pair]), pair))

    expanded = [set(c) for c in base_clusters]

    def _expand_pair(k1: int, k2: int, enforce_min_overlap: bool) -> None:
        """Add top-weighted lost edges between clusters ``k1`` and ``k2``."""
        pair_edges = lost_edges[(k1, k2)]
        for _, u, v in pair_edges:
            shared = len(expanded[k1] & expanded[k2])
            if max_overlap is not None and shared >= max_overlap:
                break
            need_k1 = _completeness_ratio(expanded, k1) < completeness_ratio
            need_k2 = _completeness_ratio(expanded, k2) < completeness_ratio
            need_mst = enforce_min_overlap and shared < min_mst_overlap
            if not (need_k1 or need_k2 or need_mst):
                break
            if need_k1 or need_mst:
                expanded[k1].add(v)
            if need_k2 or need_mst:
                expanded[k2].add(u)

    # Step 1 (Algorithm 1, lines 6–9): walk along the MaxST edges first.
    for k1, k2 in maxst_edges:
        _expand_pair(k1, k2, enforce_min_overlap=True)

    # Step 2 (Algorithm 1, lines 10–12): randomly select remaining lost cluster edges until complete.
    remaining = sorted(set(lost_edges.keys()) - set(maxst_edges))
    rng = np.random.default_rng(seed)
    rng.shuffle(remaining)
    for k1, k2 in remaining:
        if (
            _completeness_ratio(expanded, k1) >= completeness_ratio
            and _completeness_ratio(expanded, k2) >= completeness_ratio
        ):
            continue
        _expand_pair(k1, k2, enforce_min_overlap=False)

    ratios = [_completeness_ratio(expanded, k) for k in range(num_clusters)]
    return ClusterPartition(
        base_clusters=base_clusters,
        expanded_clusters=expanded,
        maxst_edges=maxst_edges,
        completeness_ratios=ratios,
    )


def _fit_pose_similarity(
    rotations_k1: list[np.ndarray],
    centers_k1: np.ndarray,
    rotations_k2: list[np.ndarray],
    centers_k2: np.ndarray,
) -> Similarity3 | None:
    """Fit ``k1Sk2`` using both camera orientations and centers (Section 3.2.1, Eqs. 1–6).

    Computes the chordal SO(3) mean rotation from ``R_i^{k1} (R_i^{k2})^T``, which avoids
    the roll ambiguity of point-only Umeyama when camera centers are nearly collinear,
    then solves for optimal scale and translation in closed form.

    Args:
        rotations_k1: Camera-to-world rotation matrices in cluster ``k1``.
        centers_k1: Camera centers in cluster ``k1``, shape ``(m, 3)``.
        rotations_k2: Camera-to-world rotation matrices in cluster ``k2``.
        centers_k2: Camera centers in cluster ``k2``, shape ``(m, 3)``.

    Returns:
        Fitted GTSAM ``Similarity3`` mapping cluster ``k2`` to ``k1``, or ``None``.
    """
    if len(centers_k1) < 2:
        return None
    rot_sum = np.sum([r1 @ r2.T for r1, r2 in zip(rotations_k1, rotations_k2)], axis=0)
    u, _, vt = np.linalg.svd(rot_sum)
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[2] = -1.0
    rotation = u @ np.diag(sign) @ vt

    mu_k1 = np.mean(centers_k1, axis=0)
    mu_k2 = np.mean(centers_k2, axis=0)
    centered_k1 = centers_k1 - mu_k1
    centered_k2 = centers_k2 - mu_k2
    denom = float(np.sum(centered_k2**2))
    if denom <= 1e-12:
        return None
    rotated_k2 = centered_k2 @ rotation.T
    scale = float(np.sum(centered_k1 * rotated_k2) / denom)
    if not np.isfinite(scale) or scale <= 1e-9:
        scale_fallback = _estimate_median_scale(centers_k1, centers_k2)
        if scale_fallback is None:
            return None
        scale = scale_fallback
    # Similarity3(R, t, s).transformFrom(x) = s * (R @ x + t), so t = (mu_k1 - s * R @ mu_k2) / s.
    t_world = mu_k1 - scale * (rotation @ mu_k2)
    return Similarity3(Rot3(rotation), t_world / scale, scale)


def _estimate_median_scale(centers_dst: np.ndarray, centers_src: np.ndarray) -> float | None:
    """Estimate relative scale via median pairwise baseline ratio (Eqs. 1–2).

    Args:
        centers_dst: Common camera centers in destination frame ``k1``, shape ``(m, 3)``.
        centers_src: Common camera centers in source frame ``k2``, shape ``(m, 3)``.

    Returns:
        Median scale factor mapping frame ``k2`` to frame ``k1``, or ``None`` if degenerate.
    """
    num_cameras = len(centers_dst)
    if num_cameras < 2:
        return None
    ratios: list[float] = []
    for a in range(num_cameras):
        for b in range(a + 1, num_cameras):
            denom = float(np.linalg.norm(centers_src[a] - centers_src[b]))
            numer = float(np.linalg.norm(centers_dst[a] - centers_dst[b]))
            if denom > 1e-9 and numer > 1e-9:
                ratios.append(numer / denom)
    if not ratios:
        return None
    scale = float(np.median(ratios))
    return scale if np.isfinite(scale) and scale > 1e-9 else None


def estimate_pairwise_similarity(
    poses_k1: dict[int, Pose3],
    poses_k2: dict[int, Pose3],
    min_common_cameras: int = 3,
    inlier_threshold_ratio: float = 0.15,
    max_rotation_error_deg: float = 15.0,
) -> Similarity3 | None:
    """Estimate ``k1Sk2`` from overlapping camera poses using scale + RANSAC (Sec. 3.2.1).

    Computes the median relative scale from Eq. (1)–(2), runs RANSAC over single-camera
    Euclidean hypotheses ``(R_12, t_12)`` from Eq. (5)–(6), and refits on the inlier set.

    Args:
        poses_k1: Camera-to-world poses in cluster ``k1``.
        poses_k2: Camera-to-world poses in cluster ``k2``.
        min_common_cameras: Minimum number of shared cameras required.
        inlier_threshold_ratio: Translation inlier threshold as a fraction of destination scene extent.
        max_rotation_error_deg: Maximum angular error (degrees) for a camera to count as an inlier.

    Returns:
        Estimated ``Similarity3`` mapping cluster ``k2`` into cluster ``k1``, or ``None``.
    """
    common = sorted(poses_k1.keys() & poses_k2.keys())
    if len(common) < min_common_cameras:
        return None
    centers_k1 = np.array([poses_k1[i].translation() for i in common], dtype=float)
    centers_k2 = np.array([poses_k2[i].translation() for i in common], dtype=float)
    rotations_k1 = [poses_k1[i].rotation().matrix() for i in common]
    rotations_k2 = [poses_k2[i].rotation().matrix() for i in common]

    scale = _estimate_median_scale(centers_k1, centers_k2)
    if scale is None:
        return None

    # Exact 2-camera solution: use median scale + average rotation from the two cameras.
    if len(common) == 2:
        r_candidates = [rotations_k1[idx] @ rotations_k2[idx].T for idx in range(2)]
        r_mean = r_candidates[0] @ Rot3.Expmap(0.5 * Rot3.Logmap(Rot3(r_candidates[0].T @ r_candidates[1]))).matrix()
        t_world = np.mean(centers_k1 - scale * (centers_k2 @ r_mean.T), axis=0)
        return Similarity3(Rot3(r_mean), t_world / scale, scale)

    extent = float(np.median(np.linalg.norm(centers_k1 - np.median(centers_k1, axis=0), axis=1)))
    trans_thresh = max(inlier_threshold_ratio * extent, 1e-3)
    rot_thresh_rad = np.deg2rad(max_rotation_error_deg)

    num_common = len(common)
    pairs = [(a, b) for a in range(num_common) for b in range(a + 1, num_common)]
    if len(pairs) > 250:
        rng = np.random.default_rng(0)
        chosen = rng.choice(len(pairs), size=250, replace=False)
        pairs = [pairs[int(k)] for k in chosen]

    best_inliers: list[int] = []
    best_cost = np.inf

    # Every camera pair (a, b) defines a minimal Sim(3) hypothesis (s, R, t) immune to outlier scales.
    for a, b in pairs:
        denom = float(np.linalg.norm(centers_k2[a] - centers_k2[b]))
        numer = float(np.linalg.norm(centers_k1[a] - centers_k1[b]))
        if denom <= 1e-9 or numer <= 1e-9:
            continue
        s_hyp = numer / denom
        r_hyp = rotations_k1[a] @ rotations_k2[a].T
        t_hyp = centers_k1[a] - s_hyp * (r_hyp @ centers_k2[a])
        predicted = s_hyp * (centers_k2 @ r_hyp.T) + t_hyp
        trans_errors = np.linalg.norm(predicted - centers_k1, axis=1)
        rot_errors = np.array(
            [np.linalg.norm(Rot3.Logmap(Rot3(rotations_k1[m].T @ r_hyp @ rotations_k2[m]))) for m in range(num_common)]
        )
        inliers = [m for m in range(num_common) if trans_errors[m] <= trans_thresh and rot_errors[m] <= rot_thresh_rad]
        cost = float(np.sum(np.minimum(trans_errors, trans_thresh) ** 2))
        if len(inliers) > len(best_inliers) or (len(inliers) == len(best_inliers) and cost < best_cost):
            best_inliers = inliers
            best_cost = cost

    if len(best_inliers) >= min_common_cameras:
        refined = _fit_pose_similarity(
            [rotations_k1[m] for m in best_inliers],
            centers_k1[best_inliers],
            [rotations_k2[m] for m in best_inliers],
            centers_k2[best_inliers],
        )
        if refined is not None:
            return refined
    # Fall back to fitting all common poses when RANSAC finds fewer than min_common_cameras inliers.
    return _fit_pose_similarity(rotations_k1, centers_k1, rotations_k2, centers_k2)


def _compute_mse(aSb: Similarity3, points_a: np.ndarray, points_b: np.ndarray) -> float:
    """Compute one-directional MSE from cluster ``b`` into cluster ``a`` (Eq. 10).

    Args:
        aSb: Similarity transform mapping points from frame ``b`` into frame ``a``.
        points_a: Corresponding 3D points in frame ``a``, shape ``(n, 3)``.
        points_b: Corresponding 3D points in frame ``b``, shape ``(n, 3)``.

    Returns:
        ``sqrt(1 / (2n) * sum ||aSb(X_b) - X_a||^2)``.
    """
    rotation = aSb.rotation().matrix()
    scale = aSb.scale()
    translation = aSb.translation()
    transformed = scale * ((points_b @ rotation.T) + translation)
    squared = np.sum((transformed - points_a) ** 2, axis=1)
    return float(np.sqrt(np.sum(squared) / (2.0 * len(points_a))))


def compute_symmetric_msd(k1Sk2: Similarity3, points_k1: np.ndarray, points_k2: np.ndarray) -> float:
    """Compute symmetric Mean Square Distance ``msd(k1, k2)`` (Eqs. 10–11).

    Args:
        k1Sk2: Similarity transform mapping frame ``k2`` to frame ``k1``.
        points_k1: Corresponding 3D points in frame ``k1``, shape ``(n, 3)``.
        points_k2: Corresponding 3D points in frame ``k2``, shape ``(n, 3)``.

    Returns:
        ``max(mse(k1 -> k2), mse(k2 -> k1))``.
    """
    mse_2_to_1 = _compute_mse(k1Sk2, points_k1, points_k2)
    mse_1_to_2 = _compute_mse(k1Sk2.inverse(), points_k2, points_k1)
    return max(mse_1_to_2, mse_2_to_1)


def _shared_3d_correspondences(
    model_k1: LocalSubmodel,
    model_k2: LocalSubmodel,
    max_points: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Match triangulated 3D points across two clusters via shared 2D observations.

    Args:
        model_k1: First local submodel.
        model_k2: Second local submodel.
        max_points: Maximum number of matched 3D point pairs to return.

    Returns:
        Matched 3D coordinates in frame ``k1`` and frame ``k2``, each of shape ``(n, 3)``.
    """
    shared_obs = model_k1.observations.keys() & model_k2.observations.keys()
    pair_votes: dict[tuple[int, int], int] = {}
    for obs in shared_obs:
        key = (model_k1.observations[obs], model_k2.observations[obs])
        pair_votes[key] = pair_votes.get(key, 0) + 1
    if not pair_votes:
        return np.empty((0, 3)), np.empty((0, 3))
    used_1: set[int] = set()
    used_2: set[int] = set()
    pts_1: list[np.ndarray] = []
    pts_2: list[np.ndarray] = []
    for (p1, p2), _ in sorted(pair_votes.items(), key=lambda item: (-item[1], item[0])):
        if p1 in used_1 or p2 in used_2:
            continue
        used_1.add(p1)
        used_2.add(p2)
        pts_1.append(model_k1.points3d[p1])
        pts_2.append(model_k2.points3d[p2])
        if len(pts_1) >= max_points:
            break
    return np.asarray(pts_1, dtype=float), np.asarray(pts_2, dtype=float)


def find_mht_anchor(tree: nx.Graph, cluster_sizes: dict[int, int]) -> int:
    """Find the Minimum Height Tree anchor node by iterative leaf peeling (Algorithm 2).

    Args:
        tree: Connected acyclic undirected spanning tree over cluster indices.
        cluster_sizes: Number of registered cameras per cluster for 2-node tie breaking.

    Returns:
        Index of the chosen base/anchor cluster.
    """
    if len(tree) == 0:
        raise ValueError("Cannot find an anchor in an empty tree")
    if len(tree) == 1:
        return next(iter(tree.nodes))
    remaining = tree.copy()
    while len(remaining) > 2:
        leaves = [node for node, degree in remaining.degree() if degree <= 1]
        remaining.remove_nodes_from(leaves)
    candidates = sorted(remaining.nodes)
    if len(candidates) == 1:
        return candidates[0]
    # Algorithm 2, line 9: when 2 nodes remain, pick the larger cluster (tie-break by smaller ID).
    return max(candidates, key=lambda k: (cluster_sizes.get(k, 0), -k))


def merge_submodels(
    submodels: list[LocalSubmodel],
    primary_clusters: list[set[int]] | None = None,
    min_common_cameras: int = 3,
    min_common_points: int = 3,
    max_common_points: int = 500,
) -> MergeResult:
    """Merge local sub-reconstructions via Kruskal MinST and MHT anchor (Section 3.2).

    Args:
        submodels: Independently reconstructed local submodels.
        primary_clusters: Optional disjoint primary camera sets used as pose tie-breakers.
        min_common_cameras: Minimum shared cameras required to create a cluster-graph edge.
        min_common_points: Minimum shared 3D track points before falling back to camera centers.
        max_common_points: Maximum shared 3D points evaluated per cluster pair.

    Returns:
        Global camera poses in the anchor frame along with tree diagnostics.
    """
    num_clusters = len(submodels)
    if num_clusters == 0:
        raise ValueError("At least one local submodel is required")

    cluster_edges: list[PairwiseEdge] = []
    edge_lookup: dict[tuple[int, int], PairwiseEdge] = {}
    for k1 in range(num_clusters):
        for k2 in range(k1 + 1, num_clusters):
            common_cams = sorted(submodels[k1].poses.keys() & submodels[k2].poses.keys())
            if len(common_cams) < min_common_cameras:
                continue
            k1Sk2 = estimate_pairwise_similarity(
                submodels[k1].poses,
                submodels[k2].poses,
                min_common_cameras=min_common_cameras,
            )
            if k1Sk2 is None:
                continue
            pts_k1, pts_k2 = _shared_3d_correspondences(submodels[k1], submodels[k2], max_points=max_common_points)
            if len(pts_k1) < min_common_points:
                pts_k1 = np.array([submodels[k1].poses[i].translation() for i in common_cams], dtype=float)
                pts_k2 = np.array([submodels[k2].poses[i].translation() for i in common_cams], dtype=float)
            msd = compute_symmetric_msd(k1Sk2, pts_k1, pts_k2)
            if not np.isfinite(msd):
                continue
            edge = PairwiseEdge(
                k1=k1,
                k2=k2,
                k1Sk2=k1Sk2,
                msd=msd,
                num_common_cameras=len(common_cams),
                num_common_points=len(pts_k1),
            )
            cluster_edges.append(edge)
            edge_lookup[(k1, k2)] = edge

    cluster_graph = nx.Graph()
    cluster_graph.add_nodes_from(range(num_clusters))
    for edge in cluster_edges:
        cluster_graph.add_edge(edge.k1, edge.k2, weight=edge.msd)

    cluster_sizes = {k: len(submodels[k].poses) for k in range(num_clusters)}
    largest_component = max(
        nx.connected_components(cluster_graph),
        key=lambda comp: (sum(cluster_sizes[k] for k in comp), len(comp), -min(comp)),
    )
    dropped_clusters = sorted(set(range(num_clusters)) - largest_component)
    kept_graph = cluster_graph.subgraph(largest_component)
    minst = nx.minimum_spanning_tree(kept_graph, weight="weight", algorithm="kruskal")
    anchor = find_mht_anchor(minst, cluster_sizes)

    # Compose transforms from each cluster in the MinST into the anchor frame via BFS.
    transforms: dict[int, Similarity3] = {anchor: Similarity3()}
    depth: dict[int, int] = {anchor: 0}
    queue: deque[int] = deque([anchor])
    minst_edges: list[PairwiseEdge] = []
    while queue:
        parent = queue.popleft()
        for child in sorted(minst.neighbors(parent)):
            if child in transforms:
                continue
            if parent < child:
                edge = edge_lookup[(parent, child)]
                parent_S_child = edge.k1Sk2
            else:
                edge = edge_lookup[(child, parent)]
                parent_S_child = edge.k1Sk2.inverse()
            transforms[child] = transforms[parent].compose(parent_S_child)
            depth[child] = depth[parent] + 1
            minst_edges.append(edge)
            queue.append(child)

    # Assign each camera's merged pose from the cluster closest to the anchor (minimizing path drift).
    merged_poses: dict[int, Pose3] = {}
    camera_source: dict[int, int] = {}
    all_cameras = sorted({i for k in transforms for i in submodels[k].poses})
    for i in all_cameras:
        candidates = [k for k in transforms if i in submodels[k].poses]
        best_k = min(
            candidates,
            key=lambda k: (
                depth[k],
                0 if primary_clusters is not None and i in primary_clusters[k] else 1,
                k,
            ),
        )
        merged_poses[i] = transforms[best_k].transformFrom(submodels[best_k].poses[i])
        camera_source[i] = best_k

    return MergeResult(
        anchor=anchor,
        transforms=transforms,
        poses=merged_poses,
        camera_source=camera_source,
        cluster_edges=cluster_edges,
        minst_edges=minst_edges,
        dropped_clusters=dropped_clusters,
    )
