"""Unit and regression tests for GraphSfM clustering and spanning-tree merging."""

from __future__ import annotations

import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import networkx as nx
import numpy as np
from gtsam import Pose3, Rot3, Similarity3

from gtsfm.averaging.graph_sfm import (
    LocalSubmodel,
    cluster_and_expand,
    compute_symmetric_msd,
    estimate_pairwise_similarity,
    find_mht_anchor,
    merge_submodels,
)
from scripts.run_graph_sfm import _prepare_frontend, _read_bundler_poses


def _make_chain_of_cliques(num_cliques: int, clique_size: int) -> nx.Graph:
    """Build a weighted graph of dense cliques linked by lighter bridge edges.

    Args:
        num_cliques: Number of dense communities in the chain.
        clique_size: Number of cameras per community.

    Returns:
        Connected weighted camera graph.
    """
    graph = nx.Graph()
    for c in range(num_cliques):
        nodes = list(range(c * clique_size, (c + 1) * clique_size))
        for idx, u in enumerate(nodes):
            for v in nodes[idx + 1 :]:
                graph.add_edge(u, v, weight=100.0)
        if c > 0:
            prev_nodes = list(range((c - 1) * clique_size, c * clique_size))
            for u, v in zip(prev_nodes[:3], nodes[:3]):
                graph.add_edge(u, v, weight=15.0)
    return graph


def test_cluster_and_expand_satisfies_size_maxst_and_completeness() -> None:
    """Partition cliques cleanly, build a spanning MaxST, and expand to meet completeness."""
    graph = _make_chain_of_cliques(num_cliques=3, clique_size=5)

    partition = cluster_and_expand(graph, max_cameras=5, completeness_ratio=0.4, max_overlap=4, seed=0)

    assert len(partition.base_clusters) == 3
    assert all(len(c) <= 5 for c in partition.base_clusters)
    assert set().union(*partition.base_clusters) == set(graph.nodes)
    assert sum(len(c) for c in partition.base_clusters) == len(graph)
    # MaxST over 3 clusters has 2 edges and connects all clusters.
    assert len(partition.maxst_edges) == 2
    for k1, k2 in partition.maxst_edges:
        shared = len(partition.expanded_clusters[k1] & partition.expanded_clusters[k2])
        assert 2 <= shared <= 4
    assert all(ratio >= 0.4 for ratio in partition.completeness_ratios)


def test_estimate_pairwise_similarity_rejects_outlier_camera() -> None:
    """Recover true Sim(3) via median scale and RANSAC even with a corrupted shared pose."""
    true_s = Similarity3(Rot3.Ypr(0.3, -0.2, 0.1), np.array([1.2, -0.5, 0.8]), 2.5)
    world_poses = {
        0: Pose3(Rot3.Rx(0.1), np.array([0.0, 0.0, 0.0])),
        1: Pose3(Rot3.Ry(0.2), np.array([2.0, 0.5, -0.3])),
        2: Pose3(Rot3.Rz(-0.15), np.array([1.0, 2.5, 0.4])),
        3: Pose3(Rot3.Ypr(0.2, 0.1, -0.1), np.array([-1.5, 1.5, 1.2])),
        4: Pose3(Rot3.Rx(-0.25), np.array([0.5, -2.0, 0.9])),
    }
    poses_k1 = {i: true_s.transformFrom(pose) for i, pose in world_poses.items()}
    poses_k2 = dict(world_poses)
    # Corrupt one shared camera severely in cluster k2.
    poses_k2[4] = Pose3(Rot3.Rz(2.5), np.array([25.0, -30.0, 15.0]))

    estimated = estimate_pairwise_similarity(poses_k1, poses_k2, min_common_cameras=3)

    assert estimated is not None
    assert np.isclose(estimated.scale(), true_s.scale(), atol=1e-4)
    for i in range(4):
        aligned = estimated.transformFrom(poses_k2[i])
        np.testing.assert_allclose(aligned.translation(), poses_k1[i].translation(), atol=1e-4)
        np.testing.assert_allclose(aligned.rotation().matrix(), poses_k1[i].rotation().matrix(), atol=1e-4)


def test_compute_symmetric_msd_is_symmetric_and_matches_formula() -> None:
    """Verify Eq. (10)–(11): msd(k1, k2) == msd(k2, k1) and matches max(mse_12, mse_21)."""
    pts_k2 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 1.0]])
    s_12 = Similarity3(Rot3(), np.array([0.0, 0.0, 0.0]), 2.0)
    # Exact transformed points in frame k1 plus a constant [1, 0, 0] residual on each point.
    pts_k1 = 2.0 * pts_k2 + np.array([1.0, 0.0, 0.0])

    msd_forward = compute_symmetric_msd(s_12, pts_k1, pts_k2)
    msd_reverse = compute_symmetric_msd(s_12.inverse(), pts_k2, pts_k1)

    # Residual in k1 is 1.0 per point -> mse_21 = sqrt(1/2); in k2 is 0.5 -> mse_12 = sqrt(1/8).
    expected = float(np.sqrt(0.5))
    assert np.isclose(msd_forward, expected, atol=1e-12)
    assert np.isclose(msd_reverse, expected, atol=1e-12)


def test_find_mht_anchor_center_and_size_tiebreak() -> None:
    """Peel leaves layer-by-layer to pick the tree center or larger of two central nodes."""
    # 5-node chain: 0 - 1 - 2 - 3 - 4 -> unique center is 2.
    chain5 = nx.path_graph(5)
    assert find_mht_anchor(chain5, {k: 10 for k in range(5)}) == 2

    # 4-node chain: 0 - 1 - 2 - 3 -> centers are 1 and 2; larger cluster wins.
    chain4 = nx.path_graph(4)
    assert find_mht_anchor(chain4, {0: 50, 1: 12, 2: 20, 3: 50}) == 2
    assert find_mht_anchor(chain4, {0: 50, 1: 25, 2: 20, 3: 50}) == 1


def test_merge_submodels_minst_drops_corrupted_cycle_edge_and_recovers_poses() -> None:
    """Select accurate MinST edges over a noisy cycle edge and align all clusters to the MHT root."""
    rng = np.random.default_rng(7)
    num_cameras = 12
    world_poses = {
        i: Pose3(
            Rot3.Ypr(0.1 * i, -0.05 * i, 0.03 * i),
            np.array([float(i), np.sin(0.5 * i), 0.3 * np.cos(0.5 * i)]),
        )
        for i in range(num_cameras)
    }
    world_points = {j: rng.uniform(-3.0, 3.0, size=3) for j in range(30)}

    # Three overlapping clusters forming a chain 0 -- 1 -- 2, plus a noisy shortcut 0 -- 2.
    cluster_members = [
        [0, 1, 2, 3, 4, 5, 11],
        [3, 4, 5, 6, 7, 8],
        [6, 7, 8, 9, 10, 11, 0, 1],
    ]
    local_from_world = [
        Similarity3(Rot3.Rx(0.2), np.array([1.0, -0.5, 0.3]), 1.4),
        Similarity3(Rot3.Ry(-0.3), np.array([-0.7, 1.2, -0.4]), 0.6),
        Similarity3(Rot3.Rz(0.4), np.array([0.4, 0.8, -1.1]), 2.1),
    ]

    submodels: list[LocalSubmodel] = []
    for k, members in enumerate(cluster_members):
        transform = local_from_world[k]
        poses = {i: transform.transformFrom(world_poses[i]) for i in members}
        # Inject large noise only into the shared shortcut observations between cluster 0 and 2.
        pts = {j: transform.transformFrom(pos) for j, pos in world_points.items()}
        if k == 2:
            # Corrupt cameras 0 and 1 in cluster 2 so edge (0, 2) has a large MSD.
            poses[0] = Pose3(poses[0].rotation(), poses[0].translation() + np.array([2.5, -1.5, 1.0]))
            poses[1] = Pose3(poses[1].rotation(), poses[1].translation() + np.array([-2.0, 2.0, -1.0]))
        obs = {(i, j): j for i in members for j in range(10)}
        submodels.append(LocalSubmodel(poses=poses, points3d=pts, observations=obs))

    result = merge_submodels(submodels, min_common_cameras=3)

    # MinST should pick edges (0, 1) and (1, 2) and drop the corrupted (0, 2) shortcut; MHT anchor is 1.
    assert result.anchor == 1
    assert result.dropped_clusters == []
    minst_pairs = {(e.k1, e.k2) for e in result.minst_edges}
    assert minst_pairs == {(0, 1), (1, 2)}
    assert len(result.poses) == num_cameras

    # Every camera in the anchor frame (cluster 1) should match ground truth transformed into cluster 1.
    expected_in_anchor = {i: local_from_world[1].transformFrom(pose) for i, pose in world_poses.items()}
    for i in range(num_cameras):
        np.testing.assert_allclose(result.poses[i].translation(), expected_in_anchor[i].translation(), atol=1e-4)
        np.testing.assert_allclose(
            result.poses[i].rotation().matrix(), expected_in_anchor[i].rotation().matrix(), atol=1e-4
        )


def test_snapshot_captures_uncheckpointed_verified_matches(tmp_path: Path) -> None:
    """Freeze verified pairs via SQLite backup without mutating the source database.

    Args:
        tmp_path: Temporary directory isolated from the source fixture.
    """
    fixture = Path(__file__).resolve().parents[1] / "data" / "set1_lund_door" / "colmap.db"
    source = tmp_path / "source.db"
    shutil.copyfile(fixture, source)
    with closing(sqlite3.connect(source)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        initial_bytes = source.read_bytes()
        _, original_graph = _prepare_frontend(source, tmp_path / "original.db", 15)
        with writer:
            writer.execute(
                "DELETE FROM two_view_geometries WHERE pair_id = "
                "(SELECT min(pair_id) FROM two_view_geometries WHERE rows >= 15)"
            )
        assert source.read_bytes() == initial_bytes
        _, changed_graph = _prepare_frontend(source, tmp_path / "changed.db", 15)
        assert changed_graph.number_of_edges() == original_graph.number_of_edges() - 1
        assert source.read_bytes() == initial_bytes


def test_estimate_pairwise_similarity_survives_catastrophic_scale_outliers() -> None:
    """Recover Sim(3) even when >30% of overlapping cameras diverge by 1e7 units."""
    true_s = Similarity3(Rot3.Ypr(-0.4, 0.25, -0.15), np.array([2.0, -1.0, 0.5]), 0.85)
    world_poses = {
        i: Pose3(
            Rot3.Ypr(0.15 * i, -0.1 * i, 0.05 * i),
            np.array([float(i), np.cos(0.7 * i), np.sin(0.5 * i)]),
        )
        for i in range(10)
    }
    poses_k1 = {i: true_s.transformFrom(pose) for i, pose in world_poses.items()}
    poses_k2 = dict(world_poses)
    # Corrupt 4 of 10 cameras (40%) to 1e7 units, biasing naive median pairwise scale.
    for bad in (6, 7, 8, 9):
        poses_k2[bad] = Pose3(Rot3.Rz(1.8), np.array([1.5e7 * bad, -2.0e7, 3.0e7]))

    estimated = estimate_pairwise_similarity(poses_k1, poses_k2, min_common_cameras=3)

    assert estimated is not None
    assert np.isclose(estimated.scale(), true_s.scale(), atol=1e-4)
    for i in range(6):
        aligned = estimated.transformFrom(poses_k2[i])
        np.testing.assert_allclose(aligned.translation(), poses_k1[i].translation(), atol=1e-4)
        np.testing.assert_allclose(aligned.rotation().matrix(), poses_k1[i].rotation().matrix(), atol=1e-4)


def test_read_bundler_poses_converts_camera_axes_and_skips_unregistered(tmp_path: Path) -> None:
    """Parse Bundler `.out` cameras into GTSAM world-from-camera poses and skip zero cameras.

    Args:
        tmp_path: Temporary directory for synthetic Bundler files.
    """
    list_path = tmp_path / "list.orig.txt"
    bundle_path = tmp_path / "bundle.orig.out"
    list_path.write_text("db/img0.jpg 0 1200.0\ndb/img1.jpg\ndb/img2.jpg 0 900.0\n")

    # Camera 0: identity in Bundler -> rotated 180 deg around X in GTSAM, centered at [1, 2, 3].
    # Camera 1: unregistered (focal = 0, zeros).
    # Camera 2: 90 deg rotation around Z in Bundler.
    r0 = np.eye(3)
    c0 = np.array([1.0, 2.0, 3.0])
    t0 = -r0 @ c0
    r2 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    c2 = np.array([-2.0, 0.5, 4.0])
    t2 = -r2 @ c2

    def _fmt_cam(f: float, r: np.ndarray, t: np.ndarray) -> str:
        rows = "\n".join(" ".join(f"{v:.8f}" for v in row) for row in r)
        t_str = " ".join(f"{v:.8f}" for v in t)
        return f"{f:.4f} 0.0 0.0\n{rows}\n{t_str}\n"

    bundle_text = (
        "# Bundle file v0.3\n"
        "3 1\n"
        + _fmt_cam(1200.0, r0, t0)
        + _fmt_cam(0.0, np.zeros((3, 3)), np.zeros(3))
        + _fmt_cam(900.0, r2, t2)
        + "0.0 0.0 0.0\n0 0 0\n0\n"
    )
    bundle_path.write_text(bundle_text)

    poses = _read_bundler_poses(bundle_path, list_path)

    assert sorted(poses.keys()) == ["img0.jpg", "img2.jpg"]
    np.testing.assert_allclose(poses["img0.jpg"].translation(), c0, atol=1e-6)
    np.testing.assert_allclose(poses["img0.jpg"].rotation().matrix(), np.diag([1.0, -1.0, -1.0]), atol=1e-6)
    np.testing.assert_allclose(poses["img2.jpg"].translation(), c2, atol=1e-6)
    expected_r2 = (np.diag([1.0, -1.0, -1.0]) @ r2).T
    np.testing.assert_allclose(poses["img2.jpg"].rotation().matrix(), expected_r2, atol=1e-6)
