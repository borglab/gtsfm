"""Run the Chen et al. (GraphSfM, arXiv:1912.10659) baseline from a verified COLMAP database."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path, PurePosixPath
from time import perf_counter

import networkx as nx
import numpy as np
import pycolmap
from gtsam import Pose3, Rot3

from gtsfm.averaging.graph_sfm import LocalSubmodel, cluster_and_expand, merge_submodels
from gtsfm.loader.olsson_loader import OlssonLoader
from gtsfm.loader.yfcc_imb_loader import YfccImbLoader
from gtsfm.utils.align import sim3_from_Pose3_maps
from gtsfm.utils.metrics import compute_ba_pose_metrics


def _camera_to_world(image: pycolmap.Image) -> Pose3:
    """Convert a registered COLMAP image to GTSfM world-from-camera convention.

    Args:
        image: Registered COLMAP image.

    Returns:
        Its camera-to-world pose ``wTi``.
    """
    pose = image.cam_from_world.inverse()
    return Pose3(Rot3(pose.rotation.matrix()), pose.translation)


def _prepare_frontend(source: Path, database: Path, min_inliers: int) -> tuple[dict[int, str], nx.Graph]:
    """Freeze verified inputs and load their largest connected view graph.

    Args:
        source: Original COLMAP database with keypoints and verified pairs.
        database: Path to the filtered snapshot for reconstruction.
        min_inliers: Minimum inlier count required to retain a verified pair.

    Returns:
        Camera names by database ID and the inlier-weighted view graph.
    """
    with closing(sqlite3.connect(source.resolve().as_uri() + "?mode=ro", uri=True)) as original:
        with closing(sqlite3.connect(database)) as snapshot:
            original.backup(snapshot)
            with snapshot:
                snapshot.execute("DELETE FROM two_view_geometries WHERE rows < ?", (min_inliers,))
    with pycolmap.Database(str(database)) as db:
        names = {image.image_id: image.name for image in db.read_all_images()}
        pair_ids, counts = db.read_two_view_geometry_num_inliers()
    graph = nx.Graph()
    graph.add_nodes_from(names)
    for pair_id, count in zip(pair_ids, counts):
        graph.add_edge(*pycolmap.Database.pair_id_to_image_pair(pair_id), weight=count)
    if graph.number_of_edges() == 0:
        raise ValueError("The frontend produced no usable verified pairs")
    largest = max(nx.connected_components(graph), key=lambda component: (len(component), -min(component)))
    return names, graph.subgraph(largest)


def _map_clusters(
    database: Path,
    images: Path,
    output: Path,
    names: dict[int, str],
    clusters: list[set[int]],
) -> list[pycolmap.Reconstruction]:
    """Reconstruct each expanded cluster independently with PyCOLMAP incremental SfM.

    Args:
        database: Shared verified frontend database.
        images: Source image directory.
        output: Run artifact directory.
        names: COLMAP image identifiers to filenames.
        clusters: Expanded overlapping image clusters.

    Returns:
        One incremental reconstruction per cluster.
    """
    models: list[pycolmap.Reconstruction] = []
    for k, cluster in enumerate(clusters):
        destination = output / f"local-{k}"
        destination.mkdir()
        options = pycolmap.IncrementalPipelineOptions(
            image_names={names[i] for i in cluster},
            multiple_models=True,
            extract_colors=False,
            num_threads=2,
        )
        candidates = pycolmap.incremental_mapping(str(database), str(images), str(destination), options)
        if not candidates:
            raise RuntimeError(f"Incremental mapping failed for cluster {k}")
        model = max(candidates.values(), key=lambda candidate: candidate.num_reg_images())
        models.append(model)
    return models


def _to_local_submodel(model: pycolmap.Reconstruction) -> LocalSubmodel:
    """Extract camera poses and 3D point observations from a PyCOLMAP reconstruction.

    Args:
        model: Local incremental reconstruction.

    Returns:
        ``LocalSubmodel`` in GTSfM world-from-camera convention.
    """
    poses = {i: _camera_to_world(model.image(i)) for i in model.reg_image_ids()}
    points3d = {j: np.asarray(point.xyz, dtype=float) for j, point in model.points3D.items()}
    observations: dict[tuple[int, int], int] = {}
    for j, point in model.points3D.items():
        for elem in point.track.elements:
            observations[(elem.image_id, elem.point2D_idx)] = j
    return LocalSubmodel(poses=poses, points3d=points3d, observations=observations)


def _estimated_calibrations(
    camera_source: dict[int, int],
    models: list[pycolmap.Reconstruction],
) -> dict[int, pycolmap.Camera]:
    """Carry local intrinsics through to triangulation and final bundle adjustment.

    Args:
        camera_source: Mapping from merged image ID to the cluster that supplied its pose.
        models: Local incremental SfM models per cluster.

    Returns:
        One fitted camera per database camera ID, selecting the cluster with most 3D support.
    """
    calibrations: dict[int, pycolmap.Camera] = {}
    support: dict[int, int] = {}
    by_cluster: dict[int, list[int]] = {}
    for i, k in camera_source.items():
        by_cluster.setdefault(k, []).append(i)
    for k in sorted(by_cluster):
        model = models[k]
        local_support: dict[int, int] = {}
        for i in by_cluster[k]:
            camera_id = model.image(i).camera_id
            local_support[camera_id] = local_support.get(camera_id, 0) + model.image(i).num_points3D
        for camera_id, count in local_support.items():
            if count > support.get(camera_id, -1):
                support[camera_id] = count
                calibrations[camera_id] = model.camera(camera_id)
    return calibrations


def _refine(
    poses: dict[int, Pose3],
    calibrations: dict[int, pycolmap.Camera],
    database: Path,
    images: Path,
    output: Path,
    fix_intrinsics: bool,
) -> tuple[pycolmap.Reconstruction, dict[int, Pose3]]:
    """Triangulate verified tracks and run final sparse BA with PyCOLMAP.

    Args:
        poses: Merged world-from-camera poses keyed by database image ID.
        calibrations: Local camera intrinsics keyed by database camera ID.
        database: Verified frontend database shared with local mapping.
        images: Source image directory.
        output: Directory where the final COLMAP model will be written.
        fix_intrinsics: Hold the local calibration estimates fixed during final BA.

    Returns:
        Refined reconstruction and poses after triangulation but before final BA.
    """
    reconstruction = pycolmap.Reconstruction()
    with pycolmap.Database(str(database)) as db:
        for camera in calibrations.values():
            reconstruction.add_camera(camera)
        for i in sorted(poses):
            original = db.read_image(i)
            wTi = poses[i]
            cam_from_world_rot = wTi.rotation().matrix().T
            cam_from_world_trans = -cam_from_world_rot @ wTi.translation()
            rigid = pycolmap.Rigid3d(np.column_stack((cam_from_world_rot, cam_from_world_trans)))
            image = pycolmap.Image(
                name=original.name,
                keypoints=db.read_keypoints(i)[:, :2].astype(float),
                cam_from_world=rigid,
                camera_id=original.camera_id,
                id=i,
            )
            reconstruction.add_image(image)
            reconstruction.register_image(i)
    output.mkdir()
    tri_options = pycolmap.IncrementalPipelineOptions(num_threads=2, extract_colors=False)
    reconstruction = pycolmap.triangulate_points(
        reconstruction, str(database), str(images), str(output), options=tri_options
    )
    if reconstruction.num_points3D() == 0:
        raise RuntimeError("Triangulation produced no sparse points")
    triangulated = {i: _camera_to_world(reconstruction.image(i)) for i in reconstruction.reg_image_ids()}
    ba_options = pycolmap.BundleAdjustmentOptions(
        refine_focal_length=not fix_intrinsics,
        refine_extra_params=not fix_intrinsics,
        print_summary=False,
    )
    ba_options.solver_options.num_threads = 2
    pycolmap.bundle_adjustment(reconstruction, ba_options)
    reconstruction.write(str(output))
    return reconstruction, triangulated


def _score(reference: dict[int, Pose3], estimates: dict[int, Pose3]) -> dict[str, float]:
    """Compute the standard GTSfM pose AUC with a fixed reference denominator.

    Args:
        reference: Reference world-from-camera poses for this scene.
        estimates: Estimated world-from-camera poses keyed by database ID.

    Returns:
        Pose AUC scalar values at GTSfM's published thresholds.
    """
    alignment = sim3_from_Pose3_maps(reference, estimates)
    group = compute_ba_pose_metrics(reference, {i: alignment.transformFrom(pose) for i, pose in estimates.items()})
    return {metric.name: float(metric.data) for metric in group.metrics if metric.name.startswith("pose_auc_")}


_BUNDLER_TO_GTSAM_CAMERA = np.diag([1.0, -1.0, -1.0])


def _read_bundler_poses(bundle_path: Path, list_path: Path) -> dict[str, Pose3]:
    """Read only the camera section of a Bundler `.out` reconstruction.

    Args:
        bundle_path: Path to the Bundler `.out` file (e.g. `bundle.orig.out`).
        list_path: Path to the matching image list (e.g. `list.orig.txt`).

    Returns:
        World-from-camera poses ``wTi`` in GTSAM convention keyed by image basename.
    """
    with list_path.open() as f:
        image_names = [Path(line.split()[0]).name for line in f if line.strip()]
    with bundle_path.open() as f:
        header = ""
        for line in f:
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                header = stripped
                break
        num_cameras = int(header.split()[0])
        if num_cameras != len(image_names):
            raise ValueError(f"{bundle_path} has {num_cameras} cameras, but {list_path} lists {len(image_names)}")
        poses: dict[str, Pose3] = {}
        for idx in range(num_cameras):
            focal_line = f.readline().split()
            r0 = [float(v) for v in f.readline().split()]
            r1 = [float(v) for v in f.readline().split()]
            r2 = [float(v) for v in f.readline().split()]
            t = np.asarray([float(v) for v in f.readline().split()], dtype=float)
            focal = float(focal_line[0])
            rot = np.asarray([r0, r1, r2], dtype=float)
            if focal == 0.0 or not np.any(rot):
                continue
            iRw = Rot3.ClosestTo(_BUNDLER_TO_GTSAM_CAMERA @ rot)
            iTw = Pose3(iRw, _BUNDLER_TO_GTSAM_CAMERA @ t)
            poses[image_names[idx]] = iTw.inverse()
    return poses


def _load_reference(
    names: dict[int, str],
    olsson: Path | None,
    yfcc_imb: Path | None,
    bundler: Path | None = None,
    bundler_list: Path | None = None,
) -> dict[int, Pose3]:
    """Match reference cameras to database images by the dataset's filename convention.

    Args:
        names: Image paths relative to the source images directory, by database ID.
        olsson: Optional root of the Olsson scene.
        yfcc_imb: Optional root of the Image Matching Benchmark scene.
        bundler: Optional Bundler `.out` file (requires ``bundler_list``).
        bundler_list: Optional image list matching ``bundler``.

    Returns:
        Reference poses keyed by database ID.
    """
    if bundler is not None:
        if bundler_list is None:
            raise ValueError("--bundler-reference requires --bundler-list")
        bundler_poses = _read_bundler_poses(bundler, bundler_list)
        ids = {PurePosixPath(name).name: i for i, name in names.items()}
        reference = {ids[name]: pose for name, pose in bundler_poses.items() if name in ids}
        if len(reference) < 3:
            raise ValueError("Need at least three matching reference cameras for pose evaluation")
        return {i: reference[i] for i in sorted(reference)}
    if olsson is not None:
        loader = OlssonLoader(str(olsson))
        ids = {str(PurePosixPath(name)): i for i, name in names.items()}
    elif yfcc_imb is not None:
        loader = YfccImbLoader(str(yfcc_imb), co_visibility_threshold=0.0)
        ids = {}
        for i, name in names.items():
            key = str(PurePosixPath(name).with_suffix(""))
            if key in ids:
                raise ValueError(f"IMB reference name is ambiguous for database images: {key}")
            ids[key] = i
    else:
        return {}
    reference = {
        ids[key]: pose
        for i, name in enumerate(loader.image_filenames())
        if (key := str(PurePosixPath(name))) in ids and (pose := loader.get_camera_pose(i)) is not None
    }
    if len(reference) < 3:
        raise ValueError("Need at least three matching reference cameras for pose evaluation")
    return {i: reference[i] for i in sorted(reference)}


def main() -> None:
    """Run and score the GraphSfM baseline from cached verified image pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    reference_options = parser.add_mutually_exclusive_group()
    reference_options.add_argument("--olsson-reference", type=Path)
    reference_options.add_argument("--yfcc-imb-reference", type=Path)
    reference_options.add_argument("--bundler-reference", type=Path)
    parser.add_argument("--bundler-list", type=Path)
    parser.add_argument("--max-cameras", type=int, default=150)
    parser.add_argument("--min-pair-inliers", type=int, default=15)
    parser.add_argument("--completeness-ratio", type=float, default=0.5)
    parser.add_argument("--max-overlap", type=int, default=None)
    parser.add_argument("--min-common-cameras", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fix-final-intrinsics", action="store_true")
    args = parser.parse_args()
    if args.max_cameras < 3 or args.min_pair_inliers < 1 or args.min_common_cameras < 2:
        parser.error("Need at least 3 cameras per cluster, 1 inlier per pair, and 2 common cameras for merging")
    if args.completeness_ratio < 0.0:
        parser.error("--completeness-ratio must be non-negative")
    if args.max_overlap is not None and args.max_overlap < 2:
        parser.error("--max-overlap must be >= 2 when provided")
    if not args.database.is_file() or not args.images.is_dir():
        parser.error("The database and image directory must exist")

    args.output.mkdir(parents=True)
    started = perf_counter()
    pycolmap.set_random_seed(args.seed)
    pycolmap.logging.minloglevel = pycolmap.logging.ERROR

    database = args.output / "frontend.db"
    names, graph = _prepare_frontend(args.database, database, args.min_pair_inliers)
    partition = cluster_and_expand(
        graph,
        max_cameras=args.max_cameras,
        completeness_ratio=args.completeness_ratio,
        max_overlap=args.max_overlap,
        seed=args.seed,
    )
    if len(partition.base_clusters) < 2:
        parser.error("Choose --max-cameras below the scene size to exercise GraphSfM clustering and merging")
    partitioned = perf_counter()

    models = _map_clusters(database, args.images, args.output, names, partition.expanded_clusters)
    submodels = [_to_local_submodel(model) for model in models]
    reconstructed_local = perf_counter()

    merged = merge_submodels(
        submodels,
        primary_clusters=partition.base_clusters,
        min_common_cameras=args.min_common_cameras,
    )
    merged_time = perf_counter()

    final, triangulated = _refine(
        merged.poses,
        _estimated_calibrations(merged.camera_source, models),
        database,
        args.images,
        args.output / "reconstruction",
        args.fix_final_intrinsics,
    )
    finished = perf_counter()

    with database.open("rb") as snapshot_file:
        frontend_sha256 = hashlib.file_digest(snapshot_file, "sha256").hexdigest()

    summary = {
        "frontend_sha256": frontend_sha256,
        "input_cameras": len(names),
        "outside_largest_component": [names[i] for i in sorted(names.keys() - graph.nodes)],
        "verified_pairs": graph.number_of_edges(),
        "min_pair_inliers": args.min_pair_inliers,
        "completeness_ratio_target": args.completeness_ratio,
        "max_overlap": args.max_overlap,
        "base_clusters": [[names[i] for i in sorted(c)] for c in partition.base_clusters],
        "expanded_clusters": [[names[i] for i in sorted(c)] for c in partition.expanded_clusters],
        "completeness_ratios": [round(r, 4) for r in partition.completeness_ratios],
        "maxst_edges": [list(edge) for edge in partition.maxst_edges],
        "local_registered_counts": [len(sub.poses) for sub in submodels],
        "anchor_cluster": merged.anchor,
        "dropped_clusters": merged.dropped_clusters,
        "cluster_graph_edges": [
            {
                "k1": e.k1,
                "k2": e.k2,
                "msd": e.msd,
                "num_common_cameras": e.num_common_cameras,
                "num_common_points": e.num_common_points,
                "scale": e.k1Sk2.scale(),
            }
            for e in merged.cluster_edges
        ],
        "minst_edges": [{"k1": e.k1, "k2": e.k2, "msd": e.msd, "scale": e.k1Sk2.scale()} for e in merged.minst_edges],
        "merged_cameras": len(merged.poses),
        "final_intrinsics_fixed": args.fix_final_intrinsics,
        "registered_after_refinement": final.num_reg_images(),
        "final_points": final.num_points3D(),
        "final_mean_reprojection_error_px": final.compute_mean_reprojection_error(),
        "stages_seconds": {
            "clustering_and_expansion": partitioned - started,
            "local_reconstruction": reconstructed_local - partitioned,
            "submodel_merging": merged_time - reconstructed_local,
            "triangulation_and_final_ba": finished - merged_time,
        },
    }
    reference = _load_reference(
        names, args.olsson_reference, args.yfcc_imb_reference, args.bundler_reference, args.bundler_list
    )
    if reference:
        summary["reference_cameras"] = len(reference)
        summary["pose_auc_after_merging"] = _score(reference, merged.poses)
        summary["pose_auc_after_triangulation"] = _score(reference, triangulated)
        summary["pose_auc_after_refinement"] = _score(
            reference, {i: _camera_to_world(final.image(i)) for i in final.reg_image_ids()}
        )
    result = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
