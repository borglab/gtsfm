"""Two-round leaf bundle adjustment on triangulated frontend tracks.

The leaf cameras come from a feed-forward geometry model (e.g. VGGT). Its 3D points are not used; instead the
frontend tracks are triangulated against those cameras and refined in two BA rounds, the way GLOMAP's
triangulate / bundle-adjust / retriangulate loop does:

1. RANSAC-triangulate every track with a loose reprojection gate (the model's intrinsics can be off by several
   pixels), then BA round 1.
2. Retriangulate all tracks against the round-1 cameras, drop measurements above a tighter gate, then BA round 2.
3. Drop measurements above a final gate, and drop cameras left with too few measurements.

Tracks whose largest triangulation angle is below the minimum are not dropped outright: with the low-angle depth gate
on, tracks are triangulated down to a lower angle floor, and a low-angle track is kept when every observing camera
sees it no deeper than that camera's typical model depth (median + k robust sigmas of the depth-lifted model points).
This keeps scene points seen over a short baseline and drops distant low-parallax points (sky line, far hills).

The loose first gate matters: a gate computed with a wrong focal length rejects correct observations, so the
cameras that most need correcting never collect enough measurements for BA to fix them.

Authors: Akshay Krishnan
"""

from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import gtsam  # type: ignore
import numpy as np

import gtsfm.utils.logger as logger_utils
import gtsfm.utils.tracks as track_utils
from gtsfm.bundle.bundle_adjustment import BundleAdjustmentOptions
from gtsfm.common.gtsfm_data import GtsfmData
from gtsfm.common.sfm_track import SfmTrack2d
from gtsfm.data_association.point3d_initializer import (
    TriangulationOptions,
    TriangulationSamplingMode,
    multi_view_retriangulate_from_2d_tracks,
)

logger = logger_utils.get_logger()


class TriangulatedLeafBAOptions(NamedTuple):
    """Gates and thresholds of the two-round triangulated leaf BA.

    Attributes:
        triangulation_reproj_px: RANSAC inlier threshold (pixels) for triangulation before each round.
        min_triangulation_angle_deg: Tracks whose largest pairwise angle is below this are not triangulated.
        max_num_hypotheses: RANSAC hypotheses per track.
        inter_round_reproj_px: Measurements of the retriangulated tracks above this error under the round-1
            cameras are dropped before round 2.
        post_ba_reproj_px: Measurements above this error after round 2 are dropped.
        min_track_length: Tracks with fewer measurements are dropped at every stage.
        min_camera_measurements: Cameras with fewer measurements after the final filter are dropped (0 keeps all).
        low_angle_depth_gate_sigma: If set, tracks are triangulated down to ``low_angle_floor_deg``, and tracks below
            ``min_triangulation_angle_deg`` are kept only within median + this many robust sigmas of the model
            depth in every observing camera. None drops all tracks below ``min_triangulation_angle_deg``.
        low_angle_floor_deg: Smallest triangulation angle accepted when the low-angle depth gate is on.
    """

    triangulation_reproj_px: float = 30.0
    min_triangulation_angle_deg: float = 5.0
    max_num_hypotheses: int = 100
    inter_round_reproj_px: float = 4.0
    post_ba_reproj_px: float = 1.0
    min_track_length: int = 3
    min_camera_measurements: int = 10
    low_angle_depth_gate_sigma: Optional[float] = 3.0
    low_angle_floor_deg: float = 1.0

    def triangulation_options(self) -> TriangulationOptions:
        """RANSAC triangulation options for both rounds (angle floor lowered when the depth gate is on)."""
        gated = self.low_angle_depth_gate_sigma is not None
        return TriangulationOptions(
            mode=TriangulationSamplingMode.RANSAC_SAMPLE_UNIFORM,
            reproj_error_threshold=self.triangulation_reproj_px,
            min_triangulation_angle=self.low_angle_floor_deg if gated else self.min_triangulation_angle_deg,
            max_num_hypotheses=self.max_num_hypotheses,
        )


def cameras_only(scene: GtsfmData) -> GtsfmData:
    """Copy the cameras and image metadata of a scene, dropping its tracks.

    Args:
        scene: Input reconstruction.

    Returns:
        A reconstruction with the same cameras and no tracks.
    """
    out = GtsfmData(scene.number_images())
    for i in scene.get_valid_camera_indices():
        camera = scene.get_camera(i)
        if camera is None:
            continue
        out.add_camera(i, camera)
        info = scene.get_image_info(i)
        out.set_image_info(i, name=info.name, shape=info.shape)
    return out


def model_depth_stats(model_scene: GtsfmData) -> Dict[int, Tuple[float, float]]:
    """Per-camera median and robust sigma of the depths of the model points each camera observes.

    Args:
        model_scene: Model cameras with points lifted from the model's depth maps.

    Returns:
        Camera index -> (median depth, 1.4826 * MAD); cameras with fewer than 5 positive depths are omitted.
    """
    depths: Dict[int, List[float]] = {}
    for j in range(model_scene.number_tracks()):
        track = model_scene.get_track(j)
        point = track.point3()
        for k in range(track.numberMeasurements()):
            i, _ = track.measurement(k)
            camera = model_scene.get_camera(i)
            if camera is not None:
                depths.setdefault(i, []).append(float(camera.pose().transformTo(point)[2]))
    stats = {}
    for i, values in depths.items():
        d = np.asarray(values)
        d = d[d > 0]
        if len(d) >= 5:
            median = float(np.median(d))
            stats[i] = (median, 1.4826 * float(np.median(np.abs(d - median))))
    return stats


def gate_low_angle_tracks(
    scene: GtsfmData, depth_stats: Mapping[int, Tuple[float, float]], min_angle_deg: float, sigma_k: float
) -> Tuple[GtsfmData, int, int]:
    """Keep tracks with triangulation angle >= ``min_angle_deg``; keep lower-angle tracks only if not too deep.

    A low-angle track is kept when at least one observing camera has depth statistics and, in every such camera,
    its depth is positive and at most median + ``sigma_k`` * sigma.

    Args:
        scene: Triangulated scene (cameras + tracks).
        depth_stats: Output of ``model_depth_stats``.
        min_angle_deg: Angle at or above which tracks are always kept.
        sigma_k: Number of robust sigmas above the median depth allowed for low-angle tracks.

    Returns:
        Gated scene, number of low-angle tracks, number of low-angle tracks kept.
    """
    out = cameras_only(scene)
    cameras = {i: scene.get_camera(i) for i in scene.get_valid_camera_indices()}
    n_low, n_kept = 0, 0
    for j in range(scene.number_tracks()):
        track = scene.get_track(j)
        if track_utils.get_max_triangulation_angle(track, cameras=cameras) >= min_angle_deg:
            out.add_track(track)
            continue
        n_low += 1
        checks = []
        for k in range(track.numberMeasurements()):
            i, _ = track.measurement(k)
            if i not in depth_stats:
                continue
            median, sigma = depth_stats[i]
            depth = float(cameras[i].pose().transformTo(track.point3())[2])
            checks.append(0.0 < depth <= median + sigma_k * sigma)
        if checks and all(checks):
            out.add_track(track)
            n_kept += 1
    return out, n_low, n_kept


def drop_sparse_cameras(scene: GtsfmData, min_measurements: int, min_track_length: int) -> Tuple[GtsfmData, List[int]]:
    """Drop cameras with fewer than ``min_measurements`` measurements, repeating until every camera has enough.

    Removing a camera removes its measurements; tracks left shorter than ``min_track_length`` are dropped, which can
    push other cameras under the threshold, so the filter iterates to a fixed point.

    Args:
        scene: Reconstruction after the final measurement filter.
        min_measurements: Minimum number of measurements a camera must keep.
        min_track_length: Minimum track length after removing the dropped cameras' measurements.

    Returns:
        The filtered scene (image metadata of all images kept) and the sorted dropped camera indices.
    """
    keep = set(scene.get_valid_camera_indices())
    tracks = list(scene.get_tracks())
    while True:
        counts: Dict[int, int] = {i: 0 for i in keep}
        kept_tracks = []
        for track in tracks:
            measurements = [track.measurement(k) for k in range(track.numberMeasurements())]
            measurements = [(i, uv) for i, uv in measurements if i in keep]
            if len({i for i, _ in measurements}) < min_track_length:
                continue
            new_track = gtsam.SfmTrack(track.point3())
            new_track.r, new_track.g, new_track.b = track.r, track.g, track.b
            for i, uv in measurements:
                new_track.addMeasurement(i, uv)
                counts[i] += 1
            kept_tracks.append(new_track)
        tracks = kept_tracks
        sparse = {i for i, n in counts.items() if n < min_measurements}
        if not sparse:
            break
        keep -= sparse

    out = GtsfmData(scene.number_images())
    for i in scene.get_all_image_ids():
        info = scene.get_image_info(i)
        out.set_image_info(i, name=info.name, shape=info.shape)
    for i in sorted(keep):
        camera = scene.get_camera(i)
        assert camera is not None
        out.add_camera(i, camera)
    for track in tracks:
        out.add_track(track)
    return out, sorted(set(scene.get_valid_camera_indices()) - keep)


def run_triangulated_leaf_ba(
    model_scene: GtsfmData,
    tracks_2d: Sequence[SfmTrack2d],
    ba_options: BundleAdjustmentOptions,
    options: TriangulatedLeafBAOptions = TriangulatedLeafBAOptions(),
    cluster_label: Optional[str] = None,
) -> Tuple[GtsfmData, GtsfmData]:
    """Triangulate the tracks against the model cameras, then run two BA rounds with re-gating in between.

    The pose priors (when ``ba_options.use_pose_prior_all_cameras`` is set) stay centered on the model poses in both
    rounds.

    Args:
        model_scene: Cameras from the geometry model. Its points (lifted from the model's depth) are used only for
            the per-camera depth statistics of the low-angle depth gate.
        tracks_2d: Frontend 2D tracks of this cluster.
        ba_options: Options for both BA rounds.
        options: Gates and thresholds.
        cluster_label: Label used in log messages.

    Returns:
        The final leaf reconstruction, and the round-1 input (triangulated with the model cameras) as the pre-BA
        result.
    """
    prefix = f"[{cluster_label}] " if cluster_label else ""
    cameras = cameras_only(model_scene)
    pose_prior_means = {i: cameras.get_camera(i).pose() for i in cameras.get_valid_camera_indices()}
    optimizer = ba_options.to_optimizer(min_track_length=options.min_track_length)
    triangulation_options = options.triangulation_options()
    sigma_k = options.low_angle_depth_gate_sigma
    depth_stats = model_depth_stats(model_scene) if sigma_k is not None else {}
    low_angle_counts: List[Tuple[int, int]] = []

    def triangulate(scene: GtsfmData) -> GtsfmData:
        """Triangulate all tracks against the scene's cameras, then apply the low-angle depth gate if enabled."""
        triangulated = multi_view_retriangulate_from_2d_tracks(
            scene,
            list(tracks_2d),
            triangulation_options=triangulation_options,
            min_track_length=options.min_track_length,
        )
        if sigma_k is None:
            return triangulated
        gated, n_low, n_kept = gate_low_angle_tracks(
            triangulated, depth_stats, options.min_triangulation_angle_deg, sigma_k
        )
        low_angle_counts.append((n_kept, n_low))
        return gated

    ba1_input = triangulate(cameras)
    if ba1_input.number_tracks() == 0:
        logger.warning("%sNo tracks triangulated; skipping leaf BA.", prefix)
        return ba1_input, ba1_input
    ba1, ba1_error = optimizer.run_simple_ba(ba1_input, pose_prior_means=pose_prior_means)

    ba2_input = triangulate(ba1)
    n_retriangulated = ba2_input.number_tracks()
    ba2_input = ba2_input.filter_landmark_measurements(
        options.inter_round_reproj_px, options.min_track_length, retain_cameras_without_tracks=True
    )
    ba2, ba2_error = optimizer.run_simple_ba(ba2_input, pose_prior_means=pose_prior_means)

    result = ba2.filter_landmark_measurements(
        options.post_ba_reproj_px, options.min_track_length, retain_cameras_without_tracks=True
    )
    dropped: List[int] = []
    if options.min_camera_measurements > 0:
        result, dropped = drop_sparse_cameras(result, options.min_camera_measurements, options.min_track_length)
    logger.info(
        "%s🔍 Triangulated leaf BA: %d tracks -> BA1 (error %.1f) -> %d retriangulated, %d after %.1f px -> BA2 "
        "(error %.1f) -> %d after %.1f px; dropped %d cameras with < %d measurements; low-angle tracks kept "
        "(kept/low per round): %s.",
        prefix,
        ba1_input.number_tracks(),
        ba1_error,
        n_retriangulated,
        ba2_input.number_tracks(),
        options.inter_round_reproj_px,
        ba2_error,
        result.number_tracks(),
        options.post_ba_reproj_px,
        len(dropped),
        options.min_camera_measurements,
        low_angle_counts,
    )
    return result, ba1_input
