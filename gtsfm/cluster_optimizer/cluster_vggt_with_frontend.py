"""Cluster optimizer that combines a traditional MVO frontend with VGGT geometry + BA."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Hashable, NamedTuple, Optional

import gtsam
import numpy as np
import torch
from dask.delayed import delayed
from gtsam import Point2, Point3, SfmTrack

import gtsfm.common.types as gtsfm_types
from gtsfm.bundle.bundle_adjustment import BundleAdjustmentOptions
from gtsfm.cluster_optimizer.cluster_mvo import ClusterMVO
from gtsfm.cluster_optimizer.cluster_optimizer_base import ClusterComputationGraph, ClusterContext
from gtsfm.cluster_optimizer.cluster_vggt import (
    _VGGT_PIPELINE_LOCK,
    _aggregate_vggt_metrics,
    _load_vggt_inputs,
    _model_loading_plan,
    _resolve_vggt_model,
    _run_cluster_ba,
    _save_pre_ba_reconstruction_as_text,
    _save_reconstruction_as_text,
)
from gtsfm.cluster_optimizer.triangulated_leaf_ba import TriangulatedLeafBAOptions, run_triangulated_leaf_ba
from gtsfm.common.gtsfm_data import GtsfmData
from gtsfm.common.keypoints import Keypoints
from gtsfm.common.sfm_track import SfmTrack2d
from gtsfm.data_association.consistent_tracks_estimator import ConsistentTracksEstimator
from gtsfm.frontend.correspondence_generator.correspondence_generator_base import CorrespondenceGeneratorBase
from gtsfm.frontend.vggt_geometry_transformer import VggtGeometryTransformer
from gtsfm.multi_view_optimizer import get_2d_tracks
from gtsfm.products.visibility_graph import visibility_graph_keys
from gtsfm.two_view_estimator import TwoViewEstimator
from gtsfm.ui.gtsfm_process import UiMetadata
from gtsfm.utils import torch as torch_utils
from gtsfm.utils.logger import get_logger
from gtsfm.view_graph_estimator import view_graph_calibration

logger = get_logger()


class VggtGeometryResult(NamedTuple):
    """Outputs of VGGT geometry prediction needed for downstream processing."""

    cameras: dict[int, gtsfm_types.CAMERA_TYPE]
    dense_points: np.ndarray  # (N, H, W, 3) world-space 3D points per pixel
    depth_confidence: np.ndarray  # (N, H, W) per-pixel depth confidence scores
    original_coords: np.ndarray  # (N, 6) VGGT crop/pad metadata


def _extract_v_corr_idxs(two_view_results) -> dict:
    """Pull verified correspondence index arrays out of two-view results."""
    return {ij: result.v_corr_idxs for ij, result in two_view_results.items()}


TRACK_BUILDERS = ("dsf", "consistent")
POINT_INITS = ("depth", "triangulate")


def _build_2d_tracks(
    correspondences: dict[tuple[int, int], np.ndarray], keypoints: list[Keypoints], track_builder: str
) -> list[SfmTrack2d]:
    """Build 2D tracks with the selected track builder.

    Args:
        correspondences: Verified keypoint index pairs per image pair.
        keypoints: Keypoints per image.
        track_builder: "dsf" (union-find that drops every component with two keypoints in one image) or
            "consistent" (union-find that skips the conflicting unions instead; see ConsistentTracksEstimator).

    Returns:
        The 2D tracks.
    """
    if track_builder == "consistent":
        return ConsistentTracksEstimator().run(correspondences, keypoints)
    return get_2d_tracks(correspondences, keypoints)


def _identity(x):
    """Wrap an eager value as a single delayed node (so it is embedded once, not per consumer)."""
    return x


def _get_image_shapes(loader, image_indices: tuple[int, ...]) -> dict[int, tuple[int, int]]:
    """Return original (height, width) for each requested image index."""
    return {idx: loader.get_image(idx).value_array.shape[:2] for idx in image_indices}


def _run_vggt_geometry(
    image_batch: torch.Tensor,
    original_coords: torch.Tensor,
    *,
    transformer: VggtGeometryTransformer,
    image_indices: tuple[int, ...],
    seed: int = 42,
    model_cache_key: Hashable | None = None,
    loader_kwargs: dict[str, Any] | None = None,
    weights_path: Optional[Path] = None,
    cluster_label: Optional[str] = None,
) -> VggtGeometryResult:
    """Run geometry exclusively per worker, including model loading and GPU-to-CPU transfer.

    Share the VGGT pipeline guard because both paths mutate the same cached models. CPU
    correspondence generation, image loading, and bundle adjustment remain outside this guard.
    Separate worker processes retain independent guards and GPU execution.
    """
    with _VGGT_PIPELINE_LOCK:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        if cluster_label:
            logger.info("🔵 Running VGGT geometry on %s with %d images.", cluster_label, image_batch.shape[0])

        cached_model = _resolve_vggt_model(model_cache_key, loader_kwargs)
        geo_output = transformer.predict(image_batch, model=cached_model, weights_path=weights_path)

        original_coords_np = original_coords.to(torch.float32).cpu().numpy()
        cameras = {
            global_idx: torch_utils.camera_from_matrices(
                geo_output.extrinsic[local_idx].to(torch.float32).cpu().numpy(),
                geo_output.intrinsic[local_idx].to(torch.float32).cpu().numpy(),
                crop_coords=original_coords_np[local_idx],
                # Cal3_S2 keeps fx and fy distinct until _scale_camera_intrinsics. Averaging into
                # Cal3Bundler happens there, after the per-axis scale, when use_cal3_bundler is set.
                use_cal3_bundler=False,
            )
            for local_idx, global_idx in enumerate(image_indices)
        }

        result = VggtGeometryResult(
            cameras=cameras,
            dense_points=geo_output.dense_points.to(torch.float32).cpu().numpy(),
            depth_confidence=geo_output.depth_confidence.to(torch.float32).cpu().numpy(),
            original_coords=original_coords_np,
        )

        if geo_output.device.type == "cuda":
            del geo_output
            torch.cuda.empty_cache()

        return result


def _scale_camera_intrinsics(
    camera: gtsfm_types.CAMERA_TYPE,
    scale_x: float,
    scale_y: float,
    use_cal3_bundler: bool = False,
) -> gtsfm_types.CAMERA_TYPE:
    """Map resized-frame intrinsics into original-image pixels. Pose is unchanged.

    ``cx`` and ``cy`` already include the ``original_coords`` left/top shift, so they live in the
    resized frame whose size is ``(scaled_w, scaled_h)``. The two ratios are ``orig_W / scaled_w``
    and ``orig_H / scaled_h``:

        fx' = fx * scale_x,  cx' = cx * scale_x
        fy' = fy * scale_y,  cy' = cy * scale_y

    A ``Cal3_S2`` input keeps those separate focals. ``use_cal3_bundler`` averages them afterward
    into a ``Cal3Bundler``, which is exact when the scaled focals agree. A ``Cal3Bundler`` input
    has already lost a distinct ``fy`` (``fy()`` aliases ``fx()``).
    """
    pose = camera.pose()
    cal = camera.calibration()
    fx = float(cal.fx()) * scale_x
    fy = float(cal.fy()) * scale_y
    px = float(cal.px()) * scale_x
    py = float(cal.py()) * scale_y
    if isinstance(cal, gtsam.Cal3_S2) and not use_cal3_bundler:
        return gtsam.PinholeCameraCal3_S2(pose, gtsam.Cal3_S2(fx, fy, 0.0, px, py))
    if isinstance(cal, (gtsam.Cal3Bundler, gtsam.Cal3_S2)):
        k1 = cal.k1() if isinstance(cal, gtsam.Cal3Bundler) else 0.0
        k2 = cal.k2() if isinstance(cal, gtsam.Cal3Bundler) else 0.0
        return gtsam.PinholeCameraCal3Bundler(
            pose,
            gtsam.Cal3Bundler((fx + fy) / 2.0, k1, k2, px, py),
        )
    raise ValueError(f"Unsupported calibration type: {type(cal)}")


def _build_gtsfm_data_from_vggt_depth(
    vggt_result: VggtGeometryResult,
    tracks_2d: list[SfmTrack2d],
    image_shapes: dict[int, tuple[int, int]],
    image_indices: tuple[int, ...],
    num_images: int,
    min_track_length: int = 2,
    refined_intrinsics: Optional[dict[int, gtsfm_types.CALIBRATION_TYPE]] = None,
    use_cal3_bundler: bool = False,
) -> GtsfmData:
    """Build GtsfmData using VGGT cameras (rescaled to original resolution) and frontend 2D tracks.

    VGGT camera intrinsics are scaled from VGGT pixel space to original image resolution so
    that the frontend keypoints (in original coords) can be used directly as BA measurements.
    VGGT pixel coordinates are used only to look up per-pixel depth values for 3D initialisation.

    Args:
        vggt_result: Cameras, dense 3D points, and crop metadata from VGGT.
        tracks_2d: 2D feature tracks from the frontend (in original image coordinates).
        image_shapes: Original (height, width) per global image index.
        image_indices: Ordered global image indices corresponding to the N VGGT frames.
        num_images: Total number of images in the scene.
        min_track_length: Minimum observations per track; shorter tracks are dropped.

    Returns:
        GtsfmData with intrinsics-rescaled VGGT cameras and depth-initialised tracks whose
        2D measurements are in the original keypoint coordinate system.
    """
    cameras = vggt_result.cameras
    dense_points = vggt_result.dense_points  # (N, H_vggt, W_vggt, 3)
    depth_confidence = vggt_result.depth_confidence  # (N, H_vggt, W_vggt)
    original_coords = vggt_result.original_coords  # (N, 6): [left, top, right, bottom, sw, sh]

    _, H_vggt, W_vggt = dense_points.shape[:3]
    global_to_local = {gidx: lidx for lidx, gidx in enumerate(image_indices)}

    # Register cameras with intrinsics in original image resolution. If
    # `refined_intrinsics` is supplied (global or per-cluster calibration), use those directly;
    # cameras ABSENT from it fall back to rescaling the model's predicted intrinsics from model
    # pixel space, same as when no refinement is supplied at all.
    gtsfm_data = GtsfmData(number_images=num_images)
    for global_idx, camera in cameras.items():
        if global_idx in image_shapes and global_idx in global_to_local:
            if refined_intrinsics is not None and global_idx in refined_intrinsics:
                camera = gtsfm_types.create_camera(camera.pose(), refined_intrinsics[global_idx])
            else:
                orig_H, orig_W = image_shapes[global_idx]
                local_idx = global_to_local[global_idx]
                scaled_W = float(original_coords[local_idx, 4])
                scaled_H = float(original_coords[local_idx, 5])
                scale_x = orig_W / scaled_W if scaled_W > 0 else 1.0
                scale_y = orig_H / scaled_H if scaled_H > 0 else 1.0
                camera = _scale_camera_intrinsics(camera, scale_x, scale_y, use_cal3_bundler=use_cal3_bundler)
        gtsfm_data.add_camera(global_idx, camera)

    for track_2d in tracks_2d:
        if track_2d.number_measurements() < min_track_length:
            continue

        points_3d: list[np.ndarray] = []
        confidences: list[float] = []
        # Every verified SIFT measurement is a valid BA constraint regardless of whether the model
        # predicted confident depth at that keypoint; only confident depth anchors the 3D-point init.
        # The pre-BA reprojection filter then prunes observations whose pose is inconsistent —
        # keeping cameras whose keypoints fell in zero-confidence regions (low-texture/transient)
        # but whose pose is sound constrained in the cluster BA, instead of letting them drift as
        # under-constrained cameras. (This is the June-27 golden-run semantics; constraining only
        # confident-depth measurements degrades the per-cluster BA.)
        all_measurements: list[tuple[int, np.ndarray]] = []

        for m in track_2d.measurements:
            global_idx = m.i
            if global_idx not in global_to_local or global_idx not in image_shapes:
                continue

            local_idx = global_to_local[global_idx]
            orig_H, orig_W = image_shapes[global_idx]

            # Map frontend keypoints into VGGT dense-map coordinates using the actual
            # per-axis resized image dimensions plus the crop/pad offsets recorded in
            # original_coords for this image.
            left, top = original_coords[local_idx, 0], original_coords[local_idx, 1]
            scaled_W, scaled_H = original_coords[local_idx, 4], original_coords[local_idx, 5]
            u_scale = scaled_W / orig_W if orig_W > 0 else 0.0
            v_scale = scaled_H / orig_H if orig_H > 0 else 0.0
            u_c = int(np.clip(round(m.uv[0] * u_scale - left), 0, W_vggt - 1))
            v_c = int(np.clip(round(m.uv[1] * v_scale - top), 0, H_vggt - 1))

            all_measurements.append((global_idx, m.uv))  # original keypoint coords; always a BA constraint

            pt3d = dense_points[local_idx, v_c, u_c]
            conf = float(depth_confidence[local_idx, v_c, u_c])
            if np.isfinite(pt3d).all() and conf > 0.0:
                points_3d.append(pt3d)
                confidences.append(conf)

        # Need at least min_track_length CONFIDENT depths to anchor the 3D point (the total
        # measurement count, incl. zero-confidence keypoints, is gated separately below).
        if len(points_3d) < min_track_length:
            continue

        weights = np.array(confidences)
        weights /= weights.sum()
        point_3d_mean = np.average(points_3d, axis=0, weights=weights)
        sfm_track = SfmTrack(Point3(*point_3d_mean.astype(float)))
        for gidx, uv in all_measurements:
            if gidx in cameras:
                sfm_track.addMeasurement(gidx, Point2(*uv.astype(float)))

        if sfm_track.numberMeasurements() >= min_track_length:
            gtsfm_data.add_track(sfm_track)

    logger.info("Built GtsfmData with %d cameras and %d tracks.", len(cameras), gtsfm_data.number_tracks())
    return gtsfm_data


def _refine_vggt_intrinsics_via_view_graph(
    vggt_result: VggtGeometryResult,
    v_corr_idxs: dict,
    keypoints_list: list,
    image_shapes: dict[int, tuple[int, int]],
    image_indices: tuple[int, ...],
    use_cal3_bundler: bool = False,
) -> dict[int, gtsfm_types.CALIBRATION_TYPE]:
    """Refine focal lengths via Fetzer joint optimization over F-matrix edges.

    Returns intrinsics in ORIGINAL image coordinates (suitable for use with the
    frontend keypoints). VGGT's predicted intrinsics are rescaled to original
    image coords first, then handed to `calibrate_view_graph` as the initial
    estimate. VGGT's predicted poses are unchanged — only intrinsics are refined.
    """
    initial_intrinsics: dict[int, gtsfm_types.CALIBRATION_TYPE] = {}
    for local_idx, global_idx in enumerate(image_indices):
        if global_idx in vggt_result.cameras and global_idx in image_shapes:
            orig_H, orig_W = image_shapes[global_idx]
            scaled_W = float(vggt_result.original_coords[local_idx, 4])
            scaled_H = float(vggt_result.original_coords[local_idx, 5])
            scale_x = orig_W / scaled_W if scaled_W > 0 else 1.0
            scale_y = orig_H / scaled_H if scaled_H > 0 else 1.0
            scaled_cam = _scale_camera_intrinsics(
                vggt_result.cameras[global_idx], scale_x, scale_y, use_cal3_bundler=use_cal3_bundler
            )
            initial_intrinsics[global_idx] = scaled_cam.calibration()

    keypoints = {gidx: keypoints_list[gidx] for gidx in image_indices}
    refined, _edges_to_remove = view_graph_calibration.calibrate_view_graph(
        v_corr_idxs_dict=v_corr_idxs,
        keypoints=keypoints,
        initial_intrinsics=initial_intrinsics,
    )
    return refined


class ClusterVGGTWithFrontend(ClusterMVO):
    """Cluster optimizer that combines a traditional MVO frontend with VGGT poses.

    Camera poses come from VGGT geometry prediction. 2D feature tracks come from the
    frontend (correspondence generation + two-view estimation). Each track's 3D point is
    initialised from VGGT's dense depth map rather than via triangulation, then refined
    by cluster-level bundle adjustment.
    """

    def __init__(
        self,
        correspondence_generator: CorrespondenceGeneratorBase,
        two_view_estimator: TwoViewEstimator,
        geometry_transformer: VggtGeometryTransformer | None = None,
        ba_options: BundleAdjustmentOptions | None = None,
        # Cluster BA params
        pre_ba_max_reproj_error: float = 14.0,
        post_ba_max_reproj_error: float = 3.0,
        drop_camera_with_no_track: bool = False,
        min_track_length: int = 2,
        # VGGT model loading
        weights_path: Optional[str] = None,
        input_mode: str = "crop",
        seed: int = 42,
        model_cache_key: Hashable | None = None,
        use_model_cache: bool = True,
        metric_constructed_only: bool = False,
        # Frontend params
        save_two_view_viz: bool = False,
        pose_angular_error_thresh: float = 3,
        output_worker: Optional[str] = None,
        use_view_graph_calibration: bool = False,
        # Prefer ONE global Fetzer calibration — computed once over the full verified view graph by
        # the SceneOptimizer and supplied via ClusterContext.global_refined_intrinsics — over the
        # per-cluster calibration. Per-cluster Fetzer only sees a cluster's own F-edges and falls
        # back to the model-predicted focal for thinly-connected cameras; the global solve gives a
        # camera the SAME anchor in every cluster that shares it. Precedes use_view_graph_calibration.
        use_global_view_graph_calibration: bool = False,
        # Run the per-cluster pose+structure BA. OFF keeps the model poses + calibration-chain intrinsics
        # verbatim; structure polishing then happens in the pose-pinned merge BAs and the final
        # retriangulation. The validated Brussels recipe runs with this OFF.
        run_per_cluster_ba: bool = True,
        # After the per-axis scale, average fx and fy into a Cal3Bundler. Off leaves the Cal3_S2
        # from the geometry result, with the two scaled focals still separate.
        use_cal3_bundler: bool = False,
        use_multi_view_retriangulation: bool = False,
        # 2D track builder: "dsf" or "consistent" (keeps the consistent part of components that DSF drops whole).
        track_builder: str = "dsf",
        # BA initialization: "depth" lifts track points from the model's depth maps and runs _run_cluster_ba;
        # "triangulate" keeps only the model cameras and runs the two-round triangulated leaf BA
        # (run_triangulated_leaf_ba), gated by triangulated_leaf_ba_options instead of the pre/post BA errors.
        point_init: str = "depth",
        triangulated_leaf_ba_options: TriangulatedLeafBAOptions | None = None,
    ) -> None:
        if track_builder not in TRACK_BUILDERS:
            raise ValueError(f"track_builder must be one of {TRACK_BUILDERS}, got {track_builder!r}.")
        if point_init not in POINT_INITS:
            raise ValueError(f"point_init must be one of {POINT_INITS}, got {point_init!r}.")
        if point_init == "triangulate" and not run_per_cluster_ba:
            raise ValueError("point_init='triangulate' runs the per-cluster BA; it needs run_per_cluster_ba=True.")
        super().__init__(
            correspondence_generator=correspondence_generator,
            two_view_estimator=two_view_estimator,
            multiview_optimizer=None,  # VGGT depth replaces triangulation + MVO
            save_two_view_viz=save_two_view_viz,
            pose_angular_error_thresh=pose_angular_error_thresh,
            output_worker=output_worker,
        )
        self.geometry_transformer = geometry_transformer or VggtGeometryTransformer()
        self.ba_options = ba_options or BundleAdjustmentOptions()
        self._pre_ba_max_reproj_error = pre_ba_max_reproj_error
        self._post_ba_max_reproj_error = post_ba_max_reproj_error
        self._drop_camera_with_no_track = drop_camera_with_no_track
        self._min_track_length = min_track_length
        self._metric_constructed_only = metric_constructed_only
        self._input_mode = input_mode
        self._seed = seed
        self._use_view_graph_calibration = use_view_graph_calibration
        self._use_global_view_graph_calibration = use_global_view_graph_calibration
        self._run_per_cluster_ba = run_per_cluster_ba
        self._use_cal3_bundler = use_cal3_bundler
        self._use_multi_view_retriangulation = use_multi_view_retriangulation
        self._track_builder = track_builder
        self._point_init = point_init
        self._triangulated_leaf_ba_options = triangulated_leaf_ba_options or TriangulatedLeafBAOptions()

        self._weights_path = Path(weights_path) if weights_path is not None else None
        self._loader_kwargs, self._model_cache_key = _model_loading_plan(
            self.geometry_transformer, self._weights_path, model_cache_key, use_model_cache
        )

    def __repr__(self) -> str:
        components = [
            f"correspondence_generator={self.correspondence_generator}",
            f"two_view_estimator={self.two_view_estimator}",
            # Transformers without a `config` (e.g. VggtOmegaGeometryTransformer) contribute their class
            # name to the cache key instead — stable across runs and distinct from any VGGT config repr.
            f"geometry_transformer="
            f"{getattr(self.geometry_transformer, 'config', None) or type(self.geometry_transformer).__name__}",
            f"ba_options={self.ba_options}",
            # Calibration flags change the reconstruction; include them in the repr that seeds the
            # per-cluster cache key (ClusterOptimizerCacher hashes repr(optimizer)).
            f"calib=(vgc={self._use_view_graph_calibration},global={self._use_global_view_graph_calibration})",
            f"clusterba={self._run_per_cluster_ba}",
            f"bundler={self._use_cal3_bundler}",
        ]
        # Only non-default values are added, so existing cluster cache keys stay valid.
        if self._track_builder != "dsf":
            components.append(f"tracks={self._track_builder}")
        if self._point_init != "depth":
            components.append(f"point_init={self._point_init}, leaf_ba={self._triangulated_leaf_ba_options}")
        return "ClusterVGGTWithFrontend(\n  " + ",\n  ".join(components) + "\n)"

    @property
    def uses_global_view_graph_calibration(self) -> bool:
        """Whether this optimizer expects global focals from the SceneOptimizer via ClusterContext."""
        return self._use_global_view_graph_calibration

    @staticmethod
    def get_ui_metadata() -> UiMetadata:
        return UiMetadata(
            display_name="VGGT + Frontend",
            input_products=("Key Images",),
            output_products=("VGGT Reconstruction",),
            parent_plate="Cluster Optimizer",
        )

    def create_computation_graph(self, context: ClusterContext) -> ClusterComputationGraph | None:
        keys = sorted(visibility_graph_keys(context.visibility_graph))
        if not keys:
            return None

        global_indices = tuple(int(idx) for idx in keys)
        image_filenames = context.loader.image_filenames()
        image_names = tuple(str(image_filenames[idx]) for idx in keys)

        # This cluster's 2D tracks. When the context carries the globally-verified correspondences,
        # subset them to this cluster's edges and build the tracks EAGERLY in the main process — the
        # per-cluster frontend would recompute the identical per-edge result (same edges, same two-view
        # estimator), serially and redundantly across overlapping clusters. Without them (optimizer used
        # standalone), run the traditional per-cluster frontend.
        if context.global_v_corr_idxs_dict is not None and context.global_keypoints is not None:
            cluster_v_corr = {
                ij: context.global_v_corr_idxs_dict[ij]
                for ij in context.visibility_graph
                if ij in context.global_v_corr_idxs_dict
            }
            tracks_2d = _build_2d_tracks(cluster_v_corr, context.global_keypoints, self._track_builder)
            logger.info(
                "♻️  [%s] Reusing global correspondences: %d/%d cluster edges → %d tracks (frontend skipped).",
                context.label,
                len(cluster_v_corr),
                len(context.visibility_graph),
                len(tracks_2d),
            )
            v_corr_idxs_graph = delayed(_identity)(cluster_v_corr)
            tracks_2d_graph = delayed(_identity)(tracks_2d)
            padded_keypoints_graph = delayed(_identity)(context.global_keypoints)
            io_tasks, metrics = [], []
        else:
            frontend_graphs = self._build_frontend_graphs(context)
            io_tasks, metrics = self._build_frontend_output_graphs(context, frontend_graphs)
            v_corr_idxs_graph = delayed(_extract_v_corr_idxs)(frontend_graphs.two_view_results)
            tracks_2d_graph = delayed(_build_2d_tracks)(
                v_corr_idxs_graph, frontend_graphs.padded_keypoints, self._track_builder
            )
            padded_keypoints_graph = frontend_graphs.padded_keypoints

        # VGGT geometry prediction → cameras + dense 3D points.
        image_batch_graph, original_coords_graph = delayed(_load_vggt_inputs, nout=2)(
            context.loader,
            global_indices,
            mode=self._input_mode,
            transformer=self.geometry_transformer,
            output_root=str(context.output_paths.results),
            image_names=image_names,
        )
        vggt_result_graph = delayed(_run_vggt_geometry)(
            image_batch_graph,
            original_coords_graph,
            transformer=self.geometry_transformer,
            image_indices=global_indices,
            seed=self._seed,
            model_cache_key=self._model_cache_key,
            loader_kwargs=self._loader_kwargs or None,
            weights_path=self._weights_path,
            cluster_label=context.label,
        )

        # Original image shapes (needed to map frontend pixel coords → VGGT pixel coords).
        image_shapes_graph = delayed(_get_image_shapes)(context.loader, global_indices)

        # Intrinsics for the BA cameras (the model's poses are always kept). Per-camera preference:
        #   1. GLOBAL Fetzer focals (one solve over the full verified view graph, via ClusterContext)
        #      — the same anchor for a camera in every cluster that shares it.
        #   2. Per-cluster Fetzer refinement over this cluster's F-matrices (use_view_graph_calibration;
        #      keeps the model's predicted poses).
        #   3. The geometry model's predicted focal, rescaled to original resolution — also the fallback
        #      for cameras absent from 1 (e.g. no qualifying F-edge anywhere).
        refined_intrinsics_graph = None
        if self._use_global_view_graph_calibration and context.global_refined_intrinsics:
            refined_intrinsics_graph = {
                idx: context.global_refined_intrinsics[idx]
                for idx in global_indices
                if idx in context.global_refined_intrinsics
            }
        elif self._use_view_graph_calibration:
            refined_intrinsics_graph = delayed(_refine_vggt_intrinsics_via_view_graph)(
                vggt_result_graph,
                v_corr_idxs_graph,
                padded_keypoints_graph,
                image_shapes_graph,
                global_indices,
                use_cal3_bundler=self._use_cal3_bundler,
            )

        # Build GtsfmData: lift 2D tracks to 3D using VGGT depth map. Triangulation uses the lifted points only for
        # the low-angle depth gate's per-camera depth statistics, so without that gate it needs only the cameras.
        lift_tracks = (
            self._point_init == "depth" or self._triangulated_leaf_ba_options.low_angle_depth_gate_sigma is not None
        )
        ba_input_graph = delayed(_build_gtsfm_data_from_vggt_depth)(
            vggt_result_graph,
            tracks_2d_graph if lift_tracks else [],
            image_shapes=image_shapes_graph,
            image_indices=global_indices,
            num_images=context.num_images,
            min_track_length=self._min_track_length,
            refined_intrinsics=refined_intrinsics_graph,
            use_cal3_bundler=self._use_cal3_bundler,
        )

        # Cluster-level BA.
        if self._point_init == "triangulate":
            ba_result_graph, pre_ba_result_graph = delayed(run_triangulated_leaf_ba, nout=2)(
                ba_input_graph,
                tracks_2d_graph,
                ba_options=self.ba_options,
                options=self._triangulated_leaf_ba_options,
                cluster_label=context.label,
            )
        else:
            ba_result_graph, pre_ba_result_graph = delayed(_run_cluster_ba, nout=2)(
                ba_input_graph,
                ba_options=self.ba_options,
                pre_ba_max_reproj_error=self._pre_ba_max_reproj_error,
                post_ba_max_reproj_error=self._post_ba_max_reproj_error,
                drop_camera_with_no_track=self._drop_camera_with_no_track,
                min_track_length=self._min_track_length,
                cluster_label=context.label,
                tracks_2d=tracks_2d_graph,
                use_multi_view_retriangulation=self._use_multi_view_retriangulation,
                run_bundle_adjustment=self._run_per_cluster_ba,
            )

        # SIFT/depth tracks have geometry and observations, but no RGB. Use the same
        # loader-resolution images as the frontend, after BA/retriangulation has
        # finished creating tracks. Share the image map between both exports.
        images_graph = context.get_delayed_image_map()
        ba_result_graph = delayed(self._annotate_scene_with_images)(ba_result_graph, images_graph)
        pre_ba_result_graph = delayed(self._annotate_scene_with_images)(pre_ba_result_graph, images_graph)

        # Metrics + I/O.
        cameras_gt = [context.one_view_data_dict[idx].camera_gt for idx in range(context.num_images)]
        metrics.append(
            delayed(_aggregate_vggt_metrics)(
                ba_result_graph,
                cameras_gt=cameras_gt,
                pre_ba_result=pre_ba_result_graph,
                save_dir=str(context.output_paths.metrics),
                metric_constructed_only=self._metric_constructed_only,
            )
        )
        with self._output_annotation():
            io_tasks.append(delayed(_save_reconstruction_as_text)(ba_result_graph, context.output_paths.results))
            io_tasks.append(
                delayed(_save_pre_ba_reconstruction_as_text)(pre_ba_result_graph, context.output_paths.results)
            )

        return ClusterComputationGraph(
            io_tasks=tuple(io_tasks),
            metric_tasks=tuple(metrics),
            sfm_result=ba_result_graph,
        )
