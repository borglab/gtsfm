"""Unit tests for the two-round triangulated leaf BA.

Authors: Akshay Krishnan
"""

import unittest

import numpy as np
from gtsam import Cal3Bundler, PinholeCameraCal3Bundler, Point3, Pose3, Rot3, SfmTrack

from gtsfm.bundle.bundle_adjustment import BundleAdjustmentOptions
from gtsfm.cluster_optimizer.triangulated_leaf_ba import (
    TriangulatedLeafBAOptions,
    cameras_only,
    drop_sparse_cameras,
    gate_low_angle_tracks,
    model_depth_stats,
    run_triangulated_leaf_ba,
)
from gtsfm.common.gtsfm_data import GtsfmData
from gtsfm.common.sfm_track import SfmMeasurement, SfmTrack2d

NUM_CAMERAS = 6
NUM_POINTS = 200
FOCAL = 500.0
IMAGE_SIZE = (480, 640)


def _ring_cameras(perturb: float, rng: np.random.Generator) -> dict:
    """Cameras on an arc looking at the origin, optionally with perturbed poses and focal lengths."""
    cameras = {}
    for i in range(NUM_CAMERAS):
        angle = np.deg2rad(-25 + 10 * i)
        center = np.array([6 * np.sin(angle), 0.0, -6 * np.cos(angle)])
        # Camera z-axis points at the origin, x-axis stays horizontal.
        z = -center / np.linalg.norm(center)
        x = np.cross([0.0, 1.0, 0.0], z)
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        rotation = Rot3(np.stack([x, y, z], axis=1))
        if perturb > 0:
            rotation = rotation.compose(Rot3.Expmap(rng.normal(scale=0.01 * perturb, size=3)))
            center = center + rng.normal(scale=0.05 * perturb, size=3)
        focal = FOCAL * (1 + (0.05 * perturb * rng.standard_normal() if perturb > 0 else 0.0))
        calibration = Cal3Bundler(focal, 0.0, 0.0, IMAGE_SIZE[1] / 2, IMAGE_SIZE[0] / 2)
        cameras[i] = PinholeCameraCal3Bundler(Pose3(rotation, Point3(*center)), calibration)
    return cameras


def _scene(cameras: dict) -> GtsfmData:
    """GtsfmData with the given cameras and no tracks."""
    scene = GtsfmData(NUM_CAMERAS)
    for i, camera in cameras.items():
        scene.add_camera(i, camera)
        scene.set_image_info(i, name=f"{i}.jpg", shape=IMAGE_SIZE)
    return scene


def _tracks(cameras: dict, rng: np.random.Generator, noise_px: float = 0.3) -> list:
    """Noisy 2D tracks of random points seen by every camera."""
    points = rng.uniform(-1.5, 1.5, size=(NUM_POINTS, 3))
    tracks = []
    for point in points:
        measurements = [
            SfmMeasurement(i, camera.project(Point3(*point)) + rng.normal(scale=noise_px, size=2))
            for i, camera in cameras.items()
        ]
        tracks.append(SfmTrack2d(measurements))
    return tracks


def _ba_options() -> BundleAdjustmentOptions:
    """Leaf BA options from the leaf-parity config."""
    return BundleAdjustmentOptions(
        robust_ba_mode="GMC",
        use_pose_prior_all_cameras=True,
        cam_pose3_prior_noise_sigma=1.0,
        use_karcher_mean_factor=False,
        use_calibration_prior=True,
        calibration_prior_focal_sigma=50.0,
        calibration_prior_dist_sigma=0.1,
        max_iterations=20,
        min_tracks_per_camera=1,
    )


class TestTriangulatedLeafBA(unittest.TestCase):
    """Tests for run_triangulated_leaf_ba and its helpers."""

    def setUp(self) -> None:
        self.rng = np.random.default_rng(0)
        self.gt_cameras = _ring_cameras(0.0, self.rng)
        self.tracks = _tracks(self.gt_cameras, self.rng)

    def test_recovers_reprojection_from_perturbed_cameras(self) -> None:
        """Starting from perturbed cameras, the leaf BA fits the measurements to well under the final gate."""
        model = _scene(_ring_cameras(1.0, self.rng))
        options = TriangulatedLeafBAOptions(post_ba_reproj_px=2.0)
        result, pre_ba = run_triangulated_leaf_ba(model, self.tracks, _ba_options(), options)

        self.assertEqual(sorted(result.get_valid_camera_indices()), list(range(NUM_CAMERAS)))
        self.assertGreater(pre_ba.number_tracks(), 0.9 * NUM_POINTS)
        # Most tracks survive the final gate with all their measurements.
        self.assertGreater(result.number_tracks(), 0.9 * NUM_POINTS)
        errors = result.get_scene_reprojection_errors()
        self.assertLess(float(np.median(errors)), 1.0)

    def test_drops_cameras_without_enough_measurements(self) -> None:
        """A camera that sees too few tracks is dropped from the result."""
        tracks = [t if k < 5 else type(t)([m for m in t.measurements if m.i != 0]) for k, t in enumerate(self.tracks)]
        model = _scene(self.gt_cameras)
        options = TriangulatedLeafBAOptions(post_ba_reproj_px=2.0, min_camera_measurements=10)
        result, _ = run_triangulated_leaf_ba(model, tracks, _ba_options(), options)
        self.assertNotIn(0, result.get_valid_camera_indices())
        self.assertEqual(len(result.get_valid_camera_indices()), NUM_CAMERAS - 1)

    def test_no_tracks(self) -> None:
        """Without triangulable tracks the cameras are returned untouched."""
        model = _scene(self.gt_cameras)
        result, pre_ba = run_triangulated_leaf_ba(model, [], _ba_options())
        self.assertEqual(result.number_tracks(), 0)
        self.assertEqual(pre_ba.number_tracks(), 0)

    def test_cameras_only(self) -> None:
        """cameras_only keeps the cameras and drops the tracks."""
        scene = _scene(self.gt_cameras)
        track = SfmTrack(Point3(0, 0, 0))
        track.addMeasurement(0, self.gt_cameras[0].project(Point3(0, 0, 0)))
        track.addMeasurement(1, self.gt_cameras[1].project(Point3(0, 0, 0)))
        scene.add_track(track)
        out = cameras_only(scene)
        self.assertEqual(out.number_tracks(), 0)
        self.assertEqual(sorted(out.get_valid_camera_indices()), list(range(NUM_CAMERAS)))

    def test_drop_sparse_cameras_iterates(self) -> None:
        """Dropping one camera can shorten tracks enough to drop another; the filter repeats until stable."""
        scene = _scene(self.gt_cameras)
        point = Point3(0, 0, 0)

        def add(cams):
            track = SfmTrack(point)
            for i in cams:
                track.addMeasurement(i, self.gt_cameras[i].project(point))
            scene.add_track(track)

        for _ in range(3):
            add([2, 3, 4])
        add([0, 1, 2])  # camera 0 and 1 have one measurement each
        add([1, 3, 4])  # camera 1 has two
        out, dropped = drop_sparse_cameras(scene, min_measurements=2, min_track_length=3)
        # Camera 0 has 1 < 2 measurements; dropping it shortens track [0, 1, 2] below 3, so camera 1 has only one
        # left and is dropped too. Camera 5 has none.
        self.assertEqual(dropped, [0, 1, 5])
        self.assertEqual(out.number_tracks(), 3)

    def test_triangulation_angle_floor(self) -> None:
        """With the depth gate on, triangulation accepts angles down to the floor; without it, only the minimum."""
        self.assertEqual(TriangulatedLeafBAOptions().triangulation_options().min_triangulation_angle, 1.0)
        no_gate = TriangulatedLeafBAOptions(low_angle_depth_gate_sigma=None)
        self.assertEqual(no_gate.triangulation_options().min_triangulation_angle, 5.0)

    def test_model_depth_stats(self) -> None:
        """Median and robust sigma of the positive model-point depths per camera; sparse cameras are omitted."""
        scene = _scene({0: _pinhole(0.0)})
        for depth in [4.0, 5.0, 5.0, 6.0, 100.0, -3.0]:
            track = SfmTrack(Point3(0, 0, depth))
            track.addMeasurement(0, np.zeros(2))
            scene.add_track(track)
        stats = model_depth_stats(scene)
        self.assertEqual(stats[0][0], 5.0)
        self.assertAlmostEqual(stats[0][1], 1.4826)
        scene_sparse = _scene({0: _pinhole(0.0)})
        self.assertEqual(model_depth_stats(scene_sparse), {})

    def test_gate_low_angle_tracks(self) -> None:
        """Low-angle tracks within the model depth range are kept, deeper ones dropped; high-angle tracks stay."""
        cameras = {0: _pinhole(0.0), 1: _pinhole(0.2), 2: _pinhole(3.0)}
        scene = _scene(cameras)

        def add(point, cams):
            track = SfmTrack(Point3(*point))
            for i in cams:
                track.addMeasurement(i, cameras[i].project(Point3(*point)))
            scene.add_track(track)

        add((0.1, 0, 5.0), [0, 1])  # ~2.3 deg, depth 5: kept
        add((0.1, 0, 9.0), [0, 1])  # ~1.3 deg, depth 9 > 5 + 3 * 0.5: dropped
        add((1.5, 0, 9.0), [0, 2])  # ~19 deg: kept regardless of depth
        stats = {0: (5.0, 0.5), 1: (5.0, 0.5), 2: (5.0, 0.5)}
        out, n_low, n_kept = gate_low_angle_tracks(scene, stats, min_angle_deg=5.0, sigma_k=3.0)
        self.assertEqual((n_low, n_kept), (2, 1))
        self.assertEqual(sorted(out.get_track(j).point3()[2] for j in range(out.number_tracks())), [5.0, 9.0])
        # A low-angle track seen only by cameras without depth statistics is dropped.
        _, n_low, n_kept = gate_low_angle_tracks(scene, {2: (5.0, 0.5)}, min_angle_deg=5.0, sigma_k=3.0)
        self.assertEqual((n_low, n_kept), (2, 0))


def _pinhole(x: float) -> PinholeCameraCal3Bundler:
    """Camera at (x, 0, 0) looking down +z."""
    return PinholeCameraCal3Bundler(Pose3(Rot3(), Point3(x, 0, 0)), Cal3Bundler(FOCAL, 0, 0, 320, 240))


if __name__ == "__main__":
    unittest.main()
