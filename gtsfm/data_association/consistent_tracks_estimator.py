"""Estimates tracks with a consistency-preserving union-find, as COLMAP and GLOMAP build them.

Plain union-find (``CppDsfTracksEstimator``) unions every match and then drops each component that holds two
keypoints from the same image. On dense match graphs a few wrong matches chain long, well-observed tracks into such
components, so a large share of matched observations is discarded together with them. Here two sets are only
unioned when they share no image; a conflicting match is skipped instead of poisoning the whole component. Image
pairs are processed strongest first (most matches), so a conflict keeps the better-supported association.

Authors: Akshay Krishnan
"""

import time
from typing import Dict, List, Tuple

import numpy as np

import gtsfm.utils.logger as logger_utils
from gtsfm.common.keypoints import Keypoints
from gtsfm.common.sfm_track import SfmMeasurement, SfmTrack2d
from gtsfm.data_association.tracks_estimator_base import TracksEstimatorBase

logger = logger_utils.get_logger()


def consistent_union_find(num_keypoints: int, image_of: np.ndarray, edges: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Union keypoint pairs in order, skipping each union whose two sets already share an image.

    Args:
        num_keypoints: Number of global keypoint ids.
        image_of: (num_keypoints,) image index of each global keypoint id.
        edges: (E, 2) global keypoint id pairs, in processing order.

    Returns:
        Root id per keypoint, number of unions made, and number of unions rejected.
    """
    parent = np.arange(num_keypoints)
    images: Dict[int, set] = {}
    made, rejected = 0, 0

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for a, b in edges.tolist():
        root_a, root_b = find(a), find(b)
        if root_a == root_b:
            continue
        images_a = images.get(root_a) or {int(image_of[root_a])}
        images_b = images.get(root_b) or {int(image_of[root_b])}
        if not images_a.isdisjoint(images_b):
            rejected += 1
            continue
        if len(images_a) < len(images_b):
            root_a, root_b, images_a, images_b = root_b, root_a, images_b, images_a
        parent[root_b] = root_a
        images_a |= images_b
        images[root_a] = images_a
        images.pop(root_b, None)
        made += 1
    roots = np.array([find(x) for x in range(num_keypoints)], dtype=np.int64)
    return roots, made, rejected


class ConsistentTracksEstimator(TracksEstimatorBase):
    """Estimates tracks with a union-find that never puts two keypoints of one image in the same track."""

    def __init__(self, min_track_length: int = 2) -> None:
        """Initializes the estimator.

        Args:
            min_track_length: Tracks with fewer measurements are dropped.
        """
        self._min_track_length = min_track_length

    def run(self, matches_dict: Dict[Tuple[int, int], np.ndarray], keypoints_list: List[Keypoints]) -> List[SfmTrack2d]:
        """Estimate tracks from feature correspondences.

        Args:
            matches_dict: Dict of pairwise matches of type:
                    key: indices for the matched pair of images
                    val: feature indices, as array of Nx2 shape; N being number of features. A row is (feature_idx1,
                         feature_idx2).
            keypoints_list: List of keypoints for each image.

        Returns:
            List of all SfmTrack2d with at least ``min_track_length`` measurements.
        """
        start_time = time.time()
        if any(kps.coordinates.ndim != 2 for kps in keypoints_list):
            raise ValueError("Keypoint coordinates must be 2D arrays.")

        # Global keypoint id = offset of its image + its index in that image.
        kp_offsets = np.concatenate([[0], np.cumsum([len(kps) for kps in keypoints_list])]).astype(np.int64)
        num_keypoints = int(kp_offsets[-1])
        image_of = np.repeat(np.arange(len(keypoints_list)), np.diff(kp_offsets))

        # Strongest pairs first; ties keep the (sorted) pair order so the result is deterministic.
        pairs = sorted(
            (ij for ij, corr in matches_dict.items() if len(corr) > 0), key=lambda ij: (-len(matches_dict[ij]), ij)
        )
        if not pairs:
            return []
        edges = np.concatenate(
            [
                np.stack(
                    [
                        kp_offsets[i1] + matches_dict[(i1, i2)][:, 0].astype(np.int64),
                        kp_offsets[i2] + matches_dict[(i1, i2)][:, 1].astype(np.int64),
                    ],
                    axis=1,
                )
                for i1, i2 in pairs
            ]
        )
        roots, made, rejected = consistent_union_find(num_keypoints, image_of, edges)

        members: Dict[int, List[int]] = {}
        for x in np.unique(edges).tolist():
            members.setdefault(int(roots[x]), []).append(x)
        tracks = []
        for ids in members.values():
            if len(ids) < self._min_track_length:
                continue
            measurements = []
            for x in sorted(ids):
                i = int(image_of[x])
                measurements.append(SfmMeasurement(i, keypoints_list[i].coordinates[x - kp_offsets[i]]))
            tracks.append(SfmTrack2d(measurements))

        logger.info(
            "🚀 ConsistentTracksEstimator took %.2f sec. to estimate %d tracks (%d unions, %d rejected).",
            time.time() - start_time,
            len(tracks),
            made,
            rejected,
        )
        return tracks
