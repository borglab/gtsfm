"""Unit tests for the ConsistentTracksEstimator class.

Authors: Akshay Krishnan
"""

import unittest

import numpy as np

from gtsfm.common.keypoints import Keypoints
from gtsfm.data_association.consistent_tracks_estimator import ConsistentTracksEstimator, consistent_union_find
from gtsfm.data_association.cpp_dsf_tracks_estimator import CppDsfTracksEstimator
from tests.data_association.test_dsf_tracks_estimator import (
    get_dummy_keypoints_list,
    get_dummy_matches,
    get_nontransitive_matches,
)


def _track_sets(tracks) -> set:
    """Each track as a frozenset of (image index, rounded u, rounded v)."""
    return {frozenset((m.i, int(round(m.uv[0])), int(round(m.uv[1]))) for m in t.measurements) for t in tracks}


class TestConsistentTracksEstimator(unittest.TestCase):
    """Tests for the consistency-preserving union-find track builder."""

    def setUp(self) -> None:
        self.estimator = ConsistentTracksEstimator()

    def test_matches_dsf_without_conflicts(self) -> None:
        """Without conflicting matches the result equals plain union-find."""
        keypoints = get_dummy_keypoints_list()
        matches = get_dummy_matches()
        tracks = self.estimator.run(matches, keypoints)
        self.assertEqual(_track_sets(tracks), _track_sets(CppDsfTracksEstimator().run(matches, keypoints)))
        self.assertEqual(len(tracks), 4)

    def test_nontransitive_keeps_consistent_tracks(self) -> None:
        """A conflicting match is skipped instead of dropping the whole component (which DSF does)."""
        keypoints = get_dummy_keypoints_list()
        matches = get_nontransitive_matches()
        self.assertEqual(len(CppDsfTracksEstimator().run(matches, keypoints)), 0)

        tracks = self.estimator.run(matches, keypoints)
        # Pairs are tied at one match, so they are processed in sorted order: (0,1), (0,2) and (0,3) union, then
        # (2,3) is rejected because both sets already contain image 0.
        expected = {
            frozenset({(0, 1, 1), (1, 3, 3), (2, 4, 4)}),
            frozenset({(0, 2, 2), (3, 5, 5)}),
        }
        self.assertEqual(_track_sets(tracks), expected)
        for track in tracks:
            images = [m.i for m in track.measurements]
            self.assertEqual(len(images), len(set(images)))

    def test_strongest_pair_wins_conflict(self) -> None:
        """When two matches conflict, the one from the pair with more matches is kept."""
        keypoints = [Keypoints(np.arange(6, dtype=float).reshape(3, 2) * (i + 1)) for i in range(3)]
        matches = {
            (0, 1): np.array([[0, 0]]),  # weak pair
            (0, 2): np.array([[1, 0], [2, 1], [0, 2]]),  # strong pair: keypoint (2, 0) goes with (0, 1)
            (1, 2): np.array([[0, 0]]),  # conflicts with the strong pair's (0,1)-(2,0) link
        }
        tracks = self.estimator.run(matches, keypoints)
        by_kp = {}
        for t, track in enumerate(tracks):
            for m in track.measurements:
                by_kp[(m.i, tuple(m.uv))] = t
        kp = lambda i, k: (i, tuple(keypoints[i].coordinates[k]))  # noqa: E731
        self.assertEqual(by_kp[kp(0, 1)], by_kp[kp(2, 0)])
        self.assertNotEqual(by_kp[kp(0, 0)], by_kp[kp(2, 0)])

    def test_min_track_length(self) -> None:
        """Tracks shorter than ``min_track_length`` are dropped."""
        tracks = ConsistentTracksEstimator(min_track_length=3).run(get_dummy_matches(), get_dummy_keypoints_list())
        self.assertEqual(len(tracks), 1)
        self.assertEqual(len(tracks[0].measurements), 3)

    def test_union_find_counts(self) -> None:
        """The union-find reports how many unions it made and rejected."""
        image_of = np.array([0, 1, 0])
        roots, made, rejected = consistent_union_find(3, image_of, np.array([[0, 1], [1, 2]]))
        self.assertEqual((made, rejected), (1, 1))
        self.assertEqual(roots[0], roots[1])
        self.assertNotEqual(roots[1], roots[2])

    def test_empty_matches(self) -> None:
        """No matches gives no tracks."""
        self.assertEqual(self.estimator.run({}, get_dummy_keypoints_list()), [])

    def test_nonrank2_keypoint_coordinates_raises(self) -> None:
        """Keypoint coordinates must be 2D."""
        with self.assertRaises(ValueError):
            self.estimator.run({(0, 1): np.array([[0, 0]])}, [Keypoints(np.zeros((1, 2))), Keypoints(np.zeros((0,)))])


if __name__ == "__main__":
    unittest.main()
