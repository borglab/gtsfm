"""Decorator which implements a cache for the two-view estimator class.

Authors: Ayush Baid
"""

from pathlib import Path
from typing import Any, List, Optional

import numpy as np

import gtsfm.common.types as gtsfm_types
import gtsfm.utils.cache as cache_utils
import gtsfm.utils.io as io_utils
import gtsfm.utils.logger as logger_utils
from gtsfm.common.keypoints import Keypoints
from gtsfm.common.pose_prior import PosePrior
from gtsfm.products.two_view_result import TwoViewResult
from gtsfm.two_view_estimator import TwoViewEstimator

# Number of first K keypoints from each image to use to create cache key.
NUM_KEYPOINTS_TO_SAMPLE_FOR_HASH = 10

# Number of first K correspondence indices from image pair to use to create cache key.
NUM_CORRESPONDENCES_TO_SAMPLE_FOR_HASH = 10

CACHE_ROOT_PATH = Path(__file__).resolve().parent.parent / "cache"
_CACHE_VERSION = 2

logger = logger_utils.get_logger()


class TwoViewEstimatorCacher(TwoViewEstimator):
    """Caches two-view relative pose estimation results for an image pair."""

    def __init__(self, two_view_estimator_obj: TwoViewEstimator) -> None:
        self._two_view_estimator = two_view_estimator_obj
        self._verifier_key = self._two_view_estimator._verifier.__repr__()

    def __repr__(self) -> str:
        return f"TwoViewEstimatorCacher(v{_CACHE_VERSION}, {self._two_view_estimator!r})"

    def __get_cache_path(self, cache_key: str) -> Path:
        """Gets the file path to the cache bz2 file from the cache key."""
        return CACHE_ROOT_PATH / "two_view_estimator" / f"v{_CACHE_VERSION}_{cache_key}.pbz2"

    def __generate_cache_key(
        self, keypoints_i1: Keypoints, keypoints_i2: Keypoints, putative_corr_idxs: np.ndarray
    ) -> str:
        """Generates a cache key according to keypoint coordinates and putative correspondence indices."""
        if putative_corr_idxs.size == 0:  # catch no correspondences
            return cache_utils.generate_hash_for_numpy_array(np.array([]))

        # Subsample correspondence indices.
        sampled_idxs = putative_corr_idxs[:NUM_CORRESPONDENCES_TO_SAMPLE_FOR_HASH]

        # Get the coordinates of the sampled idxs.
        numpy_arrays_to_hash: List[np.ndarray] = []
        numpy_arrays_to_hash.append(keypoints_i1.coordinates[sampled_idxs[:, 0]].flatten())
        numpy_arrays_to_hash.append(keypoints_i2.coordinates[sampled_idxs[:, 1]].flatten())

        # Hash the concatenation of all the numpy arrays.
        input_key = cache_utils.generate_hash_for_numpy_array(np.concatenate(numpy_arrays_to_hash))
        return f"{self._verifier_key}_{input_key}"

    def __load_result_from_cache(
        self, keypoints_i1: Keypoints, keypoints_i2: Keypoints, putative_corr_idxs: np.ndarray
    ) -> Optional[TwoViewResult]:
        """Loads cached result, if it exists."""
        cache_key = self.__generate_cache_key(keypoints_i1, keypoints_i2, putative_corr_idxs)
        cache_path = self.__get_cache_path(cache_key=cache_key)
        # If bz2 file does not exist, `None` will be returned.
        cached_data = io_utils.read_from_bz2_file(cache_path)
        if not isinstance(cached_data, TwoViewResult):
            if isinstance(cached_data, tuple):
                if len(cached_data) == 6:
                    cached_data = TwoViewResult(*cached_data, None, None)
                elif len(cached_data) == 8:
                    cached_data = TwoViewResult(*cached_data)
                else:
                    return None
            else:
                return None
        return cached_data

    def __save_result_to_cache(
        self, keypoints_i1: Keypoints, keypoints_i2: Keypoints, putative_corr_idxs: np.ndarray, result: TwoViewResult
    ) -> None:
        """Saves the result (`TwoViewResult` dataclass) to the cache."""
        cache_key = self.__generate_cache_key(keypoints_i1, keypoints_i2, putative_corr_idxs)
        cache_path = self.__get_cache_path(cache_key=cache_key)
        io_utils.write_to_bz2_file(result, cache_path)

    def run_2view(
        self,
        keypoints_i1: Keypoints,
        keypoints_i2: Keypoints,
        putative_corr_idxs: np.ndarray,
        camera_intrinsics_i1: gtsfm_types.CALIBRATION_TYPE,
        camera_intrinsics_i2: gtsfm_types.CALIBRATION_TYPE,
        i2Ti1_prior: Optional[PosePrior],
        gt_camera_i1: Optional[gtsfm_types.CAMERA_TYPE],
        gt_camera_i2: Optional[gtsfm_types.CAMERA_TYPE],
        gt_scene_mesh: Optional[Any] = None,
        i1: Optional[int] = None,
        i2: Optional[int] = None,
    ) -> TwoViewResult:
        """Loads 2-view estimation result if it exists in cache, otherwise re-runs two view estimator from scratch."""
        result = self.__load_result_from_cache(keypoints_i1, keypoints_i2, putative_corr_idxs)

        if result is not None:
            logger.debug("Loaded two-view estimation result for image pair (%s, %s) from cache. 🎉", i1, i2)
            return result

        logger.info("No cached result found for image pair (%s, %s) 😞. Running two-view estimator...", i1, i2)
        result = self._two_view_estimator.run_2view(
            keypoints_i1=keypoints_i1,
            keypoints_i2=keypoints_i2,
            putative_corr_idxs=putative_corr_idxs,
            camera_intrinsics_i1=camera_intrinsics_i1,
            camera_intrinsics_i2=camera_intrinsics_i2,
            i2Ti1_prior=i2Ti1_prior,
            gt_camera_i1=gt_camera_i1,
            gt_camera_i2=gt_camera_i2,
            gt_scene_mesh=gt_scene_mesh,
            i1=i1,
            i2=i2,
        )

        self.__save_result_to_cache(keypoints_i1, keypoints_i2, putative_corr_idxs, result)
        return result
