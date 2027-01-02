"""Load an ordered collection of photographs without requiring a reconstruction."""

from pathlib import Path
from typing import Optional

from gtsam import Cal3Bundler, Pose3

import gtsfm.utils.io as io_utils
import gtsfm.utils.logger as logger_utils
from gtsfm.common.image import Image
from gtsfm.loader.loader_base import LoaderBase

logger = logger_utils.get_logger()


class ImageFolderLoader(LoaderBase):
    """Read photographs from a flat folder or a dataset's images/ subdirectory."""

    def __init__(
        self,
        dataset_dir: str,
        images_dir: Optional[str] = None,
        max_resolution: int = 760,
        enable_no_exif: bool = True,
        default_focal_length_factor: float = 1.2,
        input_worker: Optional[str] = None,
    ) -> None:
        """Index images in filename order.

        Args:
            dataset_dir: Dataset root. Prefer its images/ directory when present.
            images_dir: Explicit image directory, taking precedence over automatic selection.
            max_resolution: Maximum length of the shorter side of a resized image in pixels.
            enable_no_exif: Keep images without usable EXIF calibration.
            default_focal_length_factor: Multiply the longer image dimension by this factor when EXIF is missing.
            input_worker: Dask worker address for image loading.
        """
        super().__init__(max_resolution, input_worker)
        self._dataset_dir = dataset_dir
        nested = Path(dataset_dir) / "images"
        self._images_dir = images_dir or (str(nested) if nested.is_dir() else dataset_dir)
        self._default_focal_length_factor = default_focal_length_factor

        if enable_no_exif:
            self._image_paths = io_utils.get_sorted_image_names_in_dir(self._images_dir)
        else:
            self._image_paths, total = self.get_images_with_exif(self._images_dir)
            logger.info("Read %d images with usable EXIF out of %d.", len(self._image_paths), total)
            if total and not self._image_paths:
                raise RuntimeError(f"No images with usable EXIF calibration in {self._images_dir}")
        self._num_imgs = len(self._image_paths)
        if self._num_imgs == 0:
            raise RuntimeError(
                f"Loader could not find any images with the specified file extension in {self._images_dir}"
            )

    def image_filenames(self) -> list[str]:
        """Return filenames in loader index order."""
        return [Path(path).name for path in self._image_paths]

    def __len__(self) -> int:
        """Return the number of indexed images."""
        return self._num_imgs

    def get_image_full_res(self, index: int) -> Image:
        """Read the original image at the given loader index."""
        if index < 0 or index >= len(self):
            raise IndexError("Image index is invalid")
        return io_utils.load_image(self._image_paths[index])

    def get_camera_intrinsics_full_res(self, index: int) -> Optional[Cal3Bundler]:
        """Use EXIF calibration when available, otherwise estimate focal length from the image dimensions."""
        return self.get_image_full_res(index).get_intrinsics(
            default_focal_length_factor=self._default_focal_length_factor
        )

    def get_gt_camera_intrinsics_full_res(self, index: int) -> Optional[Cal3Bundler]:
        """Ordinary photos provide no ground-truth calibration."""
        return None

    def get_camera_pose(self, index: int) -> Optional[Pose3]:
        """Ordinary photos provide no ground-truth camera pose."""
        return None
