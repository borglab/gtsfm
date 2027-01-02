"""Loader for datasets used in 1DSFM and Colmap papers.

Authors: Yanwei Du
"""

import os
from typing import Optional

from gtsfm.loader.image_folder_loader import ImageFolderLoader


class OneDSFMLoader(ImageFolderLoader):
    """Loader for datasets used in 1DSFM and Colmap papers.

    The dataset is collected from internet and only partial images have exif data embedded. It can be downloaded from
    1DSFM [project website](https://www.cs.cornell.edu/projects/1dsfm/) and has the following folder structure:

        - images.SEQ_NAME/SEQ_NAME/images/*.jpg

    Reference:
    [1] Wilson, K., Snavely, N. (2014). Robust Global Translations with 1DSfM. ECCV 2014.
    https://doi.org/10.1007/978-3-319-10578-9_5.
    [2] J. L. Schönberger and J. -M. Frahm, "Structure-from-Motion Revisited," 2016 IEEE Conference on Computer Vision
    and Pattern Recognition (CVPR), 2016, pp. 4104-4113, doi: 10.1109/CVPR.2016.445.
    """

    def __init__(
        self,
        dataset_dir: str,
        images_dir: Optional[str] = None,
        max_resolution: int = 640,
        enable_no_exif: bool = True,
        default_focal_length_factor: float = 1.2,
        input_worker: Optional[str] = None,
    ) -> None:
        """Load the 1DSfM images/ layout with its original resolution and EXIF options.

        Args:
            dataset_dir: Root of the 1DSfM scene.
            images_dir: Image directory, defaulting to images/ under the scene root.
            max_resolution: Maximum length of the shorter side of a resized image in pixels.
            enable_no_exif: Keep images without usable EXIF calibration.
            default_focal_length_factor: Multiplier for the longer image dimension when EXIF is missing.
            input_worker: Dask worker address for image loading.
        """
        super().__init__(
            dataset_dir=dataset_dir,
            images_dir=images_dir or os.path.join(dataset_dir, "images"),
            max_resolution=max_resolution,
            enable_no_exif=enable_no_exif,
            default_focal_length_factor=default_focal_length_factor,
            input_worker=input_worker,
        )
