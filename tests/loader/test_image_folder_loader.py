"""Tests for plain image folders and the dataset loaders that specialize them."""

from pathlib import Path
from shutil import copyfile

import pytest
from hydra.utils import instantiate
from PIL import Image

from gtsfm.loader import ImageFolder, Olsson, OneDSFM
from gtsfm.runner import GtsfmRunner

DOOR = Path(__file__).resolve().parents[1] / "data" / "set1_lund_door"


def test_flat_folder_from_runner(tmp_path: Path) -> None:
    """The CLI preset keeps uncalibrated photos and accepts focal length overrides."""
    for name in ("b.jpg", "a.png"):
        Image.new("RGB", (100, 60)).save(tmp_path / name)
    (tmp_path / "notes.txt").touch()
    runner = GtsfmRunner(
        ["--loader", "image_folder", "--dataset_dir", str(tmp_path), "loader.default_focal_length_factor=1.5"]
    )
    loader = instantiate(runner._compose_scene_config().loader)
    assert isinstance(loader, ImageFolder)
    assert loader.image_filenames() == ["a.png", "b.jpg"]
    assert loader.get_camera_intrinsics_full_res(0).fx() == pytest.approx(150)
    assert loader.get_gt_camera_intrinsics_full_res(0) is None
    assert loader.get_gt_camera_intrinsics(0) is None
    assert loader.get_gt_cameras() == [None, None]
    assert loader.get_gt_poses() == [None, None]
    for index in (-1, 2):
        with pytest.raises(IndexError):
            loader.get_image_full_res(index)


def test_folder_selection(tmp_path: Path) -> None:
    """An explicit images directory takes precedence over images/ and the dataset root."""
    nested = tmp_path / "images"
    nested.mkdir()
    Image.new("RGB", (32, 24)).save(tmp_path / "root.jpg")
    Image.new("RGB", (32, 24)).save(nested / "nested.jpg")
    assert ImageFolder(str(tmp_path)).image_filenames() == ["nested.jpg"]
    assert ImageFolder(str(tmp_path), images_dir=str(tmp_path)).image_filenames() == ["root.jpg"]


@pytest.mark.parametrize("loader_type", [ImageFolder, OneDSFM])
def test_exif_selection(tmp_path: Path, loader_type: type[ImageFolder]) -> None:
    """Use real EXIF calibration and only filter uncalibrated photos on request."""
    images = tmp_path / "images"
    images.mkdir()
    copyfile(DOOR / "images" / "DSC_0006.JPG", images / "a.jpg")
    Image.new("RGB", (100, 60)).save(images / "b.jpg")
    loader = loader_type(str(tmp_path))
    assert loader.image_filenames() == ["a.jpg", "b.jpg"]
    assert loader.get_camera_intrinsics_full_res(0).fx() == pytest.approx(2378.514, abs=1e-3)
    assert loader.get_camera_intrinsics_full_res(1).fx() == pytest.approx(120)
    assert loader_type(str(tmp_path), enable_no_exif=False).image_filenames() == ["a.jpg"]


def test_empty_and_filtered_folders(tmp_path: Path) -> None:
    """Distinguish an empty folder from a selection that excluded all images."""
    with pytest.raises(RuntimeError, match="could not find any images"):
        ImageFolder(str(tmp_path))
    Image.new("RGB", (32, 24)).save(tmp_path / "photo.jpg")
    with pytest.raises(RuntimeError, match="usable EXIF"):
        ImageFolder(str(tmp_path), enable_no_exif=False)


def test_olsson_calibration_sources(tmp_path: Path) -> None:
    """Olsson keeps its EXIF-only fallback and distinguishes input calibration from ground truth."""
    Image.new("RGB", (32, 24)).save(tmp_path / "photo.jpg")
    photos = Olsson(str(tmp_path), images_dir=str(tmp_path))
    assert photos.get_camera_intrinsics_full_res(0) is None
    assert photos.get_gt_camera_intrinsics_full_res(0) is None
    loader = Olsson(str(DOOR), use_gt_intrinsics=False)
    assert loader.get_camera_intrinsics_full_res(5).fx() == pytest.approx(2378.514, abs=1e-3)
    assert loader.get_gt_camera_intrinsics_full_res(5).fx() == pytest.approx(2393.952, abs=1e-3)
