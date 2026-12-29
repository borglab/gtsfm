"""Exercise Colab rendering against the locked PyCOLMAP version."""

from pathlib import Path

import pycolmap

from colab.plot import init_figure, plot_reconstruction


def test_colab_plot_lund_door() -> None:
    """Render the bundled point cloud and one camera trace per registered image."""
    scene = Path(__file__).parent / "data" / "set1_lund_door" / "colmap_ground_truth"
    rec = pycolmap.Reconstruction(str(scene))
    figure = init_figure()
    plot_reconstruction(figure, rec)
    assert len(figure.data) == 1 + rec.num_reg_images()
    assert len(figure.data[0].x) > 0
