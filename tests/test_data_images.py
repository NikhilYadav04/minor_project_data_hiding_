from pathlib import Path

import cv2
import numpy as np


def test_bundled_image_set_is_present_and_valid():
    root = Path(__file__).parents[1] / "data" / "images"
    names = ["airplane", "baboon", "boat", "couple", "elaine", "man", "peppers", "sailboat"]
    for name in names:
        image = cv2.imread(str(root / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
        assert image is not None
        assert image.shape == (512, 512)
        assert image.dtype == np.uint8


def test_no_bundled_image_is_a_degenerate_mask():
    """A boolean silhouette saved as PNG measures as a black square, not an image."""
    root = Path(__file__).parents[1] / "data" / "images"
    for path in sorted(root.glob("*.png")):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        assert len(np.unique(image)) >= 16, f"{path.name} has too few grey levels"
        assert float(image.std()) > 5.0, f"{path.name} is nearly flat"
