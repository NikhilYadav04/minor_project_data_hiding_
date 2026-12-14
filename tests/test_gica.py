import numpy as np
import pytest

torch = pytest.importorskip("torch")

import pss.gica
from pss.keys import KeyBundle
from pss.pipeline import owner_encode, recover_stage3


def test_gica_fills_only_the_box_and_recovery_is_exact(tmp_path, monkeypatch):
    torch.manual_seed(0)
    path = tmp_path / "gica.pt"
    torch.save(pss.gica.Generator().state_dict(), path)
    monkeypatch.setattr(pss.gica, "GICA_WEIGHTS", path)
    rows, cols = np.mgrid[0:256, 0:256]
    image = ((rows + 2 * cols) % 256).astype(np.uint8)
    keys = KeyBundle(5)
    output = owner_encode(image, (100, 90, 60, 40), keys, "edge_directed", inpainting_method="gica")
    outside = np.ones(image.shape, dtype=bool)
    outside[100:160, 90:130] = False
    assert np.array_equal(output.masked[outside], image[outside])
    assert np.array_equal(recover_stage3(output.final_shares, keys), image)
