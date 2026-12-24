import importlib.util
import pathlib

import numpy as np

spec = importlib.util.spec_from_file_location("mc", pathlib.Path(__file__).parents[1] / "scripts/exploratory/mix_consistency.py")
mc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mc)


def test_view_confidence_uses_the_original_answer():
    p0, p1 = np.array([[0.7, 0.2, 0.1], [0.4, 0.5, 0.1]]), np.array([[0.1, 0.8, 0.1], [0.0, 0.9, 0.1]])
    assert np.allclose(mc.view_confidence(p0, []), [0.7, 0.5])
    assert np.allclose(mc.view_confidence(p0, [p1]), [0.4, 0.7])
