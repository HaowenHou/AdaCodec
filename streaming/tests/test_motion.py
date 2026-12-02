import numpy as np
import pytest

from adacodec_streaming.motion import MotionEstimator


@pytest.mark.parametrize("shape", [(32, 32), (31, 33), (48, 64)])
def test_cpp_matches_torch_reference_including_padding(shape):
    pytest.importorskip("adacodec_me")
    rng = np.random.default_rng(42)
    previous = rng.integers(0, 256, (*shape, 3), np.uint8)
    current = np.roll(previous, (1, -2), (0, 1)).copy()
    cpp = MotionEstimator("cpp", workers=2, cache_size=0)(previous, current)
    torch = MotionEstimator("torch", device="cpu", cache_size=0)(previous, current)
    assert cpp["inter_cost"] == torch["inter_cost"]
    np.testing.assert_array_equal(cpp["residual"], torch["residual"])
    np.testing.assert_array_equal(cpp["mv"], torch["mv"])


def test_motion_cache_and_input_validation():
    estimator = MotionEstimator("torch", cache_size=1)
    frame = np.zeros((16, 16, 3), np.uint8)
    first = estimator(frame, frame)
    assert estimator(frame, frame) is first
    assert len(estimator.cache) == 1
    with pytest.raises(ValueError, match="uint8 RGB"):
        estimator(frame.astype(np.float32), frame)
