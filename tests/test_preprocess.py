import unittest

import numpy as np

from src.train.preprocess_pipeline import center_and_scale


class CenterAndScaleTest(unittest.TestCase):
    def test_uses_both_shoulders(self):
        pose = np.zeros((4, 25, 3))
        pose[:, 11, :2] = 0.6, 0.5  # left shoulder
        pose[:, 12, :2] = 0.7, 0.8  # left elbow
        pose[:, 17, :2] = 0.4, 0.5  # right shoulder
        hand = np.zeros((4, 21, 3))
        scaled, *_ = center_and_scale(pose, hand, hand, np.zeros((4, 468, 3)))
        np.testing.assert_allclose(scaled[:, 11], [[0.5, 0.0]] * 4, atol=1e-4)
        np.testing.assert_allclose(scaled[:, 17], [[-0.5, 0.0]] * 4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
