import asyncio
import unittest
from unittest import mock

try:
    import app
    from fastapi import HTTPException
except ImportError as exc:  # The training container has no serving dependencies.
    raise unittest.SkipTest(f"serving dependencies missing: {exc}")

POINT = [0.5, 0.5, 0.0]


def frame(**parts) -> dict:
    valid = {
        "pose": [POINT] * app.POSE_LEN,
        "left_hand": [POINT] * app.HAND_LEN,
        "right_hand": [POINT] * app.HAND_LEN,
        "face": [],
    }
    return {**valid, **parts}


class KeypointShapeTest(unittest.TestCase):
    def call(self, bad_frame: dict):
        frames = [frame()] * app.MIN_FRAMES + [bad_frame]
        request = app.KeypointsRequest(keypoints=frames)
        with mock.patch.object(app, "model_bundle", {"input_dim": -1}):
            with self.assertRaises(HTTPException) as caught:
                asyncio.run(app.predict_keypoints(request))
        return caught.exception.status_code, caught.exception.detail

    def test_wrong_shapes_are_rejected(self) -> None:
        cases = {
            "flat list": frame(pose=[1]),
            "too few points": frame(left_hand=[POINT] * 20),
            "too many points": frame(pose=[POINT] * 33),
            "two coordinates": frame(right_hand=[[0.5, 0.5]] * app.HAND_LEN),
            "ragged": frame(pose=[POINT] * 24 + [[0.5]]),
            "text": frame(pose=[["a", "b", "c"]] * app.POSE_LEN),
        }
        for name, bad_frame in cases.items():
            with self.subTest(name):
                self.assertEqual(self.call(bad_frame), (422, "keypoint_shape_mismatch"))

    def test_empty_and_missing_parts_pass_the_shape_check(self) -> None:
        partial = frame(left_hand=[])
        del partial["face"]
        # The stub model has an impossible input size, so a valid frame stops at the next check.
        self.assertEqual(self.call(partial), (422, "feature_dimension_mismatch"))


if __name__ == "__main__":
    unittest.main()
