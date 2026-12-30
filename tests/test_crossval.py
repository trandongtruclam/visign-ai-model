import unittest

from mlops.crossval import fold_splits, score


class CrossvalTests(unittest.TestCase):
    def test_every_clip_is_tested_once_and_every_sign_stays_in_train(self) -> None:
        sources = {"a": ["1x", "2x", "3x"], "b": ["1x", "2x"]}
        folds = fold_splits(sources, 3, seed=42)
        tested = sorted(clip for fold in folds for clip, part in fold.items() if part == "test")
        self.assertEqual(tested, ["a/1x", "a/2x", "a/3x", "b/1x", "b/2x"])
        for fold in folds:
            trained = {clip.split("/")[0] for clip, part in fold.items() if part == "train"}
            self.assertEqual(trained, {"a", "b"})
        self.assertEqual(folds, fold_splits(sources, 3, seed=42))

    def test_single_clip_sign_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            fold_splits({"a": ["1x"]}, 3, seed=42)

    def test_score(self) -> None:
        rows = [
            {"label": "a", "predicted": "a", "top3": ["a", "b"]},
            {"label": "b", "predicted": "a", "top3": ["a", "b"]},
        ]
        result = score(rows, ["a", "b"])
        self.assertEqual((result["correct"], result["top1_acc"], result["top3_acc"]), (1, 0.5, 1.0))
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
